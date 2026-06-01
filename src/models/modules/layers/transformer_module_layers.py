# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import List, Optional

import torch
import torch.fft as fft
import torch.nn as nn
from .misc import AdaLnZero

# *** EMBEDDING and FF layers: minor modules used in transformer blocks ***


class TimeEmbedding(nn.Module):
    """Converts a float to an embedding for diffusion timesteps"""

    def __init__(
        self,
        dim: int,
    ):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim // 4, dim), nn.GELU(), nn.Linear(dim, dim)
        )

    def forward(self, t):
        """
        :param t: B-dimensional tensor with time steps in [0, 1]
        :return: B x dim tensor containing time embedding
        """
        fourier_dim = self.dim // 8
        emb = math.log(10_000) / (fourier_dim - 1)
        emb = torch.exp(torch.arange(fourier_dim, device=t.device) * (-emb))
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        emb = self.mlp(emb)
        return emb


class RotaryPositionalEmbeddings(nn.Module):
    """
    This class implements Rotary Positional Embeddings (RoPE)
    proposed in https://arxiv.org/abs/2104.09864.

    Reference implementation:
    https://pytorch.org/torchtune/stable/_modules/torchtune/modules/position_embeddings.html#RotaryPositionalEmbeddings # noqa

    Args:
        dim (int): Embedding dimension. This is usually set to the dim of each
            head in the attention module computed as ````embed_dim`` // ``num_heads````
        max_seq_len (int): Maximum expected sequence length for the
            model, if exceeded the cached freqs will be recomputed
        base (int): The base for the geometric progression used to compute
            the rotation angles
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 512,
        base: int = 10_000,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        self._rope_init()

    # We need to explicitly define reset_parameters for FSDP initialization, see
    # https://github.com/pytorch/pytorch/blob/797d4fbdf423dd9320ebe383fb57ffb1135c4a99/torch/distributed/fsdp/_init_utils.py#L885 # noqa
    def reset_parameters(self):
        self._rope_init()

    def _rope_init(self):
        theta = 1.0 / (
            self.base
            ** (torch.arange(0, self.dim, 2)[: (self.dim // 2)].float() / self.dim)
        )
        self.register_buffer("theta", theta, persistent=False)
        self.build_rope_cache(self.max_seq_len)

    def build_rope_cache(self, max_seq_len: int = 512) -> None:
        # Create position indexes `[0, 1, ..., max_seq_len - 1]`
        seq_idx = torch.arange(
            max_seq_len, dtype=self.theta.dtype, device=self.theta.device
        )

        # Outer product of theta and position index; output tensor has
        # a shape of [max_seq_len, dim // 2]
        idx_theta = torch.einsum("i, j -> ij", seq_idx, self.theta).float()

        # cache includes both the cos and sin components and so the output shape is
        # [max_seq_len, dim // 2, 2]
        cache = torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1)
        self.register_buffer("cache", cache, persistent=False)

    def forward(
        self, x: torch.Tensor, input_pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x (Tensor): input tensor with shape
                [bsz, seq_len, num_heads, head_dim]
            input_pos (Optional[Tensor]): Optional tensor which contains the position
                of the current token. This is only used during inference.
                Default is None

        Returns:
            Tensor: output tensor with RoPE applied

        Notation used for tensor shapes:
            - b: batch size
            - s: sequence length
            - n_h: num heads
            - h_d: head dim

        TODO: The implementation below can be made more efficient
        for inference.
        """
        # input tensor has shape [b, s, n_h, n_d]
        seq_len = x.size(1)

        # extract the values based on whether input_pos is set or not. When
        # input_pos is provided, we're in inference mode
        rope_cache = (
            self.cache[:seq_len] if input_pos is None else self.cache[input_pos]
        )

        # reshape input; the last dimension is used for computing the output.
        # Cast to float to match the reference implementation
        # tensor has shape [b, s, n_h, n_d // 2, 2]
        xshaped = x.float().reshape(*x.shape[:-1], -1, 2)

        # reshape the cache for broadcasting
        # tensor has shape [1, s, 1, n_d // 2, 2]
        rope_cache = rope_cache.view(1, xshaped.size(1), 1, xshaped.size(3), 2)

        # tensor has shape [b, s, n_h, n_d // 2, 2]
        x_out = torch.stack(
            [
                xshaped[..., 0] * rope_cache[..., 0]
                - xshaped[..., 1] * rope_cache[..., 1],
                xshaped[..., 1] * rope_cache[..., 0]
                + xshaped[..., 0] * rope_cache[..., 1],
            ],
            -1,
        )

        # tensor has shape [b, s, n_h, n_d]
        x_out = x_out.flatten(3)
        return x_out.type_as(x)


class Feedforward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = None, dropout: float = 0.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = 4 * dim

        self.ada_ln = AdaLnZero(dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.block = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x, t):
        """
        :param x: B x T x dim
        :param t: B [x T] x dim
        :return: B x T x dim
        """
        if t.ndim == 2:
            t = t.unsqueeze(1)
        alpha, beta, gamma = self.ada_ln(t)
        y = self.norm(x) * (1 + gamma) + beta
        y = self.block(y) * alpha
        return x + y


# *** SINGLE ATTN LAYER: contains logic for applying kqv attention maps ***


class MaskedAttention(nn.Module):
    @staticmethod
    def create_window_mask(dim: int, window_left: int, window_right: int, device="cpu"):
        """
        creates a dim x dim mask with 1s along the diagnal band such that each token
        sees only its window_left to window_right neighbors if window_left or
        window_right is None, use infinite window (no masking in left/right direction)
        """
        mask = torch.ones(dim, dim, device=device)
        # left mask
        if window_left is not None:
            mask = 1.0 - torch.tril(mask, diagonal=-window_left - 1)
        # right mask
        if window_right is not None:
            mask = torch.tril(mask, diagonal=window_right)
        # update buffer
        mask = torch.log(mask)  # values are either 0 or -inf
        return mask.to(device)


class WindowedSelfAttentionLayer(MaskedAttention):
    def __init__(
        self,
        dim: int,
        heads: int,
        window_left: int = None,
        window_right: int = None,
        max_seq_len: int = 1e4,
        fft_attn: bool = False,
        mm_rope: Optional[int] = None,
    ):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.d_head = dim // heads
        self.window_left = window_left
        self.window_right = window_right
        self.mm_rope = mm_rope

        self.qkv = nn.Linear(dim, 3 * dim)
        self.rope = RotaryPositionalEmbeddings(self.d_head, max_seq_len=max_seq_len)
        self.project = nn.Linear(dim, dim)

        # adding qk norm
        self.norm_q = nn.LayerNorm(self.d_head, elementwise_affine=True, eps=1e-6)
        self.norm_k = nn.LayerNorm(self.d_head, elementwise_affine=True, eps=1e-6)

        # whether to add frequency controlled attention
        self.fft_attn = fft_attn
        if self.fft_attn:
            self.freq_qkv = nn.Linear(3 * self.d_head, 3 * self.d_head, bias=False)

    def forward(self, x: torch.Tensor):
        """
        :param x: B x T x dim tensor containing input to windowed self-attention layer
        :return: B x T x dim tensor containing output of multi-head attention layer
        """
        B, T = x.shape[0], x.shape[1]

        # compute queries, keys, and values from input
        x = self.qkv(x).view(B, T, self.heads, self.d_head * 3)
        if self.fft_attn:
            x = fft.hfft(x, dim=1)  # B x T x heads x d_head*3
            x = self.freq_qkv(x)
            x = fft.ihfft(x, dim=1).real

        q, k, v = torch.split(x, self.d_head, dim=-1)
        # apply norm kq
        q = self.norm_q(q)
        k = self.norm_k(k)

        # rotary positional encoding
        if self.mm_rope is None:
            q = self.rope(q.contiguous())
            k = self.rope(k.contiguous())
        else:
            assert type(self.mm_rope) == int
            qs = torch.split(q, T//self.mm_rope, dim=1)
            ks = torch.split(k, T//self.mm_rope, dim=1)
            qs = [self.rope(q.contiguous()) for q in qs]
            ks = [self.rope(k.contiguous()) for k in ks]
            q = torch.concat(qs, dim=1)
            k = torch.concat(ks, dim=1)

        # compute attention scores
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.contiguous().transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # apply windowed mask
        mask = self.create_window_mask(
            T,
            self.window_left,
            self.window_right,
            device=x.device,
        )
        scores = scores + mask[None, None]

        # compute softmax
        scores = torch.softmax(scores, dim=-1)

        # weighted sum of values
        x = torch.matmul(scores, v)

        # merge heads back into dimension
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T, self.dim)
        x = self.project(x)

        return x


class MMDiJointAttentionLayer(MaskedAttention):
    def __init__(
        self,
        dims: List[int],
        heads: int,
        window_left: int = None,
        window_right: int = None,
        max_seq_len: int = 512,
        fft_attn: bool = False,
    ):
        super().__init__()
        for dim in dims:
            assert dim % heads == 0
        self.dims = dims
        self.heads = heads
        self.d_heads = [dim // heads for dim in dims]
        self.window_left = window_left
        self.window_right = window_right

        self.qkvs = nn.ModuleList([nn.Linear(dim, 3 * dim) for dim in dims])
        self.ropes = nn.ModuleList(
            [
                RotaryPositionalEmbeddings(d_head, max_seq_len=max_seq_len)
                for d_head in self.d_heads
            ]
        )
        self.projects = nn.ModuleList([nn.Linear(dim, dim) for dim in dims])

        # adding qk norm
        self.norm_qs = nn.ModuleList(
            nn.LayerNorm(d_head, elementwise_affine=True, eps=1e-6)
            for d_head in self.d_heads
        )
        self.norm_ks = nn.ModuleList(
            nn.LayerNorm(d_head, elementwise_affine=True, eps=1e-6)
            for d_head in self.d_heads
        )

        # # whether to add frequency controlled attention
        # self.fft_attn = fft_attn
        # if self.fft_attn:
        #     self.freq_qkv = nn.Linear(3 * self.d_head, 3 * self.d_head, bias=False)

    def forward(self, xs: torch.Tensor):
        """
        :param xs: B x T x dim tensor containing input to windowed self-attention layer
        :return: B x T x dim tensor containing output of multi-head attention layer
        """
        Bs, Ts, _ = zip(*(x.shape for x in xs))

        # compute queries, keys, and values per modality
        xs = [
            qkv(x).view(B, T, self.heads, d_head * 3)
            for x, qkv, d_head, B, T in zip(xs, self.qkvs, self.d_heads, Bs, Ts)
        ]

        # if self.fft_attn:
        #     x = fft.hfft(x, dim=1)  # B x T x heads x d_head*3
        #     x = self.freq_qkv(x)
        #     x = fft.ihfft(x, dim=1).real

        qs, ks, vs = zip(
            *(torch.split(x, d_head, dim=-1) for x, d_head in zip(xs, self.d_heads))
        )
        # apply norm kq per modality
        qs = [norm_q(q) for q, norm_q in zip(qs, self.norm_qs)]
        ks = [norm_k(k) for k, norm_k in zip(ks, self.norm_ks)]

        # rotary positional encoding per modality
        qs = [rope(q.contiguous()) for q, rope in zip(qs, self.ropes)]
        ks = [rope(k.contiguous()) for k, rope in zip(ks, self.ropes)]

        # [joint] combine the qs, ks, vs: [B x T x h x d] x N -> B x (N * T) x h x d
        all_qs = torch.concat(qs, dim=1)
        all_ks = torch.concat(ks, dim=1)
        all_vs = torch.concat(vs, dim=1)

        # [joint] compute attention scores
        all_qs = all_qs.transpose(1, 2)
        all_ks = all_ks.transpose(1, 2)
        all_vs = all_vs.contiguous().transpose(1, 2)
        scores = torch.matmul(all_qs, all_ks.transpose(-2, -1)) / math.sqrt(
            self.d_heads[0]
        )

        # assumption for mask is that they are all of the same T length!!
        mask = self.create_window_mask(
            Ts[0],
            self.window_left,
            self.window_right,
            device=xs[0].device,
        )
        all_masks = mask.repeat(len(Ts), len(Ts))
        scores = scores + all_masks[None, None]

        # [joint] compute softmax
        scores = torch.softmax(scores, dim=-1)

        # [joint] weighted sum of values
        xs = torch.matmul(scores, all_vs)
        # [joint] merge heads back into dimension
        xs = xs.permute(0, 2, 1, 3).contiguous().view(Bs[0], sum(Ts), self.dims[0])

        # split back into per modality and project
        xs = torch.split(xs, [T for T in Ts], dim=1)
        xs = [project(x) for x, project in zip(xs, self.projects)]

        return xs


class MMDiJointAttentionLayerTrunc(nn.Module):
    def __init__(
        self,
        dims: List[int],
        heads: int,
        max_seq_len: int = 600,
        fft_attn: bool = False,
    ):
        """
        This is the last layer of the MMDiT model.
        We only compute the queries for the modality we want to output so that it is the
        same size as the gt loss computation.
        """
        super().__init__()
        for dim in dims:
            assert dim % heads == 0
        self.dims = dims
        self.heads = heads
        self.d_heads = [dim // heads for dim in dims]

        # special case where we only have the q's for the last modality
        kvs = [nn.Linear(dim, 2 * dim) for dim in dims[:-1]]
        self.kvs = nn.ModuleList(kvs)
        self.qkv = nn.Linear(dims[-1], 3 * dims[-1])

        self.ropes = nn.ModuleList(
            [
                RotaryPositionalEmbeddings(d_head, max_seq_len=max_seq_len)
                for d_head in self.d_heads
            ]
        )
        self.norm_ks = nn.ModuleList(
            nn.LayerNorm(d_head, elementwise_affine=True, eps=1e-6)
            for d_head in self.d_heads
        )
        # define proj and norm layers only for the last modality
        self.project = nn.Linear(dims[-1], dims[-1])
        self.norm_q = nn.LayerNorm(self.d_heads[-1], elementwise_affine=True, eps=1e-6)

        # # whether to add frequency controlled attention
        # self.fft_attn = fft_attn
        # if self.fft_attn:
        #     self.freq_qkv = nn.Linear(3 * self.d_head, 3 * self.d_head, bias=False)

    def forward(self, xs: torch.Tensor):
        """
        :param xs: B x T x dim tensor containing input to windowed self-attention layer
        :return: B x T x dim tensor containing output of multi-head attention layer
        """
        Bs, Ts, _ = zip(*(x.shape for x in xs))
        xs_in, Bs_in, Ts_in, d_head_in = (
            xs[:-1],
            Bs[:-1],
            Ts[:-1],
            self.d_heads[:-1],
        )
        xs_out, Bs_out, Ts_out, d_head_out = (
            xs[-1],
            Bs[-1],
            Ts[-1],
            self.d_heads[-1],
        )

        # compute queries, keys, and values per modality
        kvs = [
            kv(x).view(B, T, self.heads, d_head * 2)
            for x, kv, d_head, B, T in zip(xs_in, self.kvs, d_head_in, Bs_in, Ts_in)
        ]
        qkv = self.qkv(xs_out).view(Bs_out, Ts_out, self.heads, d_head_out * 3)

        # split into k, q, v's
        ks_in, vs_in = zip(
            *(torch.split(kv, d_head, dim=-1) for kv, d_head in zip(kvs, d_head_in))
        )
        q, k, v = torch.split(qkv, d_head_out, dim=-1)
        ks = list(ks_in) + [k]
        vs = list(vs_in) + [v]

        # apply norm kq per modality
        q = self.norm_q(q)
        ks = [norm_k(k) for k, norm_k in zip(ks, self.norm_ks)]

        # rotary positional encoding per modality
        q = self.ropes[-1](q.contiguous())
        ks = [rope(k.contiguous()) for k, rope in zip(ks, self.ropes)]

        # [joint] combine the ks, vs: [B x T x h x d] x N -> B x (N * T) x h x d
        all_ks = torch.concat(ks, dim=1)
        all_vs = torch.concat(vs, dim=1)

        # [joint] compute attention scores
        q = q.transpose(1, 2)
        all_ks = all_ks.transpose(1, 2)
        all_vs = all_vs.contiguous().transpose(1, 2)
        scores = torch.matmul(q, all_ks.transpose(-2, -1)) / math.sqrt(self.d_heads[0])

        # NOTE: currently I completely removed masking
        # [joint] compute softmax
        scores = torch.softmax(scores, dim=-1)

        # [joint] weighted sum of values
        x = torch.matmul(scores, all_vs)
        # [joint] merge heads back into dimension and project
        x = x.permute(0, 2, 1, 3).contiguous().view(Bs_out, Ts_out, self.dims[-1])
        x = self.project(x)
        return x


# *** ATTENTION MODULES for transformer: functionally includes (ln, norm, attn) ***


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 4,
        dropout: float = 0.0,
        is_causal: bool = False,
    ):
        super().__init__()
        self.is_causal = is_causal
        self.norm = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, alpha, beta, gamma):
        """
        :param x: B x T x dim
        :param: alpha, beta, gamma: [B x T x dim] modulated t from adaln
        :return: B x T x dim
        """
        y = self.norm(x) * (1 + gamma) + beta
        y = (
            self.self_attn(y, y, y, need_weights=False, is_causal=self.is_causal)[0]
            * alpha
        )
        y = self.dropout(y)
        return x + y


class WindowedSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 4,
        dropout: float = 0.0,
        window_left: int = None,
        window_right: int = None,
        fft_attn: bool = False,
        mm_rope: Optional[int] = None,
    ):
        super().__init__()
        self.ada_ln = AdaLnZero(dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.self_attn = WindowedSelfAttentionLayer(
            dim,
            heads,
            window_left=window_left,
            window_right=window_right,
            fft_attn=fft_attn,
            mm_rope=mm_rope,
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, t):
        """
        :param x: B x T x dim
        :param t: B [x T] x dim
        :return: B x T x dim
        """
        if t.ndim == 2:
            t = t.unsqueeze(1)
        alpha, beta, gamma = self.ada_ln(t)
        y = self.norm(x) * (1 + gamma) + beta
        y = self.self_attn(y) * alpha
        y = self.dropout(y)
        return x + y


class MMDiJointAttention(nn.Module):
    def __init__(
        self,
        dims: List[int],
        heads: int = 4,
        dropout: float = 0.0,
        window_left: int = None,
        window_right: int = None,
        fft_attn: bool = False,
    ):
        super().__init__()
        self.ada_lns = nn.ModuleList([AdaLnZero(dim) for dim in dims])
        self.norms = nn.ModuleList(
            [nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6) for dim in dims]
        )
        self.joint_attn = MMDiJointAttentionLayer(
            dims,
            heads,
            window_left=window_left,
            window_right=window_right,
            fft_attn=fft_attn,
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, xs, t):
        """
        :param xs: [B x T x dim] x M, where M is the number of modalities
        :param t: B [x T] x dim
        :return: [B x T x dim] x M, where M is the number of modalities
        """
        if t.ndim == 2:
            t = t.unsqueeze(1)
        alphas, betas, gammas = zip(*(ada_ln(t) for ada_ln in self.ada_lns))
        ys = [
            norm(x) * (1 + gamma) + beta
            for norm, x, gamma, beta in zip(self.norms, xs, gammas, betas)
        ]
        ys = self.joint_attn(ys)
        ys = [y * alpha for y, alpha in zip(ys, alphas)]
        ys = [self.dropout(y) for y in ys]
        return [x + y for x, y in zip(xs, ys)]


class Lstm(nn.Module):
    def __init__(
        self,
        dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.lstm = nn.LSTM(dim, dim, num_layers=1, bias=True, batch_first=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, t):
        """
        :param x: B x T x dim
        :param t: B [x T] x dim
        :return: B x T x dim
        """
        if t.ndim == 2:
            t = t.unsqueeze(1)
        alpha, beta, gamma = self.ada_ln(t)
        y = self.norm(x) * (1 + gamma) + beta
        y = x * (1 + gamma) + beta
        y = self.lstm(y)[0] * alpha
        y = self.dropout(y)
        return x + y


# *** TRANSFORMER BLOCKS aka the "final wrapper" functionally (ln, norm, attn) + ff ***


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int = None,
        heads: int = 4,
        dropout: float = 0.0,
        is_causal: bool = False,
    ):
        super().__init__()
        self.self_attn = SelfAttention(dim, heads, dropout, is_causal)
        self.feedforward = Feedforward(dim, hidden_dim, dropout)

    def forward(self, x, t):
        """
        :param x: B x T x dim
        :param t: B x dim
        :return: B x T x dim
        """
        x = self.self_attn(x, t)
        x = self.feedforward(x, t)
        return x


class WindowedTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int = None,
        heads: int = 4,
        dropout: float = 0.0,
        window_left: int = None,
        window_right: int = None,
        fft_attn: bool = False,
        mm_rope: Optional[int] = None,
    ):
        super().__init__()
        self.self_attn = WindowedSelfAttention(
            dim, heads, dropout, window_left, window_right, fft_attn=fft_attn, mm_rope=mm_rope,
        )
        self.feedforward = Feedforward(dim, hidden_dim, dropout)

    def forward(self, x, t):
        """
        :param x: B x T x dim
        :param t: B x dim
        :return: B x T x dim
        """
        x = self.self_attn(x, t)
        x = self.feedforward(x, t)
        return x


class MMDiWindowedTransformerBlock(nn.Module):
    def __init__(
        self,
        dims: List[int],
        hidden_dim: int = None,
        heads: int = 4,
        dropout: float = 0.0,
        window_left: int = None,
        window_right: int = None,
        fft_attn: bool = False,
    ):
        """
        Similar to the vanilla WindowedTransformerBlock, but with multiple modalities
        having their own transformer blocks
        Args (changes from vanilla):
            dims: list of dimensions of each modality
            window_left: left window sizes for each modality -
                assume all modalities have same mask
            window_right: right window sizes for each modality -
                assume all modalities have same mask
        """
        super().__init__()
        self.joint_attn = MMDiJointAttention(
            dims, heads, dropout, window_left, window_right, fft_attn=fft_attn
        )
        self.feedforwards = nn.ModuleList(
            [Feedforward(dim, hidden_dim, dropout) for dim in dims]
        )

    def forward(self, xs, t):
        """
        :param xs: [B x T x dim] x M, where M is the number of modalities
        :param t: B x dim
        :return: [B x T x dim] x M, where M is the number of modalities
        """
        xs = self.joint_attn(xs, t)
        xs = [ff(x, t) for x, ff in zip(xs, self.feedforwards)]
        return xs


class MMDiTransformerBlockTrunc(nn.Module):
    def __init__(
        self,
        dims: List[int],
        hidden_dim: int = None,
        heads: int = 4,
        dropout: float = 0.0,
        fft_attn: bool = False,
    ):
        """
        Similar to the vanilla WindowedTransformerBlock, but with multiple modalities
        having their own transformer blocks
        Args (changes from vanilla):
            dims: list of dimensions of each modality
            window_lefts: list of left window sizes for each modality
            window_rights: list of right window sizes for each modality
        """
        super().__init__()
        self.attn_layer_trunc = MMDiJointAttentionLayerTrunc(dims, heads=heads)
        self.feedforward = Feedforward(dims[-1], hidden_dim, dropout)

    def forward(self, xs, t):
        """
        :param xs: [B x T x dim] x M, where M is the number of modalities
        :param t: B x dim
        :return: [B x T x dim] x M, where M is the number of modalities
        """
        x = self.attn_layer_trunc(xs)
        x = self.feedforward(x, t)
        return x


class LstmFormerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.lstm = Lstm(dim, dropout)
        self.feedforward = Feedforward(dim, hidden_dim, dropout)

    def forward(self, x, t):
        """
        :param x: B x T x dim
        :param t: B x dim
        :return: B x T x dim
        """
        x = self.lstm(x, t)
        x = self.feedforward(x, t)
        return x