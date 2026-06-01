# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ...tools import weights_init
from ....utils.distrib import broadcast_tensors

# Adapted from audio2photoreal VQ: vanilla


def default(val, d):
    return val if val is not None else d


def uniform_init(*shape: int):
    t = torch.empty(shape)
    nn.init.kaiming_uniform_(t)
    return t


class EuclideanCodebook(nn.Module):
    """Codebook with Euclidean distance.
    Args:
        dim (int): Dimension.
        n_tokens (int): Codebook size.
        kmeans_init (bool): Whether to use k-means to initialize the codebooks.
            If set to true, run the k-means algorithm on the first training batch and
            use the learned centroids as initialization.
        kmeans_iters (int): Number of iterations used for k-means algorithm at
            initialization.
        decay (float): Decay for exponential moving average over the codebooks.
        epsilon (float): Epsilon value for numerical stability.
        threshold_ema_dead_code (int): Threshold for dead code expiration. Replace any
            codes that have an exponential moving average cluster size less than the
            specified threshold with randomly selected vector from the current batch.
    """

    def __init__(
        self,
        dim: int,
        n_tokens: int,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        threshold_ema_dead_code: int = 2,
    ):
        super().__init__()
        self.decay = decay
        init_fn = uniform_init if not kmeans_init else torch.zeros
        embed = init_fn(n_tokens, dim)

        self.n_tokens = n_tokens

        self.kmeans_iters = kmeans_iters
        self.epsilon = epsilon
        self.threshold_ema_dead_code = threshold_ema_dead_code

        self.register_buffer("inited", torch.Tensor([not kmeans_init]))
        self.register_buffer("cluster_size", torch.zeros(n_tokens))
        self.register_buffer("embed", embed)
        self.register_buffer("embed_avg", embed.clone())

    @staticmethod
    def ema_inplace(moving_avg, new, decay: float):
        moving_avg.data.mul_(decay).add_(new, alpha=(1 - decay))

    @staticmethod
    def laplace_smoothing(x, n_categories: int, epsilon: float = 1e-5):
        return (x + epsilon) / (x.sum() + n_categories * epsilon)

    @staticmethod
    def sample_vectors(samples, num: int):
        num_samples, device = samples.shape[0], samples.device

        if num_samples >= num:
            indices = torch.randperm(num_samples, device=device)[:num]
        else:
            indices = torch.randint(0, num_samples, (num,), device=device)

        return samples[indices]

    def kmeans(self, samples, num_clusters: int, num_iters: int = 10):
        dim, dtype = samples.shape[-1], samples.dtype

        means = self.sample_vectors(samples, num_clusters)

        for _ in range(num_iters):
            diffs = rearrange(samples, "n d -> n () d") - rearrange(
                means, "c d -> () c d"
            )
            dists = -(diffs**2).sum(dim=-1)

            buckets = dists.max(dim=-1).indices
            bins = torch.bincount(buckets, minlength=num_clusters)
            zero_mask = bins == 0
            bins_min_clamped = bins.masked_fill(zero_mask, 1)

            new_means = buckets.new_zeros(num_clusters, dim, dtype=dtype)
            new_means.scatter_add_(0, repeat(buckets, "n -> n d", d=dim), samples)
            new_means = new_means / bins_min_clamped[..., None]

            means = torch.where(zero_mask[..., None], means, new_means)

        return means, bins

    @torch.jit.ignore
    def init_embed_(self, data):
        if self.inited:
            return

        embed, cluster_size = self.kmeans(data, self.n_tokens, self.kmeans_iters)
        self.embed.data.copy_(embed)
        self.embed_avg.data.copy_(embed.clone())
        self.cluster_size.data.copy_(cluster_size)
        self.inited.data.copy_(torch.Tensor([True]))
        # Make sure all buffers across workers are in sync after initialization
        broadcast_tensors(self.buffers())

    def replace_(self, samples, mask):
        modified_codebook = torch.where(
            mask[..., None],
            self.sample_vectors(samples, self.n_tokens),
            self.embed,
        )
        self.embed.data.copy_(modified_codebook)

    def expire_codes_(self, batch_samples):
        if self.threshold_ema_dead_code == 0:
            return

        expired_codes = self.cluster_size < self.threshold_ema_dead_code
        if not torch.any(expired_codes):
            return

        batch_samples = rearrange(batch_samples, "... d -> (...) d")
        self.replace_(batch_samples, mask=expired_codes)
        broadcast_tensors(self.buffers())

    def preprocess(self, x):
        x = rearrange(x, "... d -> (...) d")
        return x

    def quantize(self, x):
        embed = self.embed.t()
        dist = -(
            x.pow(2).sum(1, keepdim=True)
            - 2 * x @ embed
            + embed.pow(2).sum(0, keepdim=True)
        )
        embed_ind = dist.max(dim=-1).indices
        return embed_ind

    def postprocess_emb(self, embed_ind, shape):
        return embed_ind.view(*shape[:-1])

    def dequantize(self, embed_ind):
        quantize = F.embedding(embed_ind, self.embed)
        return quantize

    def encode(self, x):
        shape = x.shape
        x = self.preprocess(x)
        embed_ind = self.quantize(x)
        embed_ind = self.postprocess_emb(embed_ind, shape)
        return embed_ind

    def decode(self, embed_ind):
        quantize = self.dequantize(embed_ind)
        return quantize

    def forward(self, x):
        shape, dtype = x.shape, x.dtype
        x = self.preprocess(x)

        self.init_embed_(x)

        embed_ind = self.quantize(x)
        embed_onehot = F.one_hot(embed_ind, self.n_tokens).type(dtype)
        embed_ind = self.postprocess_emb(embed_ind, shape)
        quantize = self.dequantize(embed_ind)

        if self.training:
            # We do the expiry of code at that point as buffers are in sync
            # and all the workers will take the same decision.
            self.expire_codes_(x)
            self.ema_inplace(self.cluster_size, embed_onehot.sum(0), self.decay)
            embed_sum = x.t() @ embed_onehot
            self.ema_inplace(self.embed_avg, embed_sum.t(), self.decay)
            cluster_size = (
                self.laplace_smoothing(self.cluster_size, self.n_tokens, self.epsilon)
                * self.cluster_size.sum()
            )
            embed_normalized = self.embed_avg / cluster_size.unsqueeze(1)
            self.embed.data.copy_(embed_normalized)

        return quantize


class VQQuantizer(nn.Module):
    """Vector quantization implementation.
    Currently supports only euclidean distance.
    Args:
        dim (int): Dimension
        n_tokens (int): Codebook size
        codebook_dim (int): Codebook dimension. If not defined, uses the specified
            dimension in dim.
        decay (float): Decay for exponential moving average over the codebooks.
        epsilon (float): Epsilon value for numerical stability.
        kmeans_init (bool): Whether to use kmeans to initialize the codebooks.
        kmeans_iters (int): Number of iterations used for kmeans initialization.
        threshold_ema_dead_code (int): Threshold for dead code expiration.
            Replace any codes that have an exponential moving average cluster size less
            than specified threshold with randomly selected vector from current batch.
    """

    def __init__(
        self,
        dim: int,
        n_tokens: int,
        codebook_dim=None,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        kmeans_init: bool = True,
        kmeans_iters: int = 50,
        threshold_ema_dead_code: int = 2,
    ):
        super().__init__()
        _codebook_dim: int = default(codebook_dim, dim)

        requires_projection = _codebook_dim != dim
        self.project_in = (
            nn.Linear(dim, _codebook_dim) if requires_projection else nn.Identity()
        )
        self.project_out = (
            nn.Linear(_codebook_dim, dim) if requires_projection else nn.Identity()
        )
        self.project_in.apply(lambda x: weights_init(x))
        self.project_out.apply(lambda x: weights_init(x))

        self.epsilon = epsilon

        self._codebook = EuclideanCodebook(
            dim=_codebook_dim,
            n_tokens=n_tokens,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            decay=decay,
            epsilon=epsilon,
            threshold_ema_dead_code=threshold_ema_dead_code,
        )

    @property
    def codebook(self):
        return self._codebook.embed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: B x dim input tensor
        :return: quantize: B x dim tensor containing reconstruction after quantization
                 embed_ind: B-dimensional tensor containing embedding indices
                 loss: scalar tensor containing commitment loss
        """
        device = x.device
        x = self.project_in(x)

        z = self._codebook(x)

        loss = torch.tensor([0.0], device=device, requires_grad=self.training)
        if self.training:
            z = x + (z - x).detach()
            commit_loss = F.mse_loss(z.detach(), x)
            loss = loss + commit_loss

        z = self.project_out(z)
        return {"recon": z, "vq_loss": loss}


class ResidualVQQuantizer(nn.Module):
    """Residual vector quantization implementation.
    Follows Algorithm 1. in https://arxiv.org/pdf/2107.03312.pdf
    """

    def __init__(
        self,
        n_tokens: int,
        latent_dim: int,
        n_quantizers: int = 1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                VQQuantizer(
                    n_tokens=n_tokens,
                    dim=latent_dim,
                    codebook_dim=latent_dim * 2,
                )
                for _ in range(n_quantizers)
            ]
        )

    def forward(self, x):
        """
        :param x: B x dim tensor
        :return: quantized_out: B x dim tensor
                 out_indices: B x n_q LongTensor containing indices for each quantizer
                 out_losses: scalar tensor containing commitment loss
        """
        z = 0.0
        residual = x

        loss = 0.0
        for layer in self.layers:
            ret = layer(residual)
            residual = residual - ret["recon"]
            z = z + ret["recon"]
            loss = loss + ret["vq_loss"]

        loss = loss / len(self.layers)
        return {"recon": z, "vq_loss": loss}


# Adapted from Chatting Codec CVQ
# NOTE: there is a bug, not training properly


def feature_codebook_dist(x, codebook):
    """
    :param x: B x D tensor
    :param codebook: K x D tensor
    :return: B x K tensor containing squared l2 distance of each feature to token
    """
    dist = (
        torch.sum(x**2, dim=1, keepdim=True)
        + torch.sum(codebook**2, dim=-1)
        - 2 * torch.einsum("bd, dn-> bn", x, rearrange(codebook, "n d-> d n"))
    )
    return dist


class CVQQuantizer(nn.Module):
    """Online Clustered Codebook VQ: updates dead codebook and applies sparsity via
    contrastive loss"""

    def __init__(
        self,
        n_tokens: int,
        dim: int,
        beta: float = 0.1,
        feature_pool_batches: int = 5,  # last five batches as feature pool
        contrastive_loss: bool = False,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.dim = dim
        self.beta = beta
        self.decay = 0.99
        self.feature_pool_batches = feature_pool_batches
        self.contrastive_loss = contrastive_loss

        self.codebook = nn.Embedding(self.n_tokens, self.dim)
        self.codebook.weight.data.uniform_(-1.0 / self.n_tokens, 1.0 / self.n_tokens)
        self.register_buffer("token_prob", torch.zeros(self.n_tokens))
        self.register_buffer("feature_pool", torch.zeros(0, self.dim))
        self.register_buffer(
            "feature_pool_batch_sizes", torch.zeros(0, dtype=torch.int32)
        )

    def _update_feature_pool(self, x):
        if self.feature_pool_batch_sizes.shape[0] >= self.feature_pool_batches:
            # remove outdated caches features
            self.feature_pool = self.feature_pool[self.feature_pool_batch_sizes[0] :, :]
            self.feature_pool_batch_sizes = self.feature_pool_batch_sizes[1:]

        # add new features
        self.feature_pool = torch.cat([self.feature_pool, x])
        self.feature_pool_batch_sizes = torch.cat(
            [
                self.feature_pool_batch_sizes,
                torch.ones(
                    1,
                    dtype=torch.int32,
                    device=self.feature_pool_batch_sizes.device,
                )
                * x.shape[0],
            ]
        )
        # broadcast to all workers
        broadcast_tensors(self.buffers())

    def forward(self, x: torch.Tensor):
        """
        :param x: ... x dim input tensor to quantize
        :param training: whether in training mode or not (updates codebook)
        :return:
            recon: ... x dim reconstructed tensor
            va_loss: scalar value containing the vq loss
        """
        shape = x.shape
        x = x.view(-1, x.shape[-1])

        # find nearest neighbors
        dist = feature_codebook_dist(x.detach(), self.codebook.weight)
        indices = torch.argmin(dist, dim=-1)

        # quantize
        onehot = torch.zeros(x.shape[0], self.n_tokens, device=x.device)
        onehot.scatter_(1, indices.unsqueeze(1), 1)
        z = torch.matmul(onehot, self.codebook.weight)

        # loss and gradient
        loss = self.beta * torch.mean((z.detach() - x) ** 2) + torch.mean(
            (z - x.detach()) ** 2
        )
        z = x + (z - x).detach()
        # restore shape
        z = z.view(shape)

        # update codebook
        if self.training:
            self._update_feature_pool(x.detach())
            # average usage of each token
            batch_token_probs = torch.mean(onehot, dim=0)
            self.token_prob.mul_(self.decay).add_(
                batch_token_probs, alpha=1 - self.decay
            )
            # distance-based random sampling of anchors from feature pool
            d = feature_codebook_dist(self.feature_pool, self.codebook.weight)
            norm_distance = nn.functional.softmax(d.t(), dim=1)
            prob = torch.multinomial(norm_distance, num_samples=1).view(-1)
            anchor_feat = self.feature_pool[prob]
            # update codebook based on average usage and selected anchor features
            decay = (
                torch.exp(
                    -(self.token_prob * self.n_tokens * 10) / (1 - self.decay) - 1e-3
                )
                .unsqueeze(1)
                .repeat(1, self.dim)
            )
            self.codebook.weight.data = (
                self.codebook.weight.data * (1 - decay) + anchor_feat * decay
            )
        # contrastive loss for sparsity
        if self.contrastive_loss and self.training:
            sort_distance, indices = d.sort(dim=0)
            dis_pos = sort_distance[
                -max(1, int(sort_distance.size(0) / self.n_tokens)) :, :
            ].mean(dim=0, keepdim=True)
            dis_neg = sort_distance[: int(sort_distance.size(0) * 1 / 2), :]
            dis = torch.cat([dis_pos, dis_neg], dim=0).t() / 0.07  # 0.07 is temp
            contrastive_loss = F.cross_entropy(
                dis,
                torch.zeros((dis.size(0),), dtype=torch.long, device=dis.device),
            )
            loss += contrastive_loss

        return {"recon": z, "vq_loss": loss}


class ResidualCVQQuantizer(nn.Module):
    def __init__(
        self,
        n_tokens: int,
        latent_dim: int,
        n_quantizers: int = 1,
        beta: float = 0.1,
        feature_pool_batches: int = 5,  # last five batches as feature pool
        contrastive_loss: bool = False,
    ):
        super().__init__()
        self.n_quantizers = n_quantizers
        self.quantizers = nn.ModuleList(
            [
                CVQQuantizer(
                    n_tokens,
                    latent_dim,
                    beta,
                    feature_pool_batches,
                    contrastive_loss,
                )
                for _ in range(n_quantizers)
            ]
        )

    def forward(self, x):
        """
        :param x: ... x dim input tensor to quantize
        :return:
            recon: ... x dim reconstructed tensor
            vq_loss: scalar value containing the vq loss
        """
        z = 0.0
        residual = x
        loss = 0.0

        for quantizer in self.quantizers:
            ret = quantizer(residual)
            residual = residual - ret["recon"]
            z = z + ret["recon"]
            loss = loss + ret["vq_loss"]

        loss = loss / self.n_quantizers

        return {"recon": z, "vq_loss": loss}