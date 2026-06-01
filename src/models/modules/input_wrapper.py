# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from abc import abstractmethod
import math
from logging import Logger
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from .layers.convolutional_module_layers import (
    DownsamplingConvBlock,
    UpsamplingConvBlock,
    ResidualConvBlock,
)
from omegaconf import OmegaConf
from ...utils.config import instantiate_from_name
from ...utils.enums import FeatName
from ..tools import weights_init
from timm.models.vision_transformer import Mlp


def _compute_fourier_feat_dim(feat_dim: int, num_fourier_freq: int) -> int:
    """compute the resulting feature dimension with the fourier information"""
    return feat_dim + ((num_fourier_freq * feat_dim) * 2)


def create_conv_encoder(
    logger: Logger,
    input_dim: int = 3,
    max_latent_dim: int = 24,
    strides: Tuple[int] = (1, 2, 2),
    causal: bool = False,
    residual: bool = False,
) -> nn.Module:
    base_channels = input_dim
    max_channels = max_latent_dim
    channels = [
        min(base_channels * 2**i, max_channels) for i in range(len(strides) + 1)
    ]

    # conv encoders
    encoder_instantiator = ResidualConvBlock if residual else DownsamplingConvBlock
    enc_layers = [
        encoder_instantiator(
            channels[i], channels[i + 1], stride=strides[i], causal=causal
        )
        for i in range(len(strides))
    ]
    enc_latent = nn.Sequential(*enc_layers)
    enc_latent.apply(lambda x: weights_init(x))

    if logger is not None:
        logger.info(
            f"[input_wrapper.py] conv {encoder_instantiator.__class__.__name__}: {channels}"  # noqa
        )

    return enc_latent


def create_conv_decoder(
    logger: Logger,
    input_dim: int = 3,
    max_latent_dim: int = 24,
    strides: Tuple[int] = (1, 2, 2),
    causal: bool = False,
    residual: bool = False,
    reverse: bool = False,  # no op
) -> nn.Module:
    base_channels = input_dim
    max_channels = max_latent_dim
    channels = [
        min(base_channels * 2**i, max_channels) for i in range(len(strides) + 1)
    ]

    # conv decoders
    decoder_instantiator = ResidualConvBlock if residual else UpsamplingConvBlock
    dec_layers = [
        decoder_instantiator(
            channels[i + 1], channels[i], stride=strides[i], causal=causal
        )
        for i in range(len(strides) - 1, -1, -1)
    ]
    dec_latent = nn.Sequential(*dec_layers)
    dec_latent.apply(lambda x: weights_init(x))

    if logger is not None:
        logger.info(
            f"[input_wrapper.py] conv {decoder_instantiator.__class__.__name__}: {channels}"  # noqa
        )
    return dec_latent


def create_linear_encoder(
    logger: Logger,
    input_dim: int = 3,
    latent_dim: int = 24,
    reverse: bool = False,
) -> nn.Module:
    if logger is not None:
        logger.info(f"[input_wrapper.py] linear encoder: {input_dim} -> {latent_dim}")
    return (
        nn.Linear(latent_dim, input_dim)
        if reverse
        else nn.Linear(input_dim, latent_dim)
    )


def dropout_cond(
    batch: torch.Tensor, uncond_ratio: Optional[float] = None
) -> Dict[str, torch.Tensor]:
    """applies random dropout to conditioning; this is used in a lot of places"""
    ones_like = torch.ones(batch.shape[0:1], device=batch.device)
    # uncond_ratio = 1.0 # testing uncond

    if uncond_ratio is not None:
        cfg_conditional_dropout = torch.bernoulli(ones_like * (1.0 - uncond_ratio))
    else:
        cfg_conditional_dropout = ones_like
    if batch.dim() == 3:
        drop_feature = batch * cfg_conditional_dropout[:, None, None]
    elif batch.dim() == 2:
        drop_feature = batch * cfg_conditional_dropout[:, None]
    else:
        raise NotImplementedError(f"dim {batch.dim()} not supported")
    return drop_feature


class TimeAlignedCondWrapper(nn.Module):
    """helper function containing logic for time-aligned conditioning"""

    def __init__(self, handle: str, num_fourier_freq: int):
        super().__init__()
        self.handle = handle
        self.num_fourier_freq = num_fourier_freq

    def _fourier_encode(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Fourier encoding to a tensor."""
        *batch_axes, x_dim = x.shape
        coeffs = 2.0 ** torch.arange(self.num_fourier_freq, device=x.device)
        scaled = (x[..., None] * coeffs).reshape(
            (*batch_axes, x_dim * self.num_fourier_freq)
        )
        return torch.cat(
            [
                x,
                torch.sin(torch.cat([scaled, scaled + torch.pi / 2.0], dim=-1)),
            ],
            dim=-1,
        )

    def _encode_and_drop(
        self,
        encoder: nn.Module,
        x: torch.Tensor,
        uncond_ratio: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        """helper to run the encoders relevant to the conditioning and apply dropout"""
        x_embed = encoder(x, **kwargs)

        # add fourier info if needed
        if self.num_fourier_freq is not None:
            x_embed = self._fourier_encode(x_embed)

        # dropout
        x_drop = dropout_cond(x_embed, uncond_ratio=uncond_ratio)
        return x_drop

    def _handle_concatenate_conditioning(
        self,
        condition: torch.Tensor,
        all_conditioning: List[torch.Tensor] | torch.Tensor,
    ):
        if self.handle == "concat":
            if len(all_conditioning) == 0:
                all_conditioning = condition
            else:
                all_conditioning = torch.cat([all_conditioning, condition], dim=-1)
        elif self.handle == "append":
            all_conditioning.append(condition)
        else:
            raise NotImplementedError(
                f"feet conditioning handler {self.handle} not implemented"
            )
        return all_conditioning

    @abstractmethod
    def process_and_aggreg_conditioning(
        self,
        batch: Dict[str, torch.Tensor],
        all_conditioning: List[torch.Tensor] | torch.Tensor,
        uncond_ratio: Optional[float] = None,
    ):
        raise NotImplementedError(
            f"process_and_aggreg_conditioning not implemented for \
            {self.__class__.__name__}"
        )


class HeightEncoderWrapper(TimeAlignedCondWrapper):
    """2D dense point conditioning wrapper"""

    def __init__(
        self,
        handle: str,
        num_fourier_freq: int,
        local: bool = False,
        fourier_dim: int = 16,
        latent_dim: int = 512,
        **kwargs,
    ):
        super().__init__(handle=handle, num_fourier_freq=num_fourier_freq)
        self.local = local
        self.latent_dim = latent_dim
        self.p2d_feat_name = FeatName.LO6D_MESH2D.v

        # Encoder height
        self.fourier_dim = fourier_dim
        self.mlp_height = nn.Sequential(
            nn.Linear(self.fourier_dim * 2, latent_dim), 
            nn.GELU(), 
            nn.Linear(latent_dim, latent_dim)
        )
        self.null_height = nn.Embedding(num_embeddings=1, 
                                        embedding_dim=latent_dim)
         
        nn.init.xavier_uniform_(self.null_height.weight)
        
    def forward(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> List[torch.Tensor] | torch.Tensor:
        c = self.encode_height(batch)
        return c

    def encode_height(self, batch):
        """
        :param t: B-dimensional tensor with time steps in [0, 1]
        :return: B x dim tensor containing time embedding
        """
        p2d =  batch[self.p2d_feat_name]
        height = batch.get('body_height', None)
        if height is None:
            height = torch.zeros([len(p2d)]).to(p2d)
        
        # normalize height
        min_height = 1.4
        max_height = 2.0
        height = (height - min_height) / (max_height - min_height)

        valid = height > 0.0
        height = height.view(-1, 1)

        fourier_dim = self.fourier_dim
        emb = math.log(10_000) / (fourier_dim - 1)
        emb = torch.exp(torch.arange(fourier_dim) * (-emb)).to(height)
        emb = height * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

        emb = self.mlp_height(emb)
        emb[~valid] = self.null_height.weight[0].to(emb)

        return emb.view(-1, self.latent_dim)


class VideoFeatureEncoderWrapper(TimeAlignedCondWrapper):
    """2D dense point conditioning wrapper"""

    def __init__(
        self,
        handle: str,
        num_fourier_freq: int,
        local: bool = False,
        pos_embed_dim: int = 16,
        latent_dim: int = 512,
        **kwargs,
    ):
        super().__init__(handle=handle, num_fourier_freq=num_fourier_freq)
        self.local = local
        self.p2d_feat_name = FeatName.LO6D_MESH2D.v

        fourier_dim = _compute_fourier_feat_dim(2, num_fourier_freq) 
        self.ln = nn.Linear(fourier_dim, pos_embed_dim)
        self.mlp = Mlp(595 * pos_embed_dim, 
                       hidden_features = latent_dim, 
                       out_features = latent_dim, 
                       drop = 0)
        
        self.vis_emb = nn.Embedding(num_embeddings=2, 
                                    embedding_dim=pos_embed_dim)

        # For PHMR features
        self.mlp_smpl = Mlp(1024, 
                           hidden_features = latent_dim, 
                           out_features = latent_dim, 
                           drop = 0)
        
    def process_and_aggreg_conditioning(
        self,
        batch: Dict[str, torch.Tensor],
        all_conditioning: List[torch.Tensor] | torch.Tensor,
        uncond_ratio: Optional[float] = None,
    ) -> List[torch.Tensor] | torch.Tensor:
        assert self.p2d_feat_name in batch, "need to have coarse mesh for 2D projection"

        c_p2d = self.encode_p2d(batch)
        c_img = self.encode_imgfeat(batch)
        c = c_p2d + c_img

        all_conditioning = self._handle_concatenate_conditioning(
            c, all_conditioning
        )
        return all_conditioning
    
    def encode_imgfeat(self, batch):
        imgfeat = batch['imgfeat']
        smpl_token = imgfeat[..., 0, :]
        c = self.mlp_smpl(smpl_token) 
        return c
    
    def encode_p2d(self, batch):
        # Turn 2D points into B x T x J x 3 (with conf)
        p2d = batch[self.p2d_feat_name]
        p2d = p2d.reshape(*p2d.shape[:-1], -1, 3)
        conf = (p2d[..., [-1]] > 0.5).float() # have to debug
        p2d = p2d[..., :2]

        # Convert to ray directions
        cam_k = batch['cam_k'].to(p2d)
        fx = cam_k[..., 0, 0].view(*p2d.shape[:2],1,1)
        fy = cam_k[..., 1, 1].view(*p2d.shape[:2],1,1)
        cx = cam_k[..., 0, 2].view(*p2d.shape[:2],1,1)
        cy = cam_k[..., 1, 2].view(*p2d.shape[:2],1,1)
        fxy = torch.cat([fx, fy], dim=-1)
        cxy = torch.cat([cx, cy], dim=-1)

        p2d = 2 * (p2d - cxy) / (fxy + 1e-3)

        # Forward encode
        self.ln = self.ln.to(p2d)
        self.mlp = self.mlp.to(p2d)

        c = self._fourier_encode(p2d)
        c = self.ln(c) + self.vis_emb.weight[0]
        c = c * conf + self.vis_emb.weight[1] * (1-conf) 
        
        c = c.flatten(-2, -1)
        c = self.mlp(c)
        return c


class SparseMeshEncoderWrapper(TimeAlignedCondWrapper):
    """2D dense point conditioning wrapper"""

    def __init__(
        self,
        handle: str,
        num_fourier_freq: int,
        local: bool = False,
        latent_dim: int = 512,
        vel_latent_dim: int = 32,
        **kwargs,
    ):
        super().__init__(handle=handle, num_fourier_freq=num_fourier_freq)
        self.local = local

        # For world-lifted then root-centered lod
        self.mlp_lod = Mlp(595 * 3, 
                        hidden_features = 1024, 
                        out_features = latent_dim, 
                        drop = 0)
        

        # For world-lifted velocity
        self.mlp_vel = Mlp(3, 
                        hidden_features = vel_latent_dim, 
                        out_features = vel_latent_dim, 
                        drop = 0)
        
        # For invisible embedding (next step)
        output_dim = latent_dim+vel_latent_dim
        self.invis_emb = nn.Embedding(num_embeddings=1, 
                                      embedding_dim=output_dim)
        
        
    def process_and_aggreg_conditioning(
        self,
        batch: Dict[str, torch.Tensor],
        all_conditioning: List[torch.Tensor] | torch.Tensor,
        uncond_ratio: Optional[float] = None,
    ) -> List[torch.Tensor] | torch.Tensor:

        c_lod = self.encode_lod(batch)
        c_vel = self.encode_vel(batch)
        c = torch.cat([c_lod, c_vel], dim=-1)

        c = self.encode_invisible(c, batch)

        all_conditioning = self._handle_concatenate_conditioning(
            c, all_conditioning
        )
        return all_conditioning
    
    def encode_lod(self, batch):
        lod = batch['lo6d_mesh_lift']
        c = self.mlp_lod(lod)
        return c
    
    def encode_vel(self, batch):
        vel = batch['lo6d_vel_lift']
        c = self.mlp_vel(vel)
        return c
    
    def encode_invisible(self, c, batch):
        valid = batch.get('valid_frame')
        if valid is None:
            return c
        
        valid = valid.bool()
        c[~valid] = self.invis_emb.weight[0].to(c)
        return c


class NoCondWrapper(nn.Module):
    """Wraper module for handling unconditional motion generation"""

    def __init__(
        self,
        model: nn.Module,
    ):
        super().__init__()
        self.model = model

    def prepare_cond(
        self,
        batch: Dict[str, torch.Tensor],
        output_length: int,
        uncond_ratio: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """no conditioning, so return empty dictionary"""
        return {}

    def forward(self, x, t, **kwargs):
        """
        :param x: B x T x input_dim samples (e.g. for diffusion it's the noise)
        :param t: B-dimensional time step tensor in [0, 1]
        :return: B x T x input_dim model output samples (eg. for diffusion its denoised)
        """
        # forward model
        x = self.model(x, t, **kwargs)
        return x


class CondAggregateWrapper(nn.Module):
    """Wrapper module for handling conditioning aggregation"""

    def __init__(
        self,
        model: nn.Module,
        logger: Logger,
        time_aligned_conditioning_cfgs: Dict[str, OmegaConf] = {},
        static_conditioning_cfgs: Dict[str, OmegaConf] = {},
        version: str = "naive",
    ):
        super().__init__()
        # First handle all of the conditioning that is time-aligned
        time_aligned_conditioning = []
        for k in time_aligned_conditioning_cfgs.keys():
            cfg = time_aligned_conditioning_cfgs[k]
            instantiated_module = instantiate_from_name(
                cfg.module_name, logger=logger, **cfg.kwargs
            )
            time_aligned_conditioning.append(instantiated_module)
        self.time_aligned_conditioning = nn.ModuleList(time_aligned_conditioning)

        # Now handle all of the conditioning that is not time-aligned
        # (usually just a single token that can be added with the timestamp)
        static_condition = []
        static_conditioning = []
        for k in static_conditioning_cfgs.keys():
            cfg = static_conditioning_cfgs[k]
            instantiated_module = instantiate_from_name(
                cfg.module_name, logger=logger, **cfg.kwargs
            )
            
            static_condition.append(k)
            static_conditioning.append(instantiated_module)

        self.static_condition = static_condition
        self.static_conditioning = nn.ModuleList(static_conditioning)

        self.model = model
        self.version = version

        if version == "fusion":
            self.mlp = Mlp(595*3, 
                        hidden_features = model.d_model, 
                        out_features = model.d_model, 
                        norm_layer = nn.LayerNorm,
                        drop = 0)
            self.norm_x = nn.LayerNorm(model.d_model)


    def prepare_cond(
        self,
        batch: Dict[str, torch.Tensor],
        output_length: int,
        uncond_ratio: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """applies random dropout to trajectory conditioning"""
        all_conditioning = []
        for wrapper in self.time_aligned_conditioning:
            all_conditioning = wrapper.process_and_aggreg_conditioning(
                batch,
                all_conditioning,
                uncond_ratio=uncond_ratio,
            )

        model_inputs = {"time_aligned_feat": all_conditioning}

        # lets add id info sometimes too if it exists:
        for name, wrapper in zip(self.static_condition, self.static_conditioning):
            static_feature = wrapper(batch)
            if static_feature.dim() > 2:
                # pool together the features
                maxpool = nn.MaxPool1d(kernel_size=static_feature.shape[1])
                static_feature = (
                    maxpool(static_feature.permute(0, 2, 1))
                    .permute(0, 2, 1)
                    .contiguous()
                )
                static_feature = static_feature.squeeze(1)

            static_feature = dropout_cond(static_feature, uncond_ratio=uncond_ratio)
            model_inputs.update({name: static_feature})

        return model_inputs

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        time_aligned_feat: List[torch.Tensor] | torch.Tensor,
        **kwargs,
    ):
        """
        :param x: B x T x input_dim samples (e.g. for diffusion it's the noise)
        :param t: B-dimensional time step tensor in [0, 1]
        :param feat: B x T x feat_dim tensor, could be a list if multimodal
        :returns
            if version == 'naive' B x T x (input_dim + feat_dim) model output samples
                (e.g. for diffusion its the denoised)
            if version == 'mmdi' [B x T x feat_dim, B x T x input_dim] list
        """
        if len(time_aligned_feat) > 0:
            if self.version == "naive":
                # concatenate audio with input
                x = torch.cat([x, time_aligned_feat], dim=-1)

            elif self.version == "fusion":
                x = self.norm_x(self.mlp(x))
                x = torch.cat([x, time_aligned_feat], dim=-1)

            elif self.version == "mmdi":
                # NOTE: x needs to be the last modality passed through
                x = [time_aligned_feat, x]

            else:
                raise NotImplementedError(f"multimodal {self.version} not implemented")

        # forward model
        x = self.model(x, t, **kwargs)
        return x