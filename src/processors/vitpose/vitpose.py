# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from functools import partial
from timm.layers import drop_path, to_2tuple, trunc_normal_
from collections import OrderedDict

from .utils import *


class ViTPose(nn.Module):
    def __init__(self, checkpoint_path):
        super(ViTPose, self).__init__()

        # Backbone configuration
        self.backbone = vit_huge()
        in_channels = 1280

        # Decoder Head
        self.deconv_layers = make_deconv(in_channels=in_channels, out_channels=256, num_layers=2)
        self.final_layer = nn.Conv2d(256, 17, kernel_size=(1, 1))
        
        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
            self.eval()

    def load_checkpoint(self, path):
        """
        Loads weights from a checkpoint, handling the specific key mapping.
        """
        state_dict = torch.load(path, map_location='cpu', weights_only=True)
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
            
        # Remove 'keypoint_head.' prefix if present
        clean_state_dict = OrderedDict([
            (k.replace('keypoint_head.', ''), v) for k, v in state_dict.items()
        ])
        
        self.load_state_dict(clean_state_dict, strict=True)

    @staticmethod
    def get_inference_dataset(imgfiles, bboxes):
        """
        Convenience wrapper to initialize the dataset.
        """
        return InferenceDataset(imgfiles, bboxes)

    @torch.no_grad()
    def keypoints_from_heatmaps(self, heatmaps, center, scale):
        """
        Convenience wrapper to post-process heatmaps into keypoints.
        """
        # Ensure scale is the correct shape [N, 2]
        if scale.dim() == 1:
            scale = scale[:, None].repeat(1, 2)

        # Convert to numpy for the post-processing utility
        scale_np = scale.cpu().numpy()
        center_np = center.cpu().numpy()
        heatmaps_np = heatmaps.cpu().numpy()

        # Call the refactored utility function
        kpts, val = keypoints_from_heatmaps(heatmaps_np, center_np, scale_np)
        
        # Concatenate keypoints (x,y) and confidence (val)
        vitpose_preds = torch.concat([torch.tensor(kpts),
                                      torch.tensor(val)], dim=-1)

        return vitpose_preds

    @torch.no_grad()
    def forward(self, img_input):
        """
        Args:
            img_input: Tensor of shape [B, 3, 256, 256]
        Returns:
            heatmaps: Tensor of shape [B, 17, 64, 64]
        """
        # Crop input: 256x256 -> 256x192 (H x W)
        img_input = img_input[:, :, :, 32:-32]
        
        output = self.backbone(img_input)
        output = self.deconv_layers(output)
        output = self.final_layer(output)

        # Pad back to 64x64 heatmaps (Original output is 64x48)
        hm = torch.zeros([output.shape[0], 17, 64, 64], device=output.device)
        hm[..., 8:-8] = output
        
        return hm


# --- Factory Functions ---
def vit_large():
    return ViT(
        img_size=(256, 192),
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        ratio=1,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.55,
    )


def vit_huge():
    return ViT(
        img_size=(256, 192),
        patch_size=16,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        ratio=1,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.55,
    )


class ViT(nn.Module):
    def __init__(self, img_size=(256, 192), patch_size=16, in_chans=3, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., 
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=None, use_checkpoint=False, 
                 ratio=1, last_norm=True):
        super().__init__()
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.embed_dim = embed_dim
        self.use_checkpoint = use_checkpoint

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, 
            embed_dim=embed_dim, ratio=ratio
        )
        num_patches = self.patch_embed.num_patches

        # Positional Embedding (num_patches + 1 for CLS token compatibility)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, 
                qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], 
                norm_layer=norm_layer
            )
            for i in range(depth)
        ])

        self.last_norm = norm_layer(embed_dim) if last_norm else nn.Identity()

    def init_weights(self):
        trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B, C, H, W = x.shape
        x, (Hp, Wp) = self.patch_embed(x)

        if self.pos_embed is not None:
            # ViTPose specific: Add pos_embed[:, 1:] (patches) + pos_embed[:, :1] (CLS position)
            # This preserves weight compatibility with the pre-trained model.
            x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]

        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)

        x = self.last_norm(x)
        x = x.permute(0, 2, 1).reshape(B, -1, Hp, Wp).contiguous()
        return x


# --- Building Blocks ---
class PatchEmbed(nn.Module):
    def __init__(self, img_size=(256, 192), patch_size=16, in_chans=3, embed_dim=768, ratio=1):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0]) * (ratio ** 2)

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, 
            stride=(patch_size[0] // ratio), 
            padding=4 + 2 * (ratio // 2 - 1)
        )

    def forward(self, x):
        x = self.proj(x)
        Hp, Wp = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)
        return x, (Hp, Wp)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, 
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)
    

def make_deconv(in_channels, out_channels=256, num_layers=2):
    layers = []
    planes = out_channels
    for i in range(num_layers):
        layers.append(nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=planes,
            kernel_size=4,
            stride=2,
            padding=1,
            bias=False
        ))
        layers.append(nn.BatchNorm2d(planes))
        layers.append(nn.ReLU(inplace=True))
        in_channels = planes
    return nn.Sequential(*layers)