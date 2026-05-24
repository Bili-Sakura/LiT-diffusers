# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from timm.models.layers import DropPath

try:
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.models.modeling_utils import ModelMixin
    from diffusers.utils import BaseOutput
except Exception:  # pragma: no cover
    class BaseOutput(dict):
        def __post_init__(self):
            self.update(self.__dict__)

    class _Config(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as error:
                raise AttributeError(key) from error

    class ConfigMixin:
        config_name = "config.json"

    class ModelMixin(nn.Module):
        pass

    def register_to_config(init):
        def wrapper(self, *args, **kwargs):
            import inspect

            signature = inspect.signature(init)
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.config = _Config({key: value for key, value in bound.arguments.items() if key != "self"})
            init(self, *args, **kwargs)

        return wrapper

from ..lit_layers import (
    LiTCaptionEmbedder,
    LiTCrossAttention,
    LiTLinearAttention,
    LiTSizeEmbedder,
    LiTTimestepEmbedder,
    _t2i_modulate,
    get_2d_sincos_pos_embed,
)


@dataclass
class LiTT2ITransformer2DModelOutput(BaseOutput):
    sample: torch.FloatTensor


class LiTT2IBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        fp32_attention: bool = True,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = LiTLinearAttention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            fp32_attention=fp32_attention,
            kernel_size=kernel_size,
        )
        self.cross_attn = LiTCrossAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep_table: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + timestep_table.reshape(batch_size, 6, -1)
        ).chunk(6, dim=1)
        hidden_states = hidden_states + self.drop_path(
            gate_msa * self.attn(_t2i_modulate(self.norm1(hidden_states), shift_msa, scale_msa), hw=hw)
        )
        hidden_states = hidden_states + self.cross_attn(
            hidden_states, encoder_hidden_states, encoder_attention_mask=encoder_attention_mask
        )
        hidden_states = hidden_states + self.drop_path(
            gate_mlp * self.mlp(_t2i_modulate(self.norm2(hidden_states), shift_mlp, scale_mlp))
        )
        return hidden_states


class LiTT2IFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.scale_shift_table = nn.Parameter(torch.randn(2, hidden_size) / hidden_size**0.5)

    def forward(self, hidden_states: torch.Tensor, timestep_table: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.scale_shift_table[None] + timestep_table[:, None]).chunk(2, dim=1)
        hidden_states = _t2i_modulate(self.norm_final(hidden_states), shift, scale)
        return self.linear(hidden_states)


class LiTT2ITransformer2DModel(ModelMixin, ConfigMixin):
    config_name = "config.json"

    @register_to_config
    def __init__(
        self,
        sample_size: int = 64,
        patch_size: int = 2,
        in_channels: int = 4,
        hidden_size: int = 1152,
        depth: int = 28,
        num_heads: int = 2,
        mlp_ratio: float = 4.0,
        class_dropout_prob: float = 0.1,
        caption_channels: int = 4096,
        model_max_length: int = 120,
        pred_sigma: bool = True,
        drop_path: float = 0.0,
        pe_interpolation: float = 1.0,
        micro_condition: bool = False,
        fp32_attention: bool = True,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.pred_sigma = pred_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if pred_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.pe_interpolation = pe_interpolation
        self.micro_condition = micro_condition
        self.base_size = sample_size // patch_size

        self.t_embedder = LiTTimestepEmbedder(hidden_size)
        self.t_block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        self.x_embedder = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )
        self.y_embedder = LiTCaptionEmbedder(
            in_channels=caption_channels,
            hidden_size=hidden_size,
            uncond_prob=class_dropout_prob,
            token_num=model_max_length,
        )
        if micro_condition:
            self.csize_embedder = LiTSizeEmbedder(hidden_size // 3)
            self.ar_embedder = LiTSizeEmbedder(hidden_size // 3)

        drop_path_rates = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList(
            [
                LiTT2IBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path_rates[index],
                    fp32_attention=fp32_attention,
                    kernel_size=kernel_size,
                )
                for index in range(depth)
            ]
        )
        self.final_layer = LiTT2IFinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize()

    def initialize(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        weight = self.x_embedder.weight.data
        nn.init.xavier_uniform_(weight.view([weight.shape[0], -1]))
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.t_block[1].weight, std=0.02)
        if self.micro_condition:
            nn.init.normal_(self.csize_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.csize_embedder.mlp[2].weight, std=0.02)
            nn.init.normal_(self.ar_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.ar_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.y_embedder.y_proj[0].weight, std=0.02)
        nn.init.normal_(self.y_embedder.y_proj[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.cross_attn.proj.weight, 0)
            nn.init.constant_(block.cross_attn.proj.bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def _build_pos_embed(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos_embed = get_2d_sincos_pos_embed(
            self.config.hidden_size,
            (height, width),
            pe_interpolation=self.pe_interpolation,
            base_size=self.base_size,
        )
        return torch.from_numpy(pos_embed).unsqueeze(0).to(device=device, dtype=dtype)

    def unpatchify(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        channels = self.out_channels
        patch = self.patch_size
        hidden_states = hidden_states.reshape(hidden_states.shape[0], height, width, patch, patch, channels)
        hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
        return hidden_states.reshape(hidden_states.shape[0], channels, height * patch, width * patch)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        return_dict: bool = True,
    ) -> Union[LiTT2ITransformer2DModelOutput, Tuple[torch.Tensor, ...]]:
        batch_size = hidden_states.shape[0]
        height = hidden_states.shape[-2] // self.patch_size
        width = hidden_states.shape[-1] // self.patch_size
        pos_embed = self._build_pos_embed(height, width, hidden_states.device, hidden_states.dtype)

        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=hidden_states.device, dtype=hidden_states.dtype)
        timestep = timestep.to(device=hidden_states.device).reshape(-1)
        if timestep.shape[0] == 1:
            timestep = timestep.expand(batch_size)

        hidden_states = self.x_embedder(hidden_states).flatten(2).transpose(1, 2) + pos_embed
        timestep_emb = self.t_embedder(timestep)
        if self.micro_condition and added_cond_kwargs is not None:
            resolution = added_cond_kwargs.get("resolution")
            aspect_ratio = added_cond_kwargs.get("aspect_ratio")
            if resolution is not None and aspect_ratio is not None:
                csize = self.csize_embedder(resolution, batch_size)
                ar = self.ar_embedder(aspect_ratio, batch_size)
                timestep_emb = timestep_emb + torch.cat([csize, ar], dim=1)

        timestep_table = self.t_block(timestep_emb)
        if encoder_hidden_states.ndim == 5:
            encoder_hidden_states = encoder_hidden_states.squeeze(1)
        caption = self.y_embedder(encoder_hidden_states, train=self.training)
        while caption.ndim > 3:
            caption = caption.squeeze(1)

        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                caption,
                timestep_table,
                encoder_attention_mask=encoder_attention_mask,
                hw=(height, width),
            )

        hidden_states = self.final_layer(hidden_states, timestep_emb)
        hidden_states = self.unpatchify(hidden_states, height, width)

        if not return_dict:
            return (hidden_states,)
        return LiTT2ITransformer2DModelOutput(sample=hidden_states)
