# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _modulate(hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if shift.dim() == hidden_states.dim() - 1:
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
    return hidden_states * (1 + scale) + shift


def _t2i_modulate(hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return hidden_states * (1 + scale) + shift


class LiTLinearAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        kernel_size: int = 5,
        fp32_attention: bool = True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}.")

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.dwc = nn.Conv2d(
            in_channels=head_dim,
            out_channels=head_dim,
            kernel_size=kernel_size,
            groups=head_dim,
            padding=kernel_size // 2,
        )
        self.kernel_function = nn.ReLU()
        self.fp32_attention = fp32_attention

    def forward(self, hidden_states: torch.Tensor, hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        batch_size, num_tokens, channels = hidden_states.shape
        if hw is None:
            height = width = int(num_tokens**0.5)
        else:
            height, width = hw

        query = self.q(hidden_states)
        dtype = query.dtype
        key_value = self.kv(hidden_states).reshape(batch_size, num_tokens, 2, channels).permute(2, 0, 1, 3)
        key, value = key_value[0], key_value[1]

        query = self.kernel_function(query) + 1e-6
        key = self.kernel_function(key) + 1e-6

        query = query.reshape(batch_size, num_tokens, self.num_heads, -1).permute(0, 2, 1, 3).to(dtype)
        key = key.reshape(batch_size, num_tokens, self.num_heads, -1).permute(0, 2, 1, 3).to(dtype)
        value = value.reshape(batch_size, num_tokens, self.num_heads, -1).permute(0, 2, 1, 3).to(dtype)

        if self.fp32_attention:
            query, key, value = query.float(), key.float(), value.float()

        with torch.cuda.amp.autocast(enabled=not self.fp32_attention):
            normalizer = 1 / (query @ key.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)
            key_value = (key.transpose(-2, -1) * (num_tokens**-0.5)) @ (value * (num_tokens**-0.5))
            output = query @ key_value * normalizer
            output = output.transpose(1, 2).reshape(batch_size, num_tokens, channels)
            value_spatial = value.reshape(batch_size * self.num_heads, height, width, -1).permute(0, 3, 1, 2)
            output = output + self.dwc(value_spatial).reshape(batch_size, channels, num_tokens).permute(0, 2, 1)

        output = self.proj(output)
        return self.proj_drop(output)


class LiTTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    @staticmethod
    def timestep_embedding(timesteps: torch.Tensor, embedding_dim: int, max_period: int = 10000) -> torch.Tensor:
        half = embedding_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
        )
        args = timesteps.float()[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if embedding_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        timestep_freq = self.timestep_embedding(timesteps, self.frequency_embedding_size).to(
            dtype=next(self.parameters()).dtype
        )
        return self.mlp(timestep_freq)


class LiTLabelEmbedder(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + int(use_cfg_embedding), hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels: torch.LongTensor, force_drop_ids: Optional[torch.Tensor] = None) -> torch.LongTensor:
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        return torch.where(drop_ids, self.num_classes, labels)

    def forward(
        self,
        labels: torch.LongTensor,
        train: bool = False,
        force_drop_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (train and self.dropout_prob > 0) or force_drop_ids is not None:
            labels = self.token_drop(labels, force_drop_ids)
        return self.embedding_table(labels)


class LiTCaptionEmbedder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        uncond_prob: float,
        token_num: int = 120,
    ):
        super().__init__()
        self.y_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_size, hidden_size),
        )
        self.register_buffer("y_embedding", torch.randn(token_num, in_channels) / in_channels**0.5, persistent=True)
        self.uncond_prob = uncond_prob
        self.token_num = token_num
        self.in_channels = in_channels

    def token_drop(
        self,
        caption: torch.Tensor,
        force_drop_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if force_drop_ids is None:
            drop_ids = torch.rand(caption.shape[0], device=caption.device) < self.uncond_prob
        else:
            drop_ids = force_drop_ids == 1
        return torch.where(drop_ids[:, None, None, None], self.y_embedding, caption)

    def forward(
        self,
        caption: torch.Tensor,
        train: bool = False,
        force_drop_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if caption.ndim == 5:
            caption = caption.squeeze(1)
        if (train and self.uncond_prob > 0) or force_drop_ids is not None:
            caption = self.token_drop(caption, force_drop_ids)
        return self.y_proj(caption)


class LiTSizeEmbedder(LiTTimestepEmbedder):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__(hidden_size=hidden_size, frequency_embedding_size=frequency_embedding_size)
        self.outdim = hidden_size

    def forward(self, sizes: torch.Tensor, batch_size: int) -> torch.Tensor:
        if sizes.ndim == 1:
            sizes = sizes[:, None]
        if sizes.shape[0] != batch_size:
            sizes = sizes.repeat(batch_size // sizes.shape[0], 1)
        batch, dims = sizes.shape
        flat_sizes = sizes.reshape(batch * dims)
        size_freq = self.timestep_embedding(flat_sizes, self.frequency_embedding_size).to(sizes.dtype)
        size_emb = self.mlp(size_freq)
        return size_emb.reshape(batch, dims * self.outdim)


class LiTCrossAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_linear = nn.Linear(hidden_size, hidden_size)
        self.kv_linear = nn.Linear(hidden_size, hidden_size * 2)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, num_tokens, _ = hidden_states.shape
        if encoder_hidden_states.ndim == 4:
            encoder_hidden_states = encoder_hidden_states.squeeze(1)
        sequence_length = encoder_hidden_states.shape[1]

        query = self.q_linear(hidden_states).view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        key_value = self.kv_linear(encoder_hidden_states).view(
            batch_size, sequence_length, 2, self.num_heads, self.head_dim
        )
        key = key_value[:, :, 0].transpose(1, 2)
        value = key_value[:, :, 1].transpose(1, 2)

        attn_mask = None
        if encoder_attention_mask is not None:
            attn_mask = encoder_attention_mask[:, None, None, :].to(dtype=query.dtype)
            attn_mask = (1.0 - attn_mask) * torch.finfo(query.dtype).min

        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        output = output.transpose(1, 2).reshape(batch_size, num_tokens, self.hidden_size)
        output = self.proj(output)
        return self.proj_drop(output)


def get_2d_sincos_pos_embed(
    embed_dim: int,
    grid_size: Tuple[int, int],
    pe_interpolation: float = 1.0,
    base_size: int = 16,
) -> np.ndarray:
    grid_h = np.arange(grid_size[0], dtype=np.float32) / (grid_size[0] / base_size) / pe_interpolation
    grid_w = np.arange(grid_size[1], dtype=np.float32) / (grid_size[1] / base_size) / pe_interpolation
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size[1], grid_size[0]])
    return get_2d_sincos_pos_embed_from_grid(embed_dim, grid)


def get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid: np.ndarray) -> np.ndarray:
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)
