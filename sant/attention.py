from __future__ import annotations

import math

import torch
from torch import nn


def symmetric_diag_gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Pairwise symmetric KL for diagonal Gaussian tokens.

    Args:
        mu: [batch, events, dim]
        logvar: [batch, events, dim]
    Returns:
        distance: [batch, events, events]
    """
    var = logvar.exp().clamp_min(1e-8)
    mu_i = mu.unsqueeze(2)
    mu_j = mu.unsqueeze(1)
    var_i = var.unsqueeze(2)
    var_j = var.unsqueeze(1)
    logvar_i = logvar.unsqueeze(2)
    logvar_j = logvar.unsqueeze(1)

    kl_ij = 0.5 * (logvar_j - logvar_i + (var_i + (mu_i - mu_j).pow(2)) / var_j - 1.0).sum(dim=-1)
    kl_ji = 0.5 * (logvar_i - logvar_j + (var_j + (mu_j - mu_i).pow(2)) / var_i - 1.0).sum(dim=-1)
    return 0.5 * (kl_ij + kl_ji) / max(mu.shape[-1], 1)


class InfoGeoSelfAttention(nn.Module):
    """Self-attention with an information-geometric distance penalty."""

    def __init__(self, model_dim: int, num_heads: int, dropout: float = 0.1, info_geo_alpha: float = 0.08):
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.head_dim = model_dim // num_heads
        self.info_geo_alpha = float(info_geo_alpha)
        self.qkv = nn.Linear(model_dim, 3 * model_dim)
        self.out = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.rel_pos_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        token_mu: torch.Tensor,
        token_logvar: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, events, dim = x.shape
        qkv = self.qkv(x).view(batch, events, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, N, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        dist = symmetric_diag_gaussian_kl(token_mu, token_logvar)
        scores = scores - self.info_geo_alpha * dist.unsqueeze(1)

        positions = torch.arange(events, device=x.device)
        rel = (positions[None, :] - positions[:, None]).abs().float()
        scores = scores + self.rel_pos_scale * torch.cos(rel).unsqueeze(0).unsqueeze(0)

        if mask is not None:
            key_mask = ~mask[:, None, None, :]
            scores = scores.masked_fill(key_mask, -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(batch, events, dim)
        y = self.out(y)
        if mask is not None:
            y = y.masked_fill(~mask.unsqueeze(-1), 0.0)
        return y


class InfoGeoEncoderLayer(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float, info_geo_alpha: float):
        super().__init__()
        self.attn = InfoGeoSelfAttention(model_dim, num_heads, dropout, info_geo_alpha)
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, 4 * model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * model_dim, model_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, token_mu: torch.Tensor, token_logvar: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), token_mu, token_logvar, mask)
        x = x + self.ffn(self.norm2(x))
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x


class InfoGeoTransformer(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, num_layers: int, dropout: float, info_geo_alpha: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [InfoGeoEncoderLayer(model_dim, num_heads, dropout, info_geo_alpha) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, x: torch.Tensor, token_mu: torch.Tensor, token_logvar: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, token_mu, token_logvar, mask)
        return self.norm(x).masked_fill(~mask.unsqueeze(-1), 0.0)
