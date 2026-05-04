from __future__ import annotations

import torch
from torch import nn


class EventStatsEncoder(nn.Module):
    """Converts variable-length event spans into distributional tokens.

    Each event's raw statistics are [mean(feat), log(var(feat)), normalized_duration].
    A learned projection produces diagonal Gaussian token parameters.
    """

    def __init__(self, feature_dim: int, latent_dim: int):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.latent_dim = int(latent_dim)
        self.raw_stats_dim = 2 * self.feature_dim + 1
        self.proj = nn.Sequential(
            nn.LayerNorm(self.raw_stats_dim),
            nn.Linear(self.raw_stats_dim, max(128, latent_dim * 2)),
            nn.GELU(),
            nn.Linear(max(128, latent_dim * 2), 2 * latent_dim),
        )

    def forward(self, feat: torch.Tensor, boundaries: list[list[int]]) -> dict[str, torch.Tensor]:
        if feat.ndim != 3:
            raise ValueError(f"feat must have shape [batch, frames, channels], got {tuple(feat.shape)}")
        batch, frames, channels = feat.shape
        if len(boundaries) != batch:
            raise ValueError("boundaries must have one list per batch item")

        max_events = max(len(b) - 1 for b in boundaries)
        raw_stats = feat.new_zeros(batch, max_events, self.raw_stats_dim)
        event_mask = torch.zeros(batch, max_events, dtype=torch.bool, device=feat.device)
        durations = feat.new_zeros(batch, max_events)

        for b in range(batch):
            cuts = boundaries[b]
            for e, (start, end) in enumerate(zip(cuts[:-1], cuts[1:])):
                start = int(max(0, min(frames - 1, start)))
                end = int(max(start + 1, min(frames, end)))
                segment = feat[b, start:end]
                mean = segment.mean(dim=0)
                var = segment.var(dim=0, unbiased=False).clamp_min(1e-5)
                dur = torch.tensor([(end - start) / max(frames, 1)], dtype=feat.dtype, device=feat.device)
                raw_stats[b, e] = torch.cat([mean, torch.log(var), dur], dim=0)
                event_mask[b, e] = True
                durations[b, e] = end - start

        params = self.proj(raw_stats)
        mu, logvar = params.chunk(2, dim=-1)
        logvar = logvar.clamp(min=-6.0, max=4.0)
        mu = mu.masked_fill(~event_mask.unsqueeze(-1), 0.0)
        logvar = logvar.masked_fill(~event_mask.unsqueeze(-1), 0.0)
        raw_stats = raw_stats.masked_fill(~event_mask.unsqueeze(-1), 0.0)
        return {
            "mu": mu,
            "logvar": logvar,
            "raw_stats": raw_stats,
            "event_mask": event_mask,
            "durations": durations,
            "boundaries": boundaries,
        }

    def forward_shared_cuts(self, feat: torch.Tensor, cuts: list[int]) -> dict[str, torch.Tensor]:
        """Same as forward when every batch item uses the same boundary list (vectorized over batch)."""
        if feat.ndim != 3:
            raise ValueError(f"feat must have shape [batch, frames, channels], got {tuple(feat.shape)}")
        batch, frames, channels = feat.shape
        device, dtype = feat.device, feat.dtype
        starts = torch.tensor(cuts[:-1], device=device, dtype=torch.long)
        ends = torch.tensor(cuts[1:], device=device, dtype=torch.long)
        e_count = int(starts.numel())
        means: list[torch.Tensor] = []
        variances: list[torch.Tensor] = []
        durs: list[torch.Tensor] = []
        durations = feat.new_zeros(batch, e_count)
        for e in range(e_count):
            s = int(max(0, min(frames, starts[e].item())))
            en = int(max(s, min(frames, ends[e].item())))
            if en <= s:
                en = min(s + 1, frames)
            seg = feat[:, s:en, :]
            means.append(seg.mean(dim=1))
            variances.append(seg.var(dim=1, unbiased=False).clamp_min(1e-5))
            le = max(1, en - s)
            durs.append(torch.full((batch, 1, 1), le / max(frames, 1), device=device, dtype=dtype))
            durations[:, e] = float(le)
        mean_st = torch.stack(means, dim=1)
        var_st = torch.stack(variances, dim=1)
        dur_st = torch.cat(durs, dim=1)
        raw_stats = torch.cat([mean_st, torch.log(var_st), dur_st], dim=-1)
        event_mask = torch.ones(batch, e_count, dtype=torch.bool, device=device)
        params = self.proj(raw_stats)
        mu, logvar = params.chunk(2, dim=-1)
        logvar = logvar.clamp(min=-6.0, max=4.0)
        boundaries = [list(cuts) for _ in range(batch)]
        return {
            "mu": mu,
            "logvar": logvar,
            "raw_stats": raw_stats,
            "event_mask": event_mask,
            "durations": durations,
            "boundaries": boundaries,
        }


class SoftEventTokenizer(nn.Module):
    """Differentiable event tokenizer from frame-wise boundary logits."""

    def __init__(self, feature_dim: int, latent_dim: int, temperature: float = 0.35):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.latent_dim = int(latent_dim)
        self.temperature = float(temperature)
        self.raw_stats_dim = 2 * self.feature_dim + 1
        self.proj = nn.Sequential(
            nn.LayerNorm(self.raw_stats_dim),
            nn.Linear(self.raw_stats_dim, max(128, latent_dim * 2)),
            nn.GELU(),
            nn.Linear(max(128, latent_dim * 2), 2 * latent_dim),
        )

    def _soft_assignment(self, boundary_logits: torch.Tensor, target_events: int) -> torch.Tensor:
        # Build a monotonic soft event-time coordinate from boundary probabilities.
        probs = torch.sigmoid(boundary_logits)
        pos = torch.cumsum(probs, dim=-1)
        pos = pos - pos[:, :1]
        denom = pos[:, -1:].clamp_min(1e-6)
        scaled_pos = pos * (float(target_events - 1) / denom)

        centers = torch.linspace(
            0.0,
            float(target_events - 1),
            target_events,
            device=boundary_logits.device,
            dtype=boundary_logits.dtype,
        )[None, :, None]
        distance_sq = (scaled_pos[:, None, :] - centers).pow(2)
        return torch.softmax(-distance_sq / max(self.temperature, 1e-6), dim=1)

    def forward(self, feat: torch.Tensor, boundary_logits: torch.Tensor, target_events: int) -> dict[str, torch.Tensor]:
        if feat.ndim != 3:
            raise ValueError(f"feat must have shape [batch, frames, channels], got {tuple(feat.shape)}")
        if boundary_logits.ndim != 2:
            raise ValueError(f"boundary_logits must have shape [batch, frames], got {tuple(boundary_logits.shape)}")
        if feat.shape[:2] != boundary_logits.shape:
            raise ValueError("feat and boundary_logits must agree on batch and frame dimensions")
        if target_events < 1:
            raise ValueError("target_events must be >= 1")

        batch, frames, _ = feat.shape
        assignment = self._soft_assignment(boundary_logits, target_events=target_events)
        weights = assignment.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        mean = assignment @ feat / weights
        centered = feat[:, None, :, :] - mean[:, :, None, :]
        var = (assignment[:, :, :, None] * centered.pow(2)).sum(dim=2) / weights
        var = var.clamp_min(1e-5)
        durations = assignment.sum(dim=-1)
        dur = (durations / max(frames, 1)).unsqueeze(-1)
        raw_stats = torch.cat([mean, torch.log(var), dur], dim=-1)

        params = self.proj(raw_stats)
        mu, logvar = params.chunk(2, dim=-1)
        logvar = logvar.clamp(min=-6.0, max=4.0)
        event_mask = torch.ones(batch, target_events, dtype=torch.bool, device=feat.device)
        return {
            "mu": mu,
            "logvar": logvar,
            "raw_stats": raw_stats,
            "event_mask": event_mask,
            "durations": durations,
            "assignment": assignment,
        }
