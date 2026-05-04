from __future__ import annotations

import torch
import torch.nn.functional as F

from .segmenter import boundary_regularization


def masked_gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-logvar)
    nll = 0.5 * ((target - mu).pow(2) * inv_var + logvar)
    nll = nll.mean(dim=-1)
    denom = mask.float().sum().clamp_min(1.0)
    return (nll * mask.float()).sum() / denom


def monotonic_expected_time_loss(assignment: torch.Tensor) -> torch.Tensor:
    """Penalize soft event centers that are not strictly increasing along event index."""
    eps = 1e-6
    bsz, events, frames = assignment.shape
    if events <= 1:
        return assignment.sum() * 0.0
    t = torch.arange(frames, device=assignment.device, dtype=assignment.dtype)
    m = (assignment * t).sum(dim=-1)
    return F.relu(m[:, :-1] - m[:, 1:] + eps).mean()


def duration_smoothness_loss(durations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = durations.masked_fill(~mask, 0.0)
    if valid.shape[1] <= 1:
        return valid.sum() * 0.0
    diff = (valid[:, 1:] - valid[:, :-1]).abs()
    pair_mask = mask[:, 1:] & mask[:, :-1]
    return (diff * pair_mask.float()).sum() / pair_mask.float().sum().clamp_min(1.0)


def sant_loss(outputs: dict, cfg: dict) -> tuple[torch.Tensor, dict[str, float]]:
    weights = cfg.get("loss", {})
    recon = F.mse_loss(outputs["recon_features"], outputs["features"])
    stats_nll = masked_gaussian_nll(
        outputs["pred_stats_mu"],
        outputs["pred_stats_logvar"],
        outputs["raw_stats"],
        outputs["event_mask"],
    )

    target_events_per_second = float(cfg["model"].get("target_events_per_second", 40.0))
    hop_length = float(cfg["model"].get("hop_length", 128))
    sample_rate = float(cfg.get("sample_rate", 16000))
    target_boundary_rate = min(0.5, target_events_per_second / max(sample_rate / hop_length, 1.0))
    entropy, rate = boundary_regularization(outputs["boundary_logits"], target_boundary_rate=target_boundary_rate)
    duration = duration_smoothness_loss(outputs["durations"], outputs["event_mask"])

    mono_w = float(weights.get("monotonic_weight", 0.0))
    assignment = outputs.get("assignment")
    if mono_w > 0.0 and assignment is not None:
        mono = monotonic_expected_time_loss(assignment)
    else:
        mono = recon * 0.0

    total = (
        float(weights.get("recon_weight", 1.0)) * recon
        + float(weights.get("stats_nll_weight", 0.15)) * stats_nll
        + float(weights.get("boundary_entropy_weight", 0.002)) * entropy
        + float(weights.get("boundary_rate_weight", 0.01)) * rate
        + float(weights.get("duration_weight", 0.001)) * duration
        + mono_w * mono
    )
    metrics = {
        "loss": float(total.detach().cpu()),
        "recon": float(recon.detach().cpu()),
        "stats_nll": float(stats_nll.detach().cpu()),
        "boundary_entropy": float(entropy.detach().cpu()),
        "boundary_rate": float(rate.detach().cpu()),
        "duration": float(duration.detach().cpu()),
        "monotonic": float(mono.detach().cpu()),
    }
    return total, metrics
