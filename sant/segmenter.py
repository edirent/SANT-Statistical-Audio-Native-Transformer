from __future__ import annotations

import math

import torch
from torch import nn


class EventSegmenter(nn.Module):
    """Scores frame-level event boundaries.

    Boundary extraction below is intentionally greedy and non-differentiable.
    This keeps the MVP simple while preserving the event-token interface.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim != 3:
            raise ValueError(f"feat must have shape [batch, frames, channels], got {tuple(feat.shape)}")
        return self.net(feat).squeeze(-1)


def _greedy_boundaries_for_one(
    scores: torch.Tensor,
    target_events: int,
    min_event_frames: int,
) -> list[int]:
    """Return sorted boundary frame indices including 0 and L.

    Scores shape: [frames]. Candidate boundaries are 1..L-1.
    """
    frames = int(scores.numel())
    if frames <= 2:
        return [0, frames]

    target_events = max(1, min(int(target_events), max(1, frames // max(1, min_event_frames))))
    num_internal = max(0, target_events - 1)
    if num_internal == 0:
        return [0, frames]

    candidates = torch.argsort(scores[1:-1], descending=True) + 1
    chosen: list[int] = []
    for idx in candidates.tolist():
        if all(abs(idx - j) >= min_event_frames for j in chosen) and idx >= min_event_frames and frames - idx >= min_event_frames:
            chosen.append(int(idx))
            if len(chosen) >= num_internal:
                break

    # Fallback to approximately uniform cuts when greedy scoring cannot satisfy min-gap.
    if len(chosen) < num_internal:
        stride = frames / target_events
        for k in range(1, target_events):
            idx = int(round(k * stride))
            idx = max(min_event_frames, min(frames - min_event_frames, idx))
            if all(abs(idx - j) >= min_event_frames for j in chosen):
                chosen.append(idx)
            if len(chosen) >= num_internal:
                break

    return [0] + sorted(set(chosen)) + [frames]


@torch.no_grad()
def make_event_boundaries(
    boundary_logits: torch.Tensor,
    frames_per_second: float,
    target_events_per_second: float,
    min_event_frames: int,
) -> list[list[int]]:
    """Convert boundary logits into a batch of event boundary lists."""
    if boundary_logits.ndim != 2:
        raise ValueError("boundary_logits must have shape [batch, frames]")
    batch, frames = boundary_logits.shape
    duration_seconds = frames / max(frames_per_second, 1e-6)
    target_events = max(1, int(round(duration_seconds * target_events_per_second)))
    probs = torch.sigmoid(boundary_logits)
    return [
        _greedy_boundaries_for_one(probs[b], target_events=target_events, min_event_frames=min_event_frames)
        for b in range(batch)
    ]


def _uniform_boundaries_one(frames: int, target_events: int, min_event_frames: int) -> list[int]:
    """Approximately equal-length segments; ignores learned logits (fixed segmentation baseline)."""
    target_events = max(1, min(int(target_events), max(1, frames // max(1, min_event_frames))))
    if frames <= 2 or target_events <= 1:
        return [0, frames]
    chosen: list[int] = []
    stride = frames / target_events
    for k in range(1, target_events):
        idx = int(round(k * stride))
        idx = max(min_event_frames, min(frames - min_event_frames, idx))
        if chosen:
            idx = max(idx, chosen[-1] + min_event_frames)
        idx = min(idx, frames - min_event_frames * (target_events - len(chosen) - 1))
        chosen.append(int(idx))
    return [0] + sorted(set(chosen)) + [frames]


@torch.no_grad()
def make_fixed_uniform_boundaries(
    batch_size: int,
    frames: int,
    frames_per_second: float,
    target_events_per_second: float,
    min_event_frames: int,
) -> list[list[int]]:
    """Match soft tokenizer event count, but use uniform time cuts (fixed segmentation baseline)."""
    duration_seconds = frames / max(frames_per_second, 1e-6)
    max_events = max(1, frames // max(1, min_event_frames))
    target_events = max(1, min(max_events, int(round(duration_seconds * target_events_per_second))))
    cuts = _uniform_boundaries_one(frames, target_events, min_event_frames)
    return [list(cuts) for _ in range(batch_size)]


def boundary_regularization(
    boundary_logits: torch.Tensor,
    target_boundary_rate: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Entropy and rate losses for direct segmenter supervision.

    target_boundary_rate is expected internal-boundary probability per frame.
    """
    probs = torch.sigmoid(boundary_logits)
    entropy = -(probs * (probs + 1e-8).log() + (1 - probs) * (1 - probs + 1e-8).log()).mean()
    rate_loss = (probs.mean() - float(target_boundary_rate)).pow(2)
    return entropy, rate_loss
