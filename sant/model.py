from __future__ import annotations

import torch
from torch import nn

from .attention import InfoGeoTransformer
from .features import STFTFrontend
from .segmenter import EventSegmenter, make_event_boundaries, make_fixed_uniform_boundaries
from .tokenizer import EventStatsEncoder, SoftEventTokenizer


class EventFrameDecoder(nn.Module):
    """Broadcasts event embeddings back to frame-level statistical features."""

    def __init__(self, model_dim: int, feature_dim: int):
        super().__init__()
        self.to_feature = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, feature_dim),
        )

    def forward(self, event_h: torch.Tensor, boundaries: list[list[int]], frames: int) -> torch.Tensor:
        batch, max_events, _ = event_h.shape
        pred_event_feat = self.to_feature(event_h)
        out = event_h.new_zeros(batch, frames, pred_event_feat.shape[-1])
        for b in range(batch):
            cuts = boundaries[b]
            for e, (start, end) in enumerate(zip(cuts[:-1], cuts[1:])):
                if e >= max_events:
                    break
                start = int(max(0, min(frames - 1, start)))
                end = int(max(start + 1, min(frames, end)))
                out[b, start:end] = pred_event_feat[b, e]
        return out

    def forward_from_segment_ids(self, event_h: torch.Tensor, segment_ids: torch.Tensor) -> torch.Tensor:
        """Vectorized frame reconstruction: segment_ids[t] is event index for frame t (shared across batch)."""
        pred = self.to_feature(event_h)
        batch, num_events, channels = pred.shape
        frames = int(segment_ids.numel())
        sid = segment_ids.long().clamp(0, num_events - 1)
        idx = sid.view(1, frames, 1).expand(batch, frames, channels)
        return torch.gather(pred, dim=1, index=idx)


class SoftEventFrameDecoder(nn.Module):
    """Maps event embeddings to frames with a soft event assignment matrix."""

    def __init__(self, model_dim: int, feature_dim: int):
        super().__init__()
        self.to_feature = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, feature_dim),
        )

    def forward(self, event_h: torch.Tensor, assignment: torch.Tensor) -> torch.Tensor:
        pred_event_feat = self.to_feature(event_h)
        return torch.einsum("bef,bec->bfc", assignment, pred_event_feat)


class SANTMVP(nn.Module):
    """Runnable SANT MVP.

    The model reconstructs STFT-derived frame features, not waveform. This is the
    correct first milestone: prove event measures and statistical attention work
    before spending compute on a neural vocoder or diffusion decoder.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 256,
        hop_length: int = 128,
        win_length: int = 256,
        segment_hidden: int = 96,
        target_events_per_second: float = 40.0,
        min_event_frames: int = 2,
        latent_dim: int = 64,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        info_geo_alpha: float = 0.08,
        segmentation_mode: str = "hard",
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.target_events_per_second = float(target_events_per_second)
        self.min_event_frames = int(min_event_frames)
        self.segmentation_mode = str(segmentation_mode).lower()
        if self.segmentation_mode not in {"hard", "soft", "fixed"}:
            raise ValueError("segmentation_mode must be one of: hard, soft, fixed")
        self.frontend = STFTFrontend(n_fft=n_fft, hop_length=hop_length, win_length=win_length)
        feature_dim = 2 * (n_fft // 2 + 1)
        self.segmenter = EventSegmenter(feature_dim, hidden_dim=segment_hidden)
        self.tokenizer = EventStatsEncoder(feature_dim, latent_dim=latent_dim)
        self.soft_tokenizer = SoftEventTokenizer(feature_dim, latent_dim=latent_dim)
        token_input_dim = 2 * latent_dim + 1
        self.input_proj = nn.Sequential(
            nn.LayerNorm(token_input_dim),
            nn.Linear(token_input_dim, model_dim),
        )
        self.transformer = InfoGeoTransformer(model_dim, num_heads, num_layers, dropout, info_geo_alpha)
        self.stats_head = nn.Linear(model_dim, 2 * self.tokenizer.raw_stats_dim)
        self.decoder = EventFrameDecoder(model_dim, feature_dim)
        self.soft_decoder = SoftEventFrameDecoder(model_dim, feature_dim)

    @property
    def frames_per_second(self) -> float:
        return self.sample_rate / self.hop_length

    def _target_events(self, frames: int) -> int:
        duration_seconds = frames / max(self.frames_per_second, 1e-6)
        max_events = max(1, frames // max(1, self.min_event_frames))
        return max(1, min(max_events, int(round(duration_seconds * self.target_events_per_second))))

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor | list[list[int]]]:
        front = self.frontend(waveform)
        feat = front["feat"]
        batch, frames, _ = feat.shape

        boundary_logits = self.segmenter(feat)
        boundaries: list[list[int]] = []
        assignment: torch.Tensor | None = None
        if self.segmentation_mode == "hard":
            boundaries = make_event_boundaries(
                boundary_logits,
                frames_per_second=self.frames_per_second,
                target_events_per_second=self.target_events_per_second,
                min_event_frames=self.min_event_frames,
            )
            tok = self.tokenizer(feat, boundaries)
        elif self.segmentation_mode == "fixed":
            boundaries = make_fixed_uniform_boundaries(
                batch_size=batch,
                frames=frames,
                frames_per_second=self.frames_per_second,
                target_events_per_second=self.target_events_per_second,
                min_event_frames=self.min_event_frames,
            )
            cuts0 = boundaries[0]
            shared = all(tuple(boundaries[b]) == tuple(cuts0) for b in range(batch))
            if shared:
                tok = self.tokenizer.forward_shared_cuts(feat, cuts0)
            else:
                tok = self.tokenizer(feat, boundaries)
            assignment = None
        else:
            target_events = self._target_events(frames)
            tok = self.soft_tokenizer(feat, boundary_logits, target_events=target_events)
            assignment = tok["assignment"]
        event_mask = tok["event_mask"]
        duration_feat = torch.log1p(tok["durations"]).unsqueeze(-1) / 10.0
        token_input = torch.cat([tok["mu"], tok["logvar"], duration_feat], dim=-1)
        h = self.input_proj(token_input)
        h = h.masked_fill(~event_mask.unsqueeze(-1), 0.0)
        h = self.transformer(h, tok["mu"], tok["logvar"], event_mask)

        pred_stats_params = self.stats_head(h)
        pred_stats_mu, pred_stats_logvar = pred_stats_params.chunk(2, dim=-1)
        pred_stats_logvar = pred_stats_logvar.clamp(min=-6.0, max=4.0)
        if self.segmentation_mode == "fixed":
            cuts0 = boundaries[0]
            starts = torch.tensor(cuts0[:-1], device=feat.device, dtype=torch.long)
            ends = torch.tensor(cuts0[1:], device=feat.device, dtype=torch.long)
            lengths = ends - starts
            segment_ids = torch.repeat_interleave(torch.arange(lengths.numel(), device=feat.device), lengths)
            recon_feat = self.decoder.forward_from_segment_ids(h, segment_ids)
        elif self.segmentation_mode == "hard":
            recon_feat = self.decoder(h, boundaries, frames=frames)
        else:
            assert assignment is not None
            recon_feat = self.soft_decoder(h, assignment)

        return {
            "features": feat,
            "recon_features": recon_feat,
            "boundary_logits": boundary_logits,
            "boundaries": boundaries,
            "assignment": assignment,
            "event_mu": tok["mu"],
            "event_logvar": tok["logvar"],
            "event_mask": event_mask,
            "durations": tok["durations"],
            "raw_stats": tok["raw_stats"],
            "pred_stats_mu": pred_stats_mu,
            "pred_stats_logvar": pred_stats_logvar,
        }
