from __future__ import annotations

import torch
from torch import nn


class STFTFrontend(nn.Module):
    """Complex STFT front-end for audio-native statistics.

    Input:
        waveform: Float tensor [batch, time]
    Output dict:
        complex: complex tensor [batch, freq, frames]
        logmag: float tensor [batch, frames, freq]
        phase_delta: float tensor [batch, frames, freq]
        feat: float tensor [batch, frames, 2 * freq]
    """

    def __init__(self, n_fft: int = 256, hop_length: int = 128, win_length: int | None = None):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length or n_fft)
        window = torch.hann_window(self.win_length)
        self.register_buffer("window", window, persistent=False)

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        if waveform.ndim != 2:
            raise ValueError(f"waveform must have shape [batch, time], got {tuple(waveform.shape)}")

        x = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(device=waveform.device, dtype=waveform.dtype),
            center=True,
            return_complex=True,
        )
        mag = x.abs().clamp_min(1e-7)
        logmag = torch.log(mag).transpose(1, 2).contiguous()

        phase = torch.angle(x).transpose(1, 2).contiguous()
        phase_delta = torch.zeros_like(phase)
        phase_delta[:, 1:] = torch.atan2(
            torch.sin(phase[:, 1:] - phase[:, :-1]),
            torch.cos(phase[:, 1:] - phase[:, :-1]),
        )

        feat = torch.cat([logmag, phase_delta], dim=-1)
        feat = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
        return {"complex": x, "logmag": logmag, "phase_delta": phase_delta, "feat": feat}
