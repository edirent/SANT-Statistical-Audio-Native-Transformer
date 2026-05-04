from __future__ import annotations

import math
import random
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def resample_linear(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """Linear resample without torchaudio (PCM-friendly MVP path)."""
    if orig_sr == target_sr:
        return waveform.float()
    wf = waveform.float().view(1, 1, -1)
    new_len = max(1, int(round(wf.shape[-1] * (float(target_sr) / float(orig_sr)))))
    y = F.interpolate(wf, size=new_len, mode="linear", align_corners=False)
    return y.view(-1)


def read_wav_pcm(path: Path, mono: bool) -> tuple[torch.Tensor, int]:
    """Load float32 [-1, 1] from PCM WAV via stdlib `wave` (no torchaudio)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw == 1:
        x = np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(nframes, nch)
        x = (x - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(nframes, nch) / 32768.0
    elif sw == 4:
        x = (np.frombuffer(raw, dtype=np.int32).astype(np.float64).reshape(nframes, nch) / 2147483648.0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} bytes in {path}")
    if nch > 1:
        if mono:
            x = x.mean(axis=1)
        else:
            x = x[:, 0]
    else:
        x = x.reshape(-1)
    return torch.from_numpy(np.ascontiguousarray(x)), int(sr)


class SyntheticAudioDataset(Dataset):
    """Small synthetic dataset for smoke testing.

    Each item is a mixture of sinusoids plus amplitude envelopes and light noise.
    This is not a benchmark. It only verifies that the model trains end-to-end.
    """

    def __init__(self, num_samples: int = 64, sample_rate: int = 16000, seconds: float = 1.0, seed: int = 7):
        self.num_samples = int(num_samples)
        self.sample_rate = int(sample_rate)
        self.length = int(round(sample_rate * seconds))
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed + int(idx))
        t = torch.linspace(0.0, self.length / self.sample_rate, self.length)
        x = torch.zeros_like(t)
        num_tones = int(torch.randint(1, 5, (1,), generator=g).item())
        for _ in range(num_tones):
            freq = (120.0 + (2400.0 - 120.0) * torch.rand((), generator=g)).item()
            phase = ((2 * math.pi) * torch.rand((), generator=g)).item()
            amp = (0.1 + 0.6 * torch.rand((), generator=g)).item()
            env_freq = (1.0 + 7.0 * torch.rand((), generator=g)).item()
            env = 0.5 + 0.5 * torch.sin(2 * math.pi * env_freq * t + phase)
            x = x + amp * env * torch.sin(2 * math.pi * freq * t + phase)
        x = x + 0.015 * torch.randn(self.length, generator=g)
        x = x / x.abs().max().clamp_min(1.0)
        return {"waveform": x.float()}


class AudioFolderDataset(Dataset):
    """Load WAV files from a directory tree; resample to `sample_rate`, fixed length `seconds`."""

    def __init__(
        self,
        root: str | Path,
        sample_rate: int,
        seconds: float,
        extensions: tuple[str, ...] = (".wav",),
        random_crop: bool = True,
        mono: bool = True,
        seed: int = 7,
    ):
        self.root = Path(root).expanduser().resolve()
        self.sample_rate = int(sample_rate)
        self.target_length = max(1, int(round(self.sample_rate * float(seconds))))
        self.extensions = tuple(e.lower() for e in extensions)
        self.random_crop = bool(random_crop)
        self.mono = bool(mono)
        self.seed = int(seed)
        if not self.mono:
            raise ValueError("AudioFolderDataset requires mono=True for SANT MVP (single-channel waveform).")
        if not self.root.is_dir():
            raise FileNotFoundError(f"Audio root is not a directory: {self.root}")
        self.paths = sorted(
            p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in self.extensions
        )
        if not self.paths:
            raise FileNotFoundError(f"No files matching {self.extensions} under {self.root}")

    def __len__(self) -> int:
        return len(self.paths)

    def _prepare_waveform(self, x: torch.Tensor, orig_sr: int) -> torch.Tensor:
        x = resample_linear(x, orig_sr, self.sample_rate)
        if not self.mono and x.ndim == 1:
            pass
        n = x.numel()
        if n == self.target_length:
            return x.float()
        if n > self.target_length:
            if self.random_crop:
                start = random.randrange(0, n - self.target_length + 1)
            else:
                start = max(0, (n - self.target_length) // 2)
            return x[start : start + self.target_length].float()
        out = x.new_zeros(self.target_length)
        out[:n] = x.float()
        return out

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        path = self.paths[int(idx)]
        x, sr = read_wav_pcm(path, mono=True)
        waveform = self._prepare_waveform(x, sr)
        return {"waveform": waveform}


def build_train_dataset(cfg: dict[str, Any]) -> Dataset:
    data_cfg = cfg.get("data") or {}
    kind = str(data_cfg.get("kind", "synthetic")).lower()
    if kind == "audio_folder":
        return AudioFolderDataset(
            root=data_cfg["root"],
            sample_rate=int(cfg["sample_rate"]),
            seconds=float(cfg["seconds"]),
            extensions=tuple(data_cfg.get("extensions", [".wav"])),
            random_crop=bool(data_cfg.get("random_crop", True)),
            mono=bool(data_cfg.get("mono", True)),
            seed=int(cfg.get("seed", 7)),
        )
    return SyntheticAudioDataset(
        num_samples=int(cfg.get("num_samples", 64)),
        sample_rate=int(cfg.get("sample_rate", 16000)),
        seconds=float(cfg.get("seconds", 1.0)),
        seed=int(cfg.get("seed", 7)),
    )


def load_fixed_benchmark_batch(cfg: dict[str, Any], batch_size: int, device: torch.device) -> torch.Tensor:
    """One fixed real-audio batch for benchmarking when `data.kind` is `audio_folder`; else caller uses noise."""
    data_cfg = cfg.get("data") or {}
    if str(data_cfg.get("kind", "")).lower() != "audio_folder":
        raise ValueError("load_fixed_benchmark_batch requires data.kind == audio_folder")
    ds = build_train_dataset(cfg)
    if len(ds) < batch_size:
        raise ValueError(f"Need at least batch_size={batch_size} audio files, found {len(ds)} under {data_cfg.get('root')}")
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=0,
    )
    batch = next(iter(loader))
    return batch["waveform"].to(device)
