from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
import pytest

from benchmark import _prepare_config, run_benchmark
from sant.losses import sant_loss
from sant.model import SANTMVP


def _base_cfg(segmentation_mode: str) -> dict:
    return {
        "sample_rate": 8000,
        "model": {
            "n_fft": 128,
            "hop_length": 64,
            "win_length": 128,
            "segment_hidden": 32,
            "target_events_per_second": 30,
            "min_event_frames": 2,
            "latent_dim": 16,
            "model_dim": 32,
            "num_heads": 4,
            "num_layers": 1,
            "dropout": 0.0,
            "info_geo_alpha": 0.05,
            "segmentation_mode": segmentation_mode,
        },
        "loss": {
            "recon_weight": 1.0,
            "stats_nll_weight": 0.1,
            "boundary_entropy_weight": 0.001,
            "boundary_rate_weight": 0.01,
            "duration_weight": 0.001,
        },
    }


@pytest.mark.parametrize("segmentation_mode", ["hard", "soft", "fixed"])
def test_sant_mvp_forward_and_backward(segmentation_mode: str):
    cfg = _base_cfg(segmentation_mode)
    model = SANTMVP(sample_rate=cfg["sample_rate"], **cfg["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    waveform = torch.randn(2, 2048)
    out = model(waveform)
    assert out["features"].shape == out["recon_features"].shape
    assert out["event_mu"].ndim == 3
    assert out["event_mask"].shape[:2] == out["event_mu"].shape[:2]
    if segmentation_mode == "soft":
        assert out["assignment"] is not None
        assignment = out["assignment"]
        assert torch.isfinite(assignment).all()
        assert assignment.shape[0] == waveform.shape[0]
        assert assignment.ndim == 3
        assert assignment.shape[-1] == out["features"].shape[1]
        assert torch.allclose(assignment.sum(dim=1), torch.ones_like(assignment.sum(dim=1)), atol=1e-4)
        assert (assignment.sum(dim=-1) > 0).all()
    elif segmentation_mode == "fixed":
        assert out["assignment"] is not None
        assignment = out["assignment"]
        assert torch.isfinite(assignment).all()
        assert assignment.ndim == 3
        assert torch.allclose(assignment.sum(dim=1), torch.ones_like(assignment.sum(dim=1)), atol=1e-4)
    else:
        assert out["assignment"] is None
    loss, metrics = sant_loss(out, cfg)
    optimizer.zero_grad(set_to_none=True)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grad


def test_soft_assignment_is_differentiable_wrt_boundary_logits():
    cfg = _base_cfg("soft")
    model = SANTMVP(sample_rate=cfg["sample_rate"], **cfg["model"])
    waveform = torch.randn(2, 2048)
    out = model(waveform)
    loss, _ = sant_loss(out, cfg)
    loss.backward()
    segmenter_has_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.segmenter.parameters()
    )
    assert segmenter_has_grad


def test_benchmark_single_step_cpu_hard_and_soft():
    base = {
        "seed": 7,
        "device": "cpu",
        "num_threads": 1,
        "sample_rate": 8000,
        "seconds": 0.25,
        "batch_size": 1,
        "learning_rate": 5e-4,
        "model": _base_cfg("hard")["model"],
        "loss": _base_cfg("hard")["loss"],
    }
    for mode in ["hard", "soft", "fixed"]:
        cfg = _prepare_config(base, mode=mode, batch_size=1, seconds=0.25, target_events_per_second=20.0)
        result = run_benchmark(
            cfg=cfg,
            config_path="configs/sant_mvp.yaml",
            steps=1,
            warmup=0,
            amp="none",
            tf32=False,
            train=True,
            input_source="synthetic",
        )
        assert result["resolved"]["segmentation_mode"] == mode
        assert result["resolved"]["input_source"] == "synthetic"
        assert result["timing"]["step_total_ms"]["mean_ms"] > 0
        assert result["timing"]["gpu_step_ms"]["mean_ms"] > 0
        assert result["timing"]["end_to_end_step_ms"]["mean_ms"] > 0
        assert result["timing"]["data_loading_ms"]["mean_ms"] == 0.0
        assert torch.isfinite(torch.tensor(result["loss"]["mean"]))
        diag = result["segmentation_diagnostics"]
        if mode == "soft":
            assert diag["effective_event_count"] is not None
            assert diag["assignment_entropy_mean"] is not None
            assert diag["monotonic_violation_rate"] is not None
        elif mode == "fixed":
            assert diag["effective_event_count"] is not None
            assert diag["monotonic_violation_rate"] is not None
        else:
            assert diag["effective_event_count"] is None


def test_monotonic_loss_used_in_soft_mode():
    cfg = _base_cfg("soft")
    cfg["loss"]["monotonic_weight"] = 0.05
    model = SANTMVP(sample_rate=cfg["sample_rate"], **cfg["model"])
    waveform = torch.randn(2, 2048)
    out = model(waveform)
    loss, metrics = sant_loss(out, cfg)
    assert "monotonic" in metrics
    assert torch.isfinite(loss)
    loss.backward()


def test_audio_folder_resample_and_length(tmp_path: Path):
    from sant.data import AudioFolderDataset

    root = tmp_path / "rec"
    root.mkdir(parents=True)
    sr_in = 16000
    duration = 2
    t = np.linspace(0.0, duration, sr_in * duration, endpoint=False)
    x = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = (x * 32767.0).clip(-32768, 32767).astype(np.int16)
    wav_path = root / "tone.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr_in)
        wf.writeframes(pcm.tobytes())

    ds = AudioFolderDataset(
        root=root,
        sample_rate=8000,
        seconds=1.0,
        extensions=(".wav",),
        random_crop=False,
        mono=True,
        seed=0,
    )
    assert len(ds) == 1
    w = ds[0]["waveform"]
    assert w.shape == (8000,)
    assert torch.isfinite(w).all()


def _write_tone_wav(path: Path, sr: int, n_samples: int) -> None:
    t = np.linspace(0.0, n_samples / sr, n_samples, endpoint=False)
    x = (0.1 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    pcm = (x * 32767.0).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_benchmark_input_source_dataset(tmp_path: Path):
    root = tmp_path / "wavs"
    root.mkdir()
    sr = 8000
    n = int(0.25 * sr)
    for i in range(4):
        _write_tone_wav(root / f"{i}.wav", sr, n)
    base = {
        "seed": 0,
        "device": "cpu",
        "num_threads": 1,
        "sample_rate": sr,
        "seconds": 0.25,
        "batch_size": 2,
        "num_workers": 0,
        "model": _base_cfg("soft")["model"],
        "loss": _base_cfg("soft")["loss"],
        "data": {
            "kind": "audio_folder",
            "root": str(root),
            "extensions": [".wav"],
            "random_crop": True,
            "mono": True,
        },
    }
    cfg = _prepare_config(base, mode="soft", batch_size=2, seconds=0.25, target_events_per_second=20.0)
    result = run_benchmark(
        cfg=cfg,
        config_path="configs/sant_mvp.yaml",
        steps=2,
        warmup=0,
        amp="none",
        tf32=False,
        train=True,
        input_source="dataset",
    )
    assert result["resolved"]["input_source"] == "dataset"
    assert result["resolved"]["dataset_kind"] == "audio_folder"
    assert result["resolved"]["data_root"] == str(root.resolve())
    assert result["resolved"]["num_audio_files"] == 4
    assert result["timing"]["data_loading_ms"]["mean_ms"] >= 0.0
    assert result["timing"]["end_to_end_step_ms"]["mean_ms"] >= result["timing"]["gpu_step_ms"]["mean_ms"] - 1e-6
