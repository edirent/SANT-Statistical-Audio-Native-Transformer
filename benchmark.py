from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from sant.data import build_train_dataset
from sant.losses import sant_loss
from sant.model import SANTMVP

EPS = 1e-8

DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "assignment_entropy_mean",
    "assignment_entropy_std",
    "assignment_overlap_mean",
    "effective_event_count",
    "monotonic_violation_rate",
    "frame_coverage_mean",
    "frame_coverage_std",
    "frame_coverage_min",
    "frame_coverage_max",
    "assignment_peak_mean",
    "assignment_peak_std",
    "assignment_mass_mean",
    "assignment_mass_std",
)


def _empty_diagnostics() -> dict[str, float | None]:
    return {k: None for k in DIAGNOSTIC_KEYS}


def _fixed_shared_cut_diagnostics_analytic(cuts: list[int], frames: int) -> dict[str, float | None]:
    """Disjoint uniform segments: no dense assignment tensor; exact monotonicity and coverage."""
    if len(cuts) < 2:
        return _empty_diagnostics()
    lengths = [max(0, cuts[i + 1] - cuts[i]) for i in range(len(cuts) - 1)]
    lengths = [max(1, L) for L in lengths]
    entropies = [math.log(float(L)) for L in lengths]
    peaks = [1.0 / float(L) for L in lengths]
    centers = [(cuts[i] + cuts[i + 1] - 1) * 0.5 for i in range(len(cuts) - 1)]
    mono_ok = all(centers[i] < centers[i + 1] for i in range(len(centers) - 1)) if len(centers) > 1 else True
    cov = 1.0
    mass_mean = float(statistics.fmean(lengths)) if lengths else 0.0
    out: dict[str, float | None] = {
        "assignment_entropy_mean": float(statistics.fmean(entropies)) if entropies else None,
        "assignment_entropy_std": float(statistics.pstdev(entropies)) if len(entropies) > 1 else 0.0,
        "assignment_overlap_mean": 0.0,
        "effective_event_count": float(len(lengths)),
        "monotonic_violation_rate": 0.0 if mono_ok else 1.0,
        "frame_coverage_mean": cov,
        "frame_coverage_std": 0.0,
        "frame_coverage_min": cov,
        "frame_coverage_max": cov,
        "assignment_peak_mean": float(statistics.fmean(peaks)) if peaks else None,
        "assignment_peak_std": float(statistics.pstdev(peaks)) if len(peaks) > 1 else 0.0,
        "assignment_mass_mean": mass_mean,
        "assignment_mass_std": float(statistics.pstdev([float(x) for x in lengths])) if len(lengths) > 1 else 0.0,
    }
    return out


def segmentation_assignment_diagnostics(outputs: dict[str, Any], cfg: dict[str, Any]) -> dict[str, float | None]:
    """Normalized-row diagnostics for soft; raw-row coverage/peak/mass; analytic path for fixed without dense A."""
    mode = str(cfg.get("model", {}).get("segmentation_mode", "hard")).lower()
    assignment = outputs.get("assignment")
    boundaries = outputs.get("boundaries")

    if assignment is not None:
        a = assignment.detach().float()
        mass_row = a.sum(dim=-1, keepdim=True).clamp_min(EPS)
        p = a / mass_row
        entropy = -(p * (p + EPS).log()).sum(dim=-1)
        entropy_mean = float(entropy.mean().cpu())
        entropy_std = float(entropy.std(unbiased=False).cpu())

        bsz, events, frames = p.shape
        if events > 1:
            norm = torch.linalg.norm(p, dim=-1, keepdim=True).clamp_min(EPS)
            normalized = p / norm
            cosine = torch.matmul(normalized, normalized.transpose(1, 2))
            off_diag = ~torch.eye(events, device=p.device, dtype=torch.bool).unsqueeze(0)
            overlap_mean = float(cosine.masked_select(off_diag).mean().cpu())
        else:
            overlap_mean = 0.0

        raw_mass = a.sum(dim=-1)
        mass_threshold = max(1e-4, 1e-3 * frames)
        effective_event_count = float((raw_mass > mass_threshold).float().sum(dim=-1).mean().cpu())

        t = torch.arange(frames, device=p.device, dtype=p.dtype)[None, None, :]
        expected_time = (p * t).sum(dim=-1)
        if events > 1:
            violations = (expected_time[:, :-1] >= expected_time[:, 1:]).float()
            monotonic_violation_rate = float(violations.mean().cpu())
        else:
            monotonic_violation_rate = 0.0

        frame_cov = a.sum(dim=1).flatten()
        fc_mean = float(frame_cov.mean().cpu())
        fc_std = float(frame_cov.std(unbiased=False).cpu()) if frame_cov.numel() > 1 else 0.0
        fc_min = float(frame_cov.min().cpu())
        fc_max = float(frame_cov.max().cpu())

        peak = a.max(dim=-1).values
        pk_mean = float(peak.mean().cpu())
        pk_std = float(peak.std(unbiased=False).cpu()) if peak.numel() > 1 else 0.0

        mass = raw_mass
        ms_mean = float(mass.mean().cpu())
        ms_std = float(mass.std(unbiased=False).cpu()) if mass.numel() > 1 else 0.0

        return {
            "assignment_entropy_mean": entropy_mean,
            "assignment_entropy_std": entropy_std,
            "assignment_overlap_mean": overlap_mean,
            "effective_event_count": effective_event_count,
            "monotonic_violation_rate": monotonic_violation_rate,
            "frame_coverage_mean": fc_mean,
            "frame_coverage_std": fc_std,
            "frame_coverage_min": fc_min,
            "frame_coverage_max": fc_max,
            "assignment_peak_mean": pk_mean,
            "assignment_peak_std": pk_std,
            "assignment_mass_mean": ms_mean,
            "assignment_mass_std": ms_std,
        }

    if mode == "fixed" and boundaries and len(boundaries) > 0:
        cuts0 = boundaries[0]
        if all(tuple(boundaries[b]) == tuple(cuts0) for b in range(len(boundaries))):
            return _fixed_shared_cut_diagnostics_analytic(cuts0, int(outputs["features"].shape[1]))

    return _empty_diagnostics()


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(cfg: dict[str, Any]) -> torch.device:
    device_str = str(cfg.get("device", "cpu"))
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("warning: CUDA requested in config but unavailable; falling back to CPU")
        return torch.device("cpu")
    return torch.device(device_str)


def _summarize_ms(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"mean_ms": 0.0, "std_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0, "p95_ms": 0.0}
    xs = sorted(values_ms)
    return {
        "mean_ms": float(statistics.fmean(xs)),
        "std_ms": float(statistics.pstdev(xs) if len(xs) > 1 else 0.0),
        "p50_ms": float(xs[int(0.50 * (len(xs) - 1))]),
        "p90_ms": float(xs[int(0.90 * (len(xs) - 1))]),
        "p95_ms": float(xs[int(0.95 * (len(xs) - 1))]),
    }


def _gpu_only_step_cuda(
    model: SANTMVP,
    optimizer: torch.optim.Optimizer,
    waveform: torch.Tensor,
    cfg: dict[str, Any],
    train: bool,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
) -> tuple[dict[str, float], float, dict[str, float | None]]:
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    marks[0].record()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
        outputs = model(waveform)
        loss, metrics = sant_loss(outputs, cfg)
    marks[1].record()
    if train:
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
    marks[2].record()
    if train:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
    marks[3].record()
    torch.cuda.synchronize(device=waveform.device)
    marks[4].record()
    torch.cuda.synchronize(device=waveform.device)

    phases = {
        "forward_loss_ms": float(marks[0].elapsed_time(marks[1])),
        "backward_ms": float(marks[1].elapsed_time(marks[2])),
        "optimizer_ms": float(marks[2].elapsed_time(marks[3])),
        "sync_ms": float(marks[3].elapsed_time(marks[4])),
    }
    return (
        phases,
        float(metrics["loss"]) if isinstance(metrics, dict) and "loss" in metrics else float(loss.detach().cpu()),
        segmentation_assignment_diagnostics(outputs, cfg),
    )


def _gpu_only_step_cpu(
    model: SANTMVP,
    optimizer: torch.optim.Optimizer,
    waveform: torch.Tensor,
    cfg: dict[str, Any],
    train: bool,
) -> tuple[dict[str, float], float, dict[str, float | None]]:
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(waveform)
    loss, metrics = sant_loss(outputs, cfg)
    t1 = time.perf_counter()
    if train:
        loss.backward()
    t2 = time.perf_counter()
    if train:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    t3 = time.perf_counter()
    phases = {
        "forward_loss_ms": 1000.0 * (t1 - t0),
        "backward_ms": 1000.0 * (t2 - t1),
        "optimizer_ms": 1000.0 * (t3 - t2),
        "sync_ms": 0.0,
    }
    return (
        phases,
        float(metrics["loss"]) if isinstance(metrics, dict) and "loss" in metrics else float(loss.detach().cpu()),
        segmentation_assignment_diagnostics(outputs, cfg),
    )


def load_waveform_for_profile(cfg: dict[str, Any], device: torch.device, input_source: str) -> torch.Tensor:
    sample_rate = int(cfg.get("sample_rate", 16000))
    seconds = float(cfg.get("seconds", 1.0))
    batch_size = int(cfg.get("batch_size", 4))
    n_samples = max(1, int(round(sample_rate * seconds)))
    if str(input_source).lower() == "dataset":
        data_cfg = cfg.get("data") or {}
        if str(data_cfg.get("kind", "")).lower() != "audio_folder":
            raise ValueError("profile input-source dataset requires data.kind == audio_folder")
        ds = build_train_dataset(cfg)
        if len(ds) < batch_size:
            raise ValueError(f"Need at least batch_size={batch_size} audio files, found {len(ds)}")
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=0)
        batch = next(iter(loader))
        return batch["waveform"].to(device)
    return torch.randn(batch_size, n_samples, device=device)


def _merge_io_and_gpu_phases(gpu_phases: dict[str, float], data_loading_ms: float) -> dict[str, float]:
    gpu_step_ms = float(sum(gpu_phases.values()))
    end_to_end = float(data_loading_ms) + gpu_step_ms
    out = dict(gpu_phases)
    out["data_loading_ms"] = float(data_loading_ms)
    out["gpu_step_ms"] = gpu_step_ms
    out["end_to_end_step_ms"] = end_to_end
    out["step_total_ms"] = end_to_end
    return out


def _forever_batches(loader: DataLoader) -> Any:
    while True:
        for batch in loader:
            yield batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SANT single-step benchmark (forward/loss/backward/optimizer).")
    parser.add_argument("--config", type=str, default="configs/sant_mvp.yaml")
    parser.add_argument("--mode", type=str, choices=["hard", "soft", "fixed"], default=None)
    parser.add_argument(
        "--input-source",
        type=str,
        choices=["synthetic", "dataset"],
        default="synthetic",
        help="synthetic: random waveform; dataset: real files from config data (audio_folder).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--target-events-per-second", type=float, default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--amp", type=str, choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def _prepare_config(
    cfg: dict[str, Any],
    mode: str | None = None,
    batch_size: int | None = None,
    seconds: float | None = None,
    target_events_per_second: float | None = None,
) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    if batch_size is not None:
        out["batch_size"] = int(batch_size)
    if seconds is not None:
        out["seconds"] = float(seconds)
    if target_events_per_second is not None:
        out["model"]["target_events_per_second"] = float(target_events_per_second)
    if mode is not None:
        out["model"]["segmentation_mode"] = str(mode)
    return out


def run_benchmark(
    cfg: dict[str, Any],
    config_path: str,
    steps: int,
    warmup: int,
    amp: str,
    tf32: bool,
    train: bool,
    input_source: str = "synthetic",
) -> dict[str, Any]:
    set_seed(int(cfg.get("seed", 7)))
    torch.set_num_threads(int(cfg.get("num_threads", 1)))

    device = _resolve_device(cfg)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)
        if tf32:
            torch.set_float32_matmul_precision("high")
    else:
        if amp != "none":
            print("warning: AMP requested but CUDA unavailable; running without AMP")

    sample_rate = int(cfg.get("sample_rate", 16000))
    seconds = float(cfg.get("seconds", 1.0))
    batch_size = int(cfg.get("batch_size", 4))
    n_samples = max(1, int(round(sample_rate * seconds)))

    model = SANTMVP(sample_rate=sample_rate, **cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 5e-4)), weight_decay=1e-4)
    model.train(mode=bool(train))

    input_source = str(input_source).lower()
    input_meta: dict[str, Any] = {
        "input_source": input_source,
        "dataset_kind": None,
        "data_root": None,
        "num_audio_files": None,
    }
    loader_iter: Any | None = None
    synthetic_waveform: torch.Tensor | None = None
    if input_source == "dataset":
        data_cfg = cfg.get("data") or {}
        if str(data_cfg.get("kind", "")).lower() != "audio_folder":
            raise ValueError("--input-source dataset requires data.kind == audio_folder in the config")
        ds = build_train_dataset(cfg)
        if len(ds) < batch_size:
            raise ValueError(
                f"--input-source dataset needs at least batch_size={batch_size} files, found {len(ds)} under {data_cfg.get('root')}"
            )
        num_workers = int(cfg.get("num_workers", 0))
        pin_memory = bool(use_cuda)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
        loader_iter = _forever_batches(loader)
        input_meta["dataset_kind"] = "audio_folder"
        input_meta["data_root"] = str(Path(data_cfg["root"]).expanduser().resolve())
        input_meta["num_audio_files"] = int(len(ds))
    elif input_source == "synthetic":
        synthetic_waveform = torch.randn(batch_size, n_samples, device=device)
    else:
        raise ValueError("input_source must be synthetic or dataset")

    use_amp = use_cuda and amp in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp == "fp16")

    total_steps = int(warmup) + int(steps)
    timed_phase_history: dict[str, list[float]] = {
        "forward_loss_ms": [],
        "backward_ms": [],
        "optimizer_ms": [],
        "sync_ms": [],
        "data_loading_ms": [],
        "gpu_step_ms": [],
        "end_to_end_step_ms": [],
        "step_total_ms": [],
    }
    timed_losses: list[float] = []
    diag_history: dict[str, list[float]] = {k: [] for k in DIAGNOSTIC_KEYS}

    for step in range(total_steps):
        data_loading_ms = 0.0
        if input_source == "dataset":
            assert loader_iter is not None
            if use_cuda:
                torch.cuda.synchronize(device=device)
                t_load0 = time.perf_counter()
                batch = next(loader_iter)
                waveform = batch["waveform"].to(device, non_blocking=True)
                torch.cuda.synchronize(device=device)
                data_loading_ms = (time.perf_counter() - t_load0) * 1000.0
            else:
                t_load0 = time.perf_counter()
                batch = next(loader_iter)
                waveform = batch["waveform"].to(device)
                data_loading_ms = (time.perf_counter() - t_load0) * 1000.0
        else:
            assert synthetic_waveform is not None
            waveform = synthetic_waveform

        if use_cuda:
            gpu_phases, loss_value, diagnostics = _gpu_only_step_cuda(
                model=model,
                optimizer=optimizer,
                waveform=waveform,
                cfg=cfg,
                train=bool(train),
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                scaler=scaler if scaler.is_enabled() else None,
            )
        else:
            gpu_phases, loss_value, diagnostics = _gpu_only_step_cpu(
                model=model,
                optimizer=optimizer,
                waveform=waveform,
                cfg=cfg,
                train=bool(train),
            )

        phases = _merge_io_and_gpu_phases(gpu_phases, data_loading_ms=data_loading_ms)

        if step >= int(warmup):
            timed_phase_history["forward_loss_ms"].append(phases["forward_loss_ms"])
            timed_phase_history["backward_ms"].append(phases["backward_ms"])
            timed_phase_history["optimizer_ms"].append(phases["optimizer_ms"])
            timed_phase_history["sync_ms"].append(phases["sync_ms"])
            timed_phase_history["data_loading_ms"].append(phases["data_loading_ms"])
            timed_phase_history["gpu_step_ms"].append(phases["gpu_step_ms"])
            timed_phase_history["end_to_end_step_ms"].append(phases["end_to_end_step_ms"])
            timed_phase_history["step_total_ms"].append(phases["step_total_ms"])
            timed_losses.append(loss_value)
            for key in DIAGNOSTIC_KEYS:
                value = diagnostics.get(key)
                if value is not None:
                    diag_history[key].append(float(value))

    summary = {k: _summarize_ms(v) for k, v in timed_phase_history.items()}
    mean_e2e_ms = summary["end_to_end_step_ms"]["mean_ms"]
    samples_per_second = 1000.0 * batch_size / max(mean_e2e_ms, 1e-8)
    audio_seconds_per_second = 1000.0 * (batch_size * seconds) / max(mean_e2e_ms, 1e-8)
    mean_gpu_ms = summary["gpu_step_ms"]["mean_ms"]
    samples_per_second_gpu_only = 1000.0 * batch_size / max(mean_gpu_ms, 1e-8)

    resolved: dict[str, Any] = {
        "device": str(device),
        "train": bool(train),
        "amp": amp if use_amp else "none",
        "tf32": bool(tf32 and use_cuda),
        "batch_size": batch_size,
        "seconds": seconds,
        "samples_per_item": n_samples,
        "target_events_per_second": float(cfg["model"].get("target_events_per_second", 0.0)),
        "segmentation_mode": str(cfg["model"].get("segmentation_mode", "hard")),
        "warmup": int(warmup),
        "steps": int(steps),
        "input_source": input_meta["input_source"],
        "dataset_kind": input_meta["dataset_kind"],
        "data_root": input_meta["data_root"],
        "num_audio_files": input_meta["num_audio_files"],
    }
    result = {
        "config_path": str(config_path),
        "input": input_meta,
        "resolved": resolved,
        "timing": summary,
        "throughput": {
            "samples_per_second": float(samples_per_second),
            "audio_seconds_per_second": float(audio_seconds_per_second),
            "samples_per_second_gpu_only": float(samples_per_second_gpu_only),
        },
        "loss": {
            "mean": float(statistics.fmean(timed_losses)) if timed_losses else 0.0,
            "last": float(timed_losses[-1]) if timed_losses else 0.0,
        },
        "segmentation_diagnostics": {
            key: (float(statistics.fmean(values)) if values else None)
            for key, values in diag_history.items()
        },
    }
    return result


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = _prepare_config(
        cfg=cfg,
        mode=args.mode,
        batch_size=args.batch_size,
        seconds=args.seconds,
        target_events_per_second=args.target_events_per_second,
    )
    if args.device == "cpu":
        cfg["device"] = "cpu"
    elif args.device == "cuda":
        cfg["device"] = "cuda"
    elif torch.cuda.is_available():
        cfg["device"] = "cuda"
    result = run_benchmark(
        cfg=cfg,
        config_path=str(args.config),
        steps=int(args.steps),
        warmup=int(args.warmup),
        amp=str(args.amp),
        tf32=bool(args.tf32),
        train=bool(args.train),
        input_source=str(args.input_source),
    )

    print(json.dumps(result, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"saved={out_path}")


if __name__ == "__main__":
    main()
