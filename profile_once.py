from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from benchmark import _prepare_config, _resolve_device, load_config, set_seed
from sant.losses import sant_loss
from sant.model import SANTMVP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile one SANT train step with torch.profiler.")
    parser.add_argument("--config", type=str, default="configs/sant_mvp.yaml")
    parser.add_argument("--mode", type=str, choices=["hard", "soft"], default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=str, required=True)
    return parser.parse_args()


def _autocast_kwargs(device: torch.device) -> dict[str, Any]:
    if device.type == "cuda":
        return {"device_type": "cuda", "dtype": torch.bfloat16, "enabled": True}
    return {"device_type": "cpu", "enabled": False}


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = _prepare_config(
        cfg=cfg,
        mode=args.mode,
        batch_size=args.batch_size,
        seconds=args.seconds,
    )
    if args.device == "cpu":
        cfg["device"] = "cpu"
    elif args.device == "cuda":
        cfg["device"] = "cuda"
    elif torch.cuda.is_available():
        cfg["device"] = "cuda"
    set_seed(int(cfg.get("seed", 7)))
    torch.set_num_threads(int(cfg.get("num_threads", 1)))

    device = _resolve_device(cfg)
    sample_rate = int(cfg.get("sample_rate", 16000))
    seconds = float(cfg.get("seconds", 1.0))
    batch_size = int(cfg.get("batch_size", 4))
    n_samples = max(1, int(round(sample_rate * seconds)))
    waveform = torch.randn(batch_size, n_samples, device=device)

    model = SANTMVP(sample_rate=sample_rate, **cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 5e-4)), weight_decay=1e-4)
    model.train()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out_dir)),
    ) as prof:
        with torch.profiler.record_function("sant_train_step"):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(**_autocast_kwargs(device)):
                outputs = model(waveform)
                loss, _ = sant_loss(outputs, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        prof.step()

    print(f"trace_dir={out_dir}")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))


if __name__ == "__main__":
    main()
