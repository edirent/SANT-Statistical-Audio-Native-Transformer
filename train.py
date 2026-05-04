from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from sant.data import build_train_dataset
from sant.losses import sant_loss
from sant.model import SANTMVP


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sant_mvp.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 7)))
    torch.set_num_threads(int(cfg.get("num_threads", 1)))
    device = torch.device(cfg.get("device", "cpu"))
    run_dir = Path(cfg.get("run_dir", "runs/sant_mvp"))
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_train_dataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.get("batch_size", 4)),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 0)),
        drop_last=True,
    )

    model = SANTMVP(sample_rate=int(cfg.get("sample_rate", 16000)), **cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 5e-4)), weight_decay=1e-4)

    model.train()
    step = 0
    max_steps = int(cfg.get("max_steps", cfg.get("train_steps", 20)))
    while step < max_steps:
        for batch in loader:
            waveform = batch["waveform"].to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(waveform)
            loss, metrics = sant_loss(outputs, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if step % 5 == 0:
                msg = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
                print(f"step={step:04d} {msg} events={outputs['event_mask'].sum(dim=1).float().mean().item():.1f}")
            step += 1
            if step >= max_steps:
                break

    ckpt = {"model": model.state_dict(), "config": cfg}
    torch.save(ckpt, run_dir / "checkpoint.pt")
    print(f"saved={run_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
