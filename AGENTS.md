# SANT MVP Agent Guide

## Project purpose

SANT MVP is a Statistical Audio-Native Transformer prototype.  
The model learns event-level statistical tokens from STFT frame features and reconstructs frame features for MVP training validation.

## Core architecture constraints

- Keep both segmentation paths:
  - hard segmentation (boundary list based)
  - soft segmentation (assignment matrix based)
- Do not collapse SANT into a vanilla spectrogram Transformer baseline.
- Keep information-geometric attention in the transformer stack.
- Do not remove or bypass event-statistics tokenization.
- Avoid heavy new dependencies (especially no torchaudio requirement).

## Required commands

- `pytest -q`
- `python train.py --config configs/sant_mvp.yaml`
- `python train.py --config configs/sant_fsdd_smoke.yaml` (real WAVs under `data/real/fsdd/recordings`, resampled to config `sample_rate` without torchaudio)
- `python benchmark.py --config configs/sant_mvp.yaml --input-source synthetic --mode soft --batch-size 8 --seconds 2 --target-events-per-second 40 --steps 50 --warmup 10 --amp bf16 --tf32 --train --output runs/benchmarks/soft_2s_b8.json`
- `python benchmark.py --config configs/sant_fsdd_smoke.yaml --input-source dataset --mode soft ...` (real WAV I/O; JSON includes `data_loading_ms`, `gpu_step_ms`, `end_to_end_step_ms`, `num_audio_files`, …)
- `python run_4090_benchmarks.py --config configs/sant_mvp.yaml --output-dir runs/benchmarks/4090`

## Warnings

- Do not remove hard segmentation path.
- Do not remove soft segmentation path.
- Do not replace SANT with a plain Transformer over spectrogram frames.
