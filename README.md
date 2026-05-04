# SANT MVP: Statistical Audio-Native Transformer

This repository is a runnable MVP for a statistical audio-native transformer.
It does **not** claim to be a production audio foundation model. It is a scaffold for testing the core idea:

1. Convert waveform to complex STFT-derived statistical features.
2. Score adaptive event boundaries.
3. Convert each event into a distributional token: `(mu, logvar, duration)`.
4. Run a Transformer layer whose attention contains an information-geometric distance bias.
5. Reconstruct frame-level audio statistics and predict event statistics.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Smoke test

```bash
pytest -q
```

## Train on synthetic audio

```bash
python train.py --config configs/sant_mvp.yaml
```

For a larger GPU-oriented starting point:

```bash
python train.py --config configs/sant_research.yaml
```

Expected output: finite losses, plus a checkpoint in `runs/sant_mvp/checkpoint.pt`. The default config is intentionally tiny and sets `num_threads: 1` so it can run quickly on CPU smoke tests.

## Real audio (FSDD)

Configs such as `configs/sant_fsdd_smoke.yaml` expect WAVs under `data/real/fsdd/recordings/`. That directory is **gitignored** because it is usually a separate dataset checkout (nested `.git`) plus thousands of audio files.

Clone or copy FSDD into `data/real/fsdd/` on your machine only; do not commit it into this repository.

If you already ran `git add .` and Git recorded `data/real/fsdd` as an embedded repository (gitlink), remove it from the index once (**`-f` is required** when the staged type disagrees with the working tree):

```bash
git rm --cached -rf data/real/fsdd
```

Then commit again; `.gitignore` will keep it untracked.

## Main files

- `sant/features.py`: STFT front-end and log-magnitude / phase-delta features.
- `sant/segmenter.py`: content-aware boundary scorer and greedy event boundary extraction.
- `sant/tokenizer.py`: event statistics encoder producing distributional tokens.
- `sant/attention.py`: information-geometric self-attention for diagonal Gaussian tokens.
- `sant/model.py`: end-to-end SANT MVP.
- `sant/losses.py`: reconstruction, statistical NLL, boundary regularization.
- `sant/data.py`: synthetic audio dataset.
- `train.py`: minimal training loop.

## Design limits

The hard top-k event segmentation is not fully differentiable. That is intentional for this MVP. The segmenter receives regularization loss directly, while the rest of the model tests whether distributional event tokens and information-geometric attention are useful. The next research step is replacing hard segmentation with soft assignment, monotonic attention, or dynamic programming.
