# Aerial vehicle detection with a < 500k-parameter detector

Single-class (`vehicle`) detector for drone footage, trained from scratch on auto-labelled and
manually corrected frames from Pexels clips, evaluated per range band (0-200 m, 200-400 m).

## Data

_TODO: clips, roles (see `configs/clips.yaml`), frame extraction, range estimation._

## Labels

_TODO: auto-labelling models, review procedure, added / removed / fixed counts._

## Training

_TODO: architecture (`configs/tiny_p2p4.yaml`, 477,427 params), changes vs YOLO11n, training setup._

## Eval setup

_TODO: matching rules, range-band assignment, metric definitions._

## Results

_TODO: per-band detection rate, precision, false alarms/min, time to first detection, mAP@0.5._

## What next

_TODO_

---

Setup: Python 3.12 on Windows. `pip install -r requirements.txt` (main, CUDA 12.8 PyTorch);
Label Studio in a separate env: `pip install -r requirements-labelstudio.txt`.
Design decisions: [docs/decisions.md](docs/decisions.md). AI usage: [docs/ai_usage.md](docs/ai_usage.md).
