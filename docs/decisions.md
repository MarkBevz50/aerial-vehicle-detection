# Decisions log

Format: what / why / alternatives. Newest at the bottom.

## 2026-12-02 — Environment

**What.** Python 3.12.4, two venvs:
- `.venv`: torch 2.11.0+cu128, torchvision 0.26.0+cu128, ultralytics 8.4.225, sahi 0.14.1,
  opencv-python 5.1.0.95, supervision 0.32.3, fiftyone 1.22.1, pandas, matplotlib (`requirements.txt`).
- `.venv-ls`: label-studio 1.23.2 with `sentry-sdk==2.77.0` (`requirements-labelstudio.txt`).

**Why.**
- Python 3.12: 3.14 is too new for parts of the CV stack; 3.11 was not installed and 3.12 is supported by everything above.
- cu128 wheels: the driver (581.08) supports CUDA up to 13.0. cu128 is a mature build for Ada GPUs (RTX 4060);
  no separate CUDA toolkit needed.
- Separate Label Studio env: it pins its own Django / pydantic / numpy stack and runs as a standalone server,
  so isolating it avoids resolver fights with the training stack.
- `sentry-sdk<3`: label-studio 1.23.2 does not cap sentry-sdk; with 3.0.2 it crashes on startup
  (`TypeError: Unknown option 'send_default_pii'`).

**Alternatives.** One shared env (risk of conflicts); Docker for Label Studio (ruled out: native Windows, no Docker).

## 2026-12-02 — Detector architecture: `configs/tiny_p2p4.yaml` vs stock `yolo11n.yaml`

Parameter counts (Ultralytics 8.4.225, `DetectionModel`, counted as `sum(p.numel())`):

| Model | nc | Params | Detect strides |
|---|---|---|---|
| yolo11n (stock) | 80 | 2,624,080 | 8 / 16 / 32 |
| yolo11n (stock) | 1 | 2,590,035 | 8 / 16 / 32 |
| **tiny_p2p4** | 1 | **477,427** | 4 / 8 / 16 |

Changes vs yolo11n:

| | yolo11n | tiny_p2p4 |
|---|---|---|
| depth multiple | 0.50 | 0.50 (same) |
| width multiple | 0.25 | 0.25 (same) |
| max channels | 1024 | **256** |
| backbone P5 stage (Conv s2 + C3k2 at 1/32) | yes | **removed**; SPPF moved to the end of P4 |
| C2PSA attention block | yes | **removed** |
| neck | top-down P5→P4→P3, bottom-up P3→P4→P5 | top-down P4→P3→**P2**, bottom-up P2→P3→P4 |
| Detect inputs | P3, P4, P5 | **P2, P3, P4** |
| classes | 80 | 1 (`vehicle`) |

Effective channel widths: Ultralytics applies the cap before the width multiplier
(`min(c, max_ch) * width`), so with max 256 every stage at P3 and below tops out at
256 * 0.25 = **64** channels (yolo11n: 64 / 128 / 256 at P3 / P4 / P5). The P2 head path is 32 channels.
The Detect head is 227,507 params, 48% of the model; the backbone + neck is ~250k.

**Why.**
- Vehicles from 200-400 m altitude/range are a few to a few tens of pixels: a stride-4 (P2) head keeps them resolvable,
  while a stride-32 (P5) head only helps large objects, which do not occur here.
- Dropping P5 and C2PSA removes the most expensive layers (P5 backbone + C2PSA + P5 neck = ~1.58M of yolo11n's 2.59M params) and the max-channels cap
  brings the model under the 500k budget without reducing depth.

**Alternatives.** yolo11n with width 0.10 and P3-P5 (fits the budget but loses small-object resolution);
keeping P5 with fewer channels (parameters spent on a scale that is not needed).

Trained from scratch (no pretrained checkpoint matches this graph).

## 2026-12-02 — OPEN: eval clip is portrait

`eval.mp4` is coded 2160x3840 (portrait, no rotation tag); A-D are landscape.
The distance formula uses `W` = frame width with HFOV = 84 deg. For a portrait frame, `W = 2160` is the
short side; if 84 deg is the camera's FOV across the sensor's long side (or diagonal), using it across the
short side overestimates `f_px` and shifts objects to the far band. To decide before range-band evaluation:
which side HFOV applies to in a portrait frame.
