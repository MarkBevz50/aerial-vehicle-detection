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

## 2026-12-02 — Distance formula: FOV along the long side (resolves the portrait-eval question)

`eval.mp4` is coded 2160x3840 (portrait, no rotation tag); A-D are landscape.

**Problem.** The original formula `f_px = (W/2) / tan(HFOV/2)` with HFOV = 84 deg treats 84 deg as the FOV
across the frame width. For the portrait eval clip `W = 2160` is the short side, which makes `f_px`
too small and therefore **underestimates** distance (`d = L_car * f_px / L_px`), pushing far vehicles
into the near band.

**What.** `d = L_car * f_px / L_px`, `f_px = (max(W, H) / 2) / tan(FOV_long / 2)`,
`FOV_long = 72 deg`, `L_car = 4.5 m`, `L_px` = longer side of the box. Implemented once in `src/geometry.py`.

**Why.**
- The DJI-typical "84 deg" is the **diagonal** FOV of a 24 mm-equivalent lens on a 4:3 sensor.
  Along the long side: `2 * atan(tan(42 deg) * 4/5) = 71.5 deg`, rounded to 72 deg.
  16:9 video keeps the full sensor width, so the long-side FOV stays ~72 deg.
- 2160x3840 cannot be cropped from a 3840x2160 frame, so the eval clip is true vertical shooting
  (camera rotated); its long side is the sensor's long side.
- Decided before any range numbers were computed.

**Alternatives.** Keep 84 deg across the width (wrong for portrait and overstates FOV for landscape);
per-clip FOV from EXIF/drone model (not available for Pexels downloads).

## 2026-12-02 — Frame extraction

**What.** All clips sampled at 5 fps by timestamp (`src = round(k / 5 * native_fps)`), native resolution,
JPEG q95, sequential decode (exact frame indices). 615 frames, 1.13 GB (`data/frames/manifest.csv`).

**Why.** 5 fps gives ~6 near-duplicate-free frames per second of video for labelling while keeping
label-review effort bounded; same rate for every clip keeps per-clip weights proportional to duration.
Native resolution because far vehicles are only tens of pixels; resizing is a training-time choice.

**Alternatives.** Every frame (5x the labelling work, mostly duplicates); per-clip fps (unequal clip weighting).

## 2026-12-02 — OPEN: eval clip has no 200-400 m data (hard rule 4)

`scripts/eval_range_check.py` (30 evenly spaced eval frames, COCO yolo11x + SAHI 1280/0.2, conf 0.3):
18 vehicle boxes, **all in 0-200 m** (estimated 30-100 m; box long side 139-408 px). 200-400 m: 0, >400 m: 0.

The box count is a lower bound (yolo11x misses many vehicles in this top-down view), but the band result
does not depend on recall: visually the whole clip is a low-altitude, near-nadir shot where every vehicle
is ~150-400 px long. A car at 200 m would be ~59 px (f_px = 2643 for 2160x3840). So the eval clip
cannot provide 200-400 m data. Per hard rule 4 an additional eval clip is required and must be documented.
This check was used for data coverage only; it did not influence any model or labelling setting.

## 2026-12-02 — Range coverage of all clips (`scripts/range_check.py`)

COCO yolo11x + SAHI (1280, overlap 0.2, conf 0.3), 30 evenly spaced frames per clip, classes
car/truck/bus/motorcycle. Counts are a lower bound (COCO misses many top-down vehicles) and include
some false positives; they were used for data coverage only.

| Clip | Boxes | 0-200 m | 200-400 m | >400 m | Frames with 200-400 m |
|---|---|---|---|---|---|
| A | 203 | 4 | 192 | 7 | 30/30 |
| B | 206 | 61 | 91 | 54 | 30/30 |
| C | 736 | 433 | 297 | 6 | 27/30 |
| D | 595 | 583 | 12 | 0 | 11/30 |
| eval | 20 | 20 | 0 | 0 | 0/30 |
| Candidate_A (1080p) | 126 | 39 | 49 | 38 | 24/30 |
| Candidate_B (4K) | 718 | 233 | 284 | 201 | 30/30 |

## 2026-12-02 — Extra eval clip `eval2` (hard rule 4) — resolves the OPEN item above

**What.** Added Pexels 39626813 (https://www.pexels.com/video/aerial-view-of-highway-with-minimal-traffic-39626813/),
3840x2160, 59.94 fps, trimmed to 0-12 s, as `eval2` with role eval (`Data_Raw/eval2.mp4`). 60 frames at 5 fps.

**Why.** Rule 4: both range bands must have eval data, and the original eval clip has 0 vehicles at 200-400 m
(low-altitude near-nadir shot, every vehicle ~150-400 px long). The clip was chosen **by range coverage only**
(table above), not by any detector results or metrics. Trim to 12 s keeps eval labelling effort bounded while
still covering the 200-400 m band in every checked frame.

**Alternatives.** Candidate_A (Pexels 1080p highway clip): fewer vehicles, soft/re-encoded image,
200-400 m vehicles in 24/30 frames only. Using the untrimmed 23 s clip: ~2x eval labelling for the same scenes.

## 2026-12-02 — Validation clip changed from D to B

**What.** New split: train = A, C, D; val = B; eval = eval + eval2. Previously val = D.

**Why.** Checkpoint and confidence threshold are chosen on val, so val must cover both bands.
D has 583 / 12 boxes at 0-200 / 200-400 m (200-400 m in 11/30 frames); B has 61 / 91 (both bands in every frame).
Decided on train-side coverage only (no eval data involved).

**Alternatives.** Keep D (val metrics for 200-400 m would rest on a dozen boxes); val = C (most data in both bands,
but removing it from train costs the largest share of training vehicles).

## 2026-12-02 — Class definition

**What.** `vehicle` = car, van, truck, bus, auto-rickshaw. Motorcycles and bicycles are **not** vehicles.
Applies to labelling of all clips (train, val, eval).

**Why.** The distance formula assumes a car-size object (L = 4.5 m); a 2 m motorcycle would be placed at
roughly double its true distance. At 200-400 m motorcycles are only a few pixels long and cannot be labelled
consistently. Auto-rickshaws (common in eval2) are car-size and drive in the same lanes.

**Note.** The range-coverage numbers above still include COCO `motorcycle`; they were a coverage check only
and the band conclusions do not depend on it.

**Alternatives.** COCO-style car/truck/bus/motorcycle (inconsistent with the distance model);
cars only (drops trucks/buses that are clearly vehicles).

## 2026-12-02 — Oblique foreshortening: no correction

**What.** Distance stays `d = L_car * f_px / L_px` with `L_px` = longer box side; no viewing-angle correction.

**Consequence.** In oblique clips (A, B, C, eval2) a car seen end-on is foreshortened. Model the car as a
box L x W x H = 4.5 x 1.8 x 1.5 m viewed end-on at depression angle θ: its image extent along the view direction is
`L·sinθ + H·cosθ` (ground length projected by sinθ, height by cosθ), so the overestimate is
`k(θ) = L / max(L·sinθ + H·cosθ, W)`: ~1.5x at 20 deg (4.5 / 2.95), ~1.3x at 30 deg (4.5 / 3.55), 1.0x at nadir,
up to 2.5x at grazing angles (θ → 0, the 1.8 m car width becomes the longer box side: 4.5 / 1.8).
Side-on cars are not affected (the longer side is L at any θ). The 200-400 m band therefore contains some nearer vehicles, and its metrics are likely
**optimistic**. The near-nadir `eval` clip is not affected.

**Why.** A proper fix needs camera tilt and height per clip (not available from Pexels metadata) and is out of
the time budget.

**Fix (What next).** Ground-plane geometry: estimate camera tilt/height (e.g. from the horizon or lane widths)
and compute distance from the box's ground contact point instead of its size.

## 2026-12-02 — Auto-labelling: two independent labelers (`scripts/autolabel.py`)

**What.** Two backends run through one shared code path with identical settings for every clip (eval included):
- `yolo`: COCO yolo11x, classes car/bus/truck -> `vehicle` (motorcycle dropped), fp32.
- `owlv2`: `google/owlv2-base-patch16-ensemble` (transformers 5.25.1, fp16), queries
  "car", "van", "truck", "bus", "auto rickshaw".
- Shared: one full-frame pass + tiles of 1280 px with 0.2 overlap (edge tiles shifted inward), keep score >= 0.05,
  class-agnostic greedy NMS with IoS > 0.5. Raw candidates go to `data/labels/raw/<model>/<clip>.jsonl`.

**Why.**
- Two models with different training data (COCO closed-set vs open-vocabulary web-scale) make partly independent
  errors, so their disagreements are a good queue for manual review.
- Tiling/merging implemented in the script instead of SAHI's `get_sliced_prediction`, so both backends run
  exactly the same slicing and merging (SAHI has no OWLv2 wrapper). Same parameters as the range check (1280 / 0.2 / IoS 0.5).
- Full-frame pass: large near-nadir vehicles (eval: up to ~400 px) can be cut by tile borders.
- Very low score floor (0.05): thresholds are chosen afterwards from pilot overlays of train/val frames.

**Pilot** (8 evenly spaced frames from each of A, C, D, B; no eval frames): see
`docs/figures/autolabel_pilot/counts.md`. Speed on the RTX 4060 Laptop: yolo 1.36 s/frame and OWLv2 1.09 s/frame
for 4K (9 passes); projected full run over all 675 frames: ~14 min (yolo) + ~11 min (OWLv2).

**Alternatives.** Grounding DINO (slower, heavier; kept as fallback if OWLv2 setup failed — it took ~2 min);
SAHI for yolo only (different merge logic per model); one labeler only (no disagreement signal).
