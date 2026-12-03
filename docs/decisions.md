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
JPEG q95, sequential decode (exact frame indices). 675 frames (A 97, B 157, C 85, D 123, eval 153, eval2 60), 1.26 GB (`data/frames/manifest.csv`).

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

## 2026-12-02 — Auto-label pilot review (basis for the label policy)

Visual review of the pilot overlays (`docs/figures/autolabel_pilot/`, train/val frames A, B, C, D only):
- **OWLv2.** Far vehicles are real from a score of ~0.30; 0.25-0.30 is uncertain; below 0.25 it is mostly junk.
  Rare high-score false positives on buildings (0.28-0.29, once 0.49 on D).
- **yolo11x (COCO).** Rare false positives above 0.3 (traffic cones, trailers), mostly visible on C.
- **C, dense parking rows.** Neighbouring vehicles are not merged by the IoS-NMS (IoS > 0.5) -> keep it.

Only 6 overlays are committed (one full frame + one far crop for A, B, D); the rest stay local (git-ignored).

## 2026-12-02 — Class definition update: trailers, cones

**What.** A trailer attached to a tractor is part of the truck (one box around tractor + trailer); a standalone
trailer is **not** a vehicle. Traffic cones and other road furniture are not vehicles.

**Why.** Seen as yolo false positives in the pilot. A standalone trailer does not move on its own and its length
does not fit the car-size distance model; splitting a tractor-trailer into two boxes would count one vehicle twice.

## 2026-12-02 — Label policy (`scripts/merge_labels.py`)

Identical for every clip, eval included. Matching is greedy one-to-one by IoU between yolo and OWLv2 boxes.

| Decision | Rule | In "before review" labels | Review queue |
|---|---|---|---|
| AGREE | yolo and OWLv2 match (IoU >= 0.3), each score >= 0.1 | yes | only if flagged (HIGH) |
| SINGLE-HIGH | unmatched yolo >= 0.4, or unmatched OWLv2 >= 0.30 | yes | LOW |
| SINGLE-MID | unmatched yolo 0.15-0.4, or unmatched OWLv2 0.25-0.30 | no | HIGH |
| dropped | below that | no | kept as hints for the missed-vehicle search |

Matched pair: box = mean of the two boxes, score = max of the two scores.

Extra HIGH-priority flags on any accepted box:
- `far`: implied distance > 450 m (`src/geometry.py`).
- `aspect`: long/short side > 3.
- `size_row`: box long side > 3x or < 1/3 of the median long side of accepted boxes in the same horizontal
  strip of the clip (8 strips; strips with < 10 boxes use the clip median). Same image row ~ same range,
  so this is "box size implausible for its range". Factor 3 leaves room for buses/trucks (~2.5x a car).
- `overlap`: IoS > 0.5 with a higher-ranked accepted box (AGREE first, then by score), i.e. a likely duplicate
  or a part-of-vehicle box.

Outputs: `data/labels/auto/<clip>/*.txt` (YOLO format; the "before review" snapshot used for the
added/removed/fixed counts, never overwritten), `data/labels/queue/<clip>.csv`, `data/labels/hints/<clip>.csv`.

**Why.**
- Thresholds come from the pilot review of train/val frames only (no eval frames, no detector of ours involved),
  then applied unchanged to eval (hard rules 1-2).
- Agreement of two models with different training data is the strongest automatic evidence; single-model boxes are
  accepted only above the score where the pilot showed them mostly real, and still queued for a check.
- The flags target the error modes seen in the pilot (buildings, cones/trailers, duplicate boxes) and the far
  band, where both models are least reliable.

**Alternatives.** WBF instead of the plain mean (same result for a single pair, extra dependency);
one global threshold per model without the agreement rule (either too many FPs or too many misses at far range);
reviewing every box (not feasible in the time budget).

## 2026-12-02 — Review unit: track instead of box; label policy v2

**Problem.** Pilot rate projected to the full run: ~12 HIGH boxes/frame x 675 frames at ~5 s each is more than
the whole 8 h budget. Review time, not compute, is the bottleneck.

**What.**
- The `size_row` and `overlap` flags (previous entry) are kept as proposed.
- `far` flag only on non-AGREE boxes: a far box both models agree on is accepted without review.
- On **train** clips (A, C, D) SINGLE-MID boxes are not reviewed: dropped by policy (`DROP-MID`, written to
  hints/). On val (B) and eval they stay in the HIGH queue. The rules are still identical for all clips
  except this budget cut; train label noise costs some recall, val/eval label noise would bias the metrics.
- **Tracking** (`scripts/track_labels.py`): ByteTrack + camera motion compensation (BoT-SORT without ReID)
  per clip over accepted + queued boxes at 5 fps. Loose settings because the drone moves: all boxes get
  score 1.0 (the two labelers' scores are not comparable), match if IoU > 0.1 (`match_thresh` 0.9),
  lost-track buffer 5 frames, boxes scaled 3x for association only (buffered IoU; stored boxes unchanged).
  Every box gets a `track_id`
  (the first box of a track that is confirmed on its second frame is kept). Track priority = max priority
  of its boxes; a track is HIGH if any box is HIGH.
- **Review** (`scripts/track_sheets.py`, train/val only): contact sheets with one row per HIGH track
  (first / middle / last crop, 3x the box side as context, upscaled to 160 px; id, length, sources, max score,
  distance, flags), 30 tracks per JPG. Rejected track ids go into `data/labels/review/<clip>_reject.txt`
  (empty file = accept all; a missing file is an error). Very short tracks (1-2 boxes) and gaps inside tracks
  are listed as CSVs next to the sheets. Eval clips are reviewed later in Label Studio.
- **Apply** (`scripts/apply_review.py`): drops all boxes of rejected tracks, keeps all boxes of other tracks
  (including SINGLE-MID boxes of accepted HIGH tracks), linearly interpolates gaps of <= 2 frames inside kept tracks,
  writes `data/labels/clean/<clip>/`. Never touches `data/labels/auto/`.
  Counts vs the snapshot: removed = snapshot boxes in rejected tracks; added = kept SINGLE-MID + interpolated
  boxes; fixed = box edits (none at this stage).

**Why.** One accept/reject decision per track (~2 s on a sheet) replaces 5-20 box decisions; a real vehicle
persists over several frames while most false positives (buildings, cones) are either short tracks or obvious
in 3 crops. Box-level counts stay exact because the same boxes are carried through.

**Trade-offs.** An ID switch between a real vehicle and a false positive can put both in one track; the
reject is all-or-nothing per track. Tracks that are LOW or unflagged are not looked at.

**Tracker implementation.** supervision 0.32 no longer ships ByteTrack (moved to the separate `trackers`
package), so ultralytics' trackers are used (already installed; pulls in `lap`, now pinned).

**Tracker tuning** (decided on train/val clips A-D; eval rows were printed in the same table but not used).
Metric: share of boxes that end up in tracks of >= 5 boxes. Plain ByteTrack fragmented badly:
frame-to-frame the nearest box centre moves ~1.0 box length on A (fast highway traffic, ~15 px cars) and ~0.6 on C
(camera motion), so IoU between frames is often 0.

| Setting | A | B | C | D | HIGH tracks A-D |
|---|---|---|---|---|---|
| ByteTrack | 0.33 | 0.79 | 0.50 | 0.77 | 1345 |
| + camera motion compensation (BoT-SORT, sparse optical flow) | 0.33 | 0.85 | 0.90 | 0.79 | 1268 |
| + buffered IoU, boxes x2 | 0.76 | 0.88 | 0.95 | 0.89 | 756 |
| **+ buffered IoU, boxes x3** | **0.96** | **0.88** | **0.96** | **0.94** | **590** |

ID-switch check for x3: consecutive boxes of one track change size by > 2x in 0.0 / 0.5 / 0.4 / 1.0 % of steps
(A / B / C / D). Larger association boxes raise the risk of swaps between neighbours in dense rows;
the sheets show first/middle/last crops, so a swap is visible during review.
Logs: `runs/track_labels_bytetrack.log`, `runs/track_labels_scale{2,3}.log`.

**Alternatives.** Box-level review of a reduced queue (still hours); reviewing only a sample of frames
(leaves unreviewed noise in val); a CVAT-style video tracker UI (ruled out: no Docker/CVAT).

## 2026-12-02 — Full auto-labelling run

The first run (`runs/autolabel_crash1.log`) died with exit code 139 (native crash) after yolo A, B, C.
At that time the system commit charge was nearly exhausted (~0.9 GB free virtual memory with 13 GB free RAM;
a second torch process failed with "paging file is too small"). The run was resumed per clip
(yolo: D, eval, eval2, then OWLv2 for all clips) with unchanged settings; outputs are written per clip,
and the yolo A, B, C files were complete (each clip file is closed before the next starts). `yolo/run_meta.json` covers only the resumed clips;
timings for A, B, C are in `runs/autolabel_crash1.log`.

## 2026-12-03 — Training dataset: tiles (`scripts/build_dataset.py`)

**What.** Tiles of 1280 px with 0.2 overlap from native-resolution frames, same grid as auto-labelling
(`src/tiling.py`, shared). train = A, C, D; val = B; eval clips never enter the dataset. A box is clipped to the
tile and kept if >= 50% of its area is inside (the rest of a cut vehicle is whole in the neighbouring tile).
All tiles with vehicles + random empty tiles = 10% of the vehicle-tile count per split (seed 0).
Built once per label set (`--labels auto|clean`) with identical settings.

Auto-label dataset: train 1694 tiles (1540 with vehicles, 154 empty), 21,147 boxes (0-200 m 12,281 /
200-400 m 6,273 / >400 m 2,593); val 843 tiles (766 / 77), 3,555 boxes (686 / 1,532 / 1,337). Counts are per tile.

**Why.** Training at imgsz 1280 on tiles keeps native resolution, so 10-20 px vehicles are not downscaled;
the same tiling at inference keeps train and test scales identical.

**Alternatives.** Whole frames downscaled to 1280 (4K frames lose 3x resolution: far cars vanish);
random crops on the fly (needs a custom dataloader).

## 2026-12-03 — Training recipe and checkpoint selection (`scripts/train.py`)

**What.** Ultralytics, `configs/tiny_p2p4.yaml` from scratch (477,427 params), imgsz 1280, flipud 0.5,
other augmentations at defaults, seed 0, deterministic, early stopping off. The same recipe and epoch count are used
for the auto-label baseline and the reviewed-label run; only the labels differ.
**Checkpoint = epoch with the best val mAP@0.5 on clip B** (Ultralytics' default fitness is mAP@0.5:0.95;
overridden in `train.py`).

**Why.** The task metrics are detection rate / precision at IoU 0.5 (and 0.3): box tightness beyond 0.5 does not
matter, and auto-labels have loose boxes, so mAP@0.5:0.95 would reward fitting label noise. Selection on val only (rule 1).

**Alternatives.** Last epoch (no selection, depends on the schedule); mAP@0.5:0.95 (default; see above).

## 2026-12-03 — Batch, workers and epochs (chosen by memory and time budget)

**Smoke tests** (`configs/tiny_p2p4.yaml`, imgsz 1280, auto-label dataset, RTX 4060 Laptop 8 GB, Windows):

| batch / workers | result |
|---|---|
| 8 / 2 | Ultralytics GPU_mem 10.1 GB > 8 GB VRAM: the driver spills into shared system memory, then a DataLoader worker fails with MemoryError |
| 4 / 2 | train epoch OK (84 s, 5.5 GB VRAM), then a validation worker dies: Ultralytics starts 2x workers for val, i.e. 1 main + 2 train + 4 val processes, each with its own torch/CUDA DLLs; the system commit limit (33 GB) is exhausted |
| **4 / 0** | **stable**: epoch with mosaic 163 s, without mosaic 138 s (both incl. ~30 s validation on 843 val tiles), peak VRAM 5.8 GB (nvidia-smi; 5.3 GB reserved by torch), GPU max 73 C |

The P2 head (stride 4, 320x320 grid at 1280) plus dense tiles (up to ~100 boxes) make the label assigner the memory peak,
not the 477k-param network.

**What.** batch 4, workers 0, **75 epochs** (last 10 without mosaic, Ultralytics default) -> ~65 x 163 + 10 x 138 s
~ 3.3 h. The reviewed-label run uses the **same epochs, batch and workers** (workers change the augmentation
random streams, so they are part of the recipe).

**Why.** Epochs are set by the time budget for an overnight run (~3-3.5 h), not tuned on any metric;
the checkpoint inside the run is still selected by val mAP@0.5 on B. No eval data involved.

**Alternatives.** batch 2 with workers 2 (more processes, same commit problem); a larger page file
(would allow workers > 0; did not take effect here); fewer epochs (under-trained from scratch).

## 2026-12-03 — Track review results; known limitations of whole-track rejection

**Review done** (contact sheets, HIGH tracks only): B 165 of 234 HIGH tracks rejected, D 142 of 172;
A and C not reviewed (time budget), kept by policy. Inputs committed in `docs/label_review/`
(`apply_review.py` reads `data/labels/review/` first, then this copy). One transcription error in
`D_reject.txt` (276 -> 277) was caught by checking all ids against the sheet index before applying.

| clip | auto boxes | rejected tracks | removed | added (SINGLE-MID) | added (interp.) | fixed | clean boxes |
|---|---|---|---|---|---|---|---|
| A | 3413 | 0 | 0 | 0 | 138 | 0 | 3551 |
| B | 2174 | 165 | 433 | 150 | 46 | 0 | 1937 |
| C | 2277 | 0 | 0 | 0 | 33 | 0 | 2310 |
| D | 6551 | 142 | 2305 | 0 | 304 | 0 | 4550 |

**Mixed tracks on D are kept rejected as whole tracks.** A sanity sheet of the longest rejected tracks
(`scripts/long_rejected_sheet.py`) showed no parked cars, but several long D tracks (e.g. T52, T83, T138, T152)
contain some real cars among motorcycles / junk.

**Known limitations.**
- The 3x buffered-IoU BoT-SORT merges neighbouring objects in dense city traffic (D), so whole-track rejection
  drops some true cars from the **train** labels (missed positives).
- Both labelers call motorcycles "vehicle" (yolo11x and OWLv2 agree on them in D), so AGREE does not filter them;
  motorcycles in unreviewed tracks of A / C / D remain as label noise.
- Fix (What next): box-level review of mixed tracks, or a tighter tracker (smaller association boxes) for dense scenes;
  a motorcycle-vs-car check (e.g. COCO yolo motorcycle score) in the merge policy.

## 2026-12-03 — Baseline diagnosis (auto labels); recipe unchanged for the clean run

`scripts/check_detector.py` on `runs/baseline_auto` best.pt (epoch 50, val mAP@0.5 0.144), train/val tiles only:

| | 0-200 m P / R | 200-400 m P / R | >400 m P / R | all P / R |
|---|---|---|---|---|
| train (150 random tiles), IoU 0.5 | 0.84 / 0.84 | 0.80 / 0.79 | 0.73 / 0.78 | 0.82 / 0.82 |
| val B (843 tiles), IoU 0.5 | 0.12 / 0.09 | 0.57 / 0.21 | 0.32 / 0.16 | 0.34 / 0.17 |

(IoU 0.3 gives nearly the same numbers: the gap is detection, not localisation.)

**Diagnosis.**
- Not a bug: GT boxes drawn on 6 train + 6 val tiles are aligned.
- Not underfit: train P/R 0.82 / 0.82; val mAP plateaus from ~epoch 30; train losses keep falling while val cls loss
  rises after epoch 50.
- The gap is poor generalisation to B (suburban, oblique, low sun; near-band false positives on roofs, sheds,
  bins; missed cars in driveways) plus ~34% likely junk in the raw B GT (33% of boxes > 400 m, 11% in OWL-only
  tracks, mostly overlapping; plus AGREE boxes on roofs).

**Decision.** The recipe stays unchanged for the clean run (75 epochs, batch 4, workers 0, seed 0, flipud 0.5,
checkpoint = best val mAP@0.5), so the two runs differ only in labels.

## 2026-12-03 — Val B is reviewed in full

**What.** Besides the 234 HIGH tracks, all remaining B tracks (LOW / unflagged) are reviewed on contact sheets
(`data/labels/review/sheets/B_rest/`); rejected ids are appended to `B_reject.txt`.

**Why.** Val drives checkpoint and confidence-threshold selection, so its labels must be clean; train clips stay
partially reviewed because label noise there costs some accuracy but does not bias any decision.

**Result (B fully reviewed).** 67 of the 92 non-HIGH B tracks rejected (ids checked against the `B_rest` sheet index;
e.g. T200 is a non-HIGH track). B now: 232 of 326 tracks rejected, removed 542, added 196, clean 1,828 boxes in 94 tracks.
Edit counts by IoU matching auto vs clean: `docs/label_edits.md` (`scripts/label_edits.py`).

## 2026-12-03 — Clean dataset and run

`build_dataset.py --labels clean` (same settings as auto):

| split | tiles (vehicle / empty) | boxes | 0-200 m | 200-400 m | >400 m |
|---|---|---|---|---|---|
| train auto | 1694 (1540 / 154) | 21,147 | 12,281 | 6,273 | 2,593 |
| train clean | 1684 (1531 / 153) | 17,528 | 9,460 | 5,423 | 2,645 |
| val auto | 843 (766 / 77) | 3,555 | 686 | 1,532 | 1,337 |
| val clean | 751 (683 / 68) | 2,972 | 440 | 1,189 | 1,343 |

Review removed mostly near-band boxes; the >400 m band is almost unchanged (long, consistent far tracks were
accepted). Run `runs/clean/` launched with the baseline recipe; `args.yaml` identical to `runs/baseline_auto/`
except data / name / save_dir.

## 2026-12-03 — Eval labelling in Label Studio (`scripts/ls_make_tasks.py`)

**What.** One task per eval / eval2 frame (213), pre-annotated from the label policy only:
AGREE / SINGLE-HIGH as `vehicle` (exactly the `data/labels/auto/<clip>/` snapshot: 421 + 2,569 boxes),
SINGLE-MID as `check` (14 + 588) that must be resolved to `vehicle` or deleted. Region ids keep box and track ids.
Config `configs/ls_vehicle.xml`.

**Why.** Hard rule 1: eval GT starts from the two auto-labelers, never from our detector. The same policy as
train/val gives a comparable "before review" snapshot for the added/removed/fixed counts. Box-level review in LS
(not track sheets) because eval GT must be exact: it defines every reported metric.

## 2026-12-03 — Clean run interrupted (power outage) and resumed

The clean run stopped after epoch 35 and was resumed from `runs/clean/weights/last.pt`
(`python scripts/train.py --resume ...`); epochs 36+ continue in the same `results.csv`. Ultralytics does not save
the augmentation / dataloader RNG state, so the resumed run is **not bit-for-bit reproducible** (same recipe,
different random stream after epoch 35). The `time` column of `results.csv` restarts at the resume
(epoch 35: 4,486 s, epoch 36: 177 s), so total training time = sum of both sessions.

## 2026-12-03 — Eval GT: `ignore` regions

**What.** A third label `ignore` (added in the Label Studio UI during review; `configs/ls_vehicle.xml` updated)
marks ambiguous regions. Metric rule (to be implemented in the eval script):
- an ignore box is never counted as a miss (FN);
- an unmatched prediction that overlaps an ignore box with IoU >= 0.5 or IoS >= 0.5
  (intersection over the smaller box) is neither TP nor FP.
Matching to `vehicle` GT happens first; ignore only absorbs predictions left unmatched.

**Why.** Some objects cannot be decided from the pixels (heavily occluded, partly out of frame, motorcycle vs
small car at range). Forcing a decision either way would make the metrics depend on a coin flip.

**Alternatives.** Drop the frames (loses the other vehicles in them); label them vehicle / not vehicle anyway.

**Second interruption.** The clean run died again after epoch 40: cv2 "Insufficient memory" (system RAM / commit
exhausted while Label Studio and a browser were open next to training). After a reboot it was resumed from
`last.pt` (epoch 40) with LS and the browser closed; again not bit-for-bit reproducible. Page file at that point:
`C:\pagefile.sys` 8,000-12,000 MB (commit limit 39 GB; the intended 16-32 GB on D: did not apply).
Logs: `runs/clean.log` (epochs 1-35), first resume (36-40), `runs/clean_resume2.log` (41-75);
`runs/clean/results_before_resume2.csv` is a copy of results.csv taken before the second resume.

## 2026-12-03 — Eval GT fixes file instead of reopening Label Studio

**What.** `docs/label_review/eval_gt_fixes.csv` holds corrections applied on top of the LS export:
`relabel,<clip>,<region_id>,vehicle|ignore|delete` (in `ls_import_gt.py`, before validation),
`delete_track,<clip>,<track_id>` and `merge_tracks,<clip>,<track_a>,<track_b>` (in `gt_tracks.py`, after tracking;
b inherits a's id; merging tracks that share a frame is an error). Unknown region / track ids fail loudly.
Applied fixes are logged (`data/labels/gt/fixes_applied_*.csv`) and listed in `docs/label_edits.md`.
Order: `ls_import_gt.py` -> `gt_tracks.py` -> `label_edits.py`.

**Why.** Label Studio + browser next to training exhausted RAM once (clean run crash after epoch 40); a text file
of fixes is reviewable in git and replayable. `gt/<clip>.csv` (the import) is never modified, so re-running the
tracker gives the same ids and the fixes stay valid; if the export changes, track ids may shift and the
track fixes must be re-checked against the new sheets.

## 2026-12-03 — Clean run result and the effect of label review (val B)

**What.** The clean run (reviewed labels, recipe identical to baseline_auto) finished 75 epochs. Best val
mAP@0.5 during training: clean 0.148 at epoch 19 (last 0.084), baseline_auto 0.144 at epoch 50 (last 0.109).
These curves are not comparable: baseline_auto was validated on raw auto labels of B, clean on reviewed ones.
Fair comparison: both `best.pt` on the **reviewed** labels of B, full frames, the same tiled inference
(`scripts/predict.py`), each at its own F1-optimal threshold, 0-400 m, IoU 0.5 (full table: `docs/val_results.md`):

| trained on | conf | precision | recall | F1 | AP@0.5 | 200-400 m recall |
|---|---|---|---|---|---|---|
| auto labels | 0.45 | 0.639 | 0.225 | 0.333 | 0.246 | 0.312 |
| reviewed labels | 0.16 | 0.575 | 0.229 | 0.328 | 0.217 | 0.329 |

**Reading.** Label review gave no measurable gain on val B: the two models are within noise (one val clip,
157 frames, ~50 GT tracks at 0-400 m). Both fail at 0-200 m on B (recall 3-5 %) and detect only 4 of 50 tracks;
most 0-400 m TPs come from a single long track. The limit is the train -> val domain gap (train-tile P/R ~0.8,
see the baseline diagnosis), not label noise. The clean val curve is noisy (0.148 at epoch 19, 0.11-0.12 later),
so its best epoch is partly selection luck on B.

## 2026-12-03 — Shipped detector, operating threshold, frozen inference

**Shipped model** = `runs/clean/weights/best.pt` (epoch 19), copied to `weights/vehicle_tiny.pt`, 477,427
params (`configs/tiny_p2p4.yaml`, unchanged). Decided before any eval number was computed: the detector has
never been run on eval / eval2. Reason: it is the model of the full pipeline (auto-label -> review -> train),
and on val it is on par with the baseline (above), so there is no val evidence against it.

**Confidence threshold = 0.16.** Rule: argmax F1 over GT boxes at 0-400 m, IoU 0.5, on the reviewed labels of
val B (`eval_metrics.py --sweep-conf`, grid 0.01-0.95 step 0.01; sweep saved to `runs/clean/preds/conf_sweep.csv`).
F1 is flat around the peak (0.305 at 0.11, 0.328 at 0.16, 0.316 at 0.21). Alternatives: a fixed 0.25
(Ultralytics default; F1 0.30 here) or a precision target (would need a false-alarm budget we do not have).

**Frozen inference** (`configs/inference.yaml`): full-frame pass + 1280 px tiles, overlap 0.2, imgsz 1280,
Ultralytics per-tile NMS IoU 0.7, cross-tile merge = class-agnostic greedy NMS with IoS > 0.5, max_det 1000,
conf 0.16. Identical to the auto-labelling tiling / merge (`nms_ios` moved to `src/tiling.py`, shared).
`scripts/predict.py` refuses eval clips without `--allow-eval`; nothing in this file may change after eval.

## 2026-12-03 — Eval metric implementation (`scripts/eval_metrics.py`)

Predictions are matched (greedy by score, one-to-one, IoU >= 0.5; 0.3 secondary) to **all** GT boxes including
> 400 m, then banded: TP / FN by the GT box band, FP (unmatched predictions) by the predicted box band; a
prediction matched to > 400 m GT is not an FP; unmatched > 400 m predictions are dropped. Ignore regions are
never FN; unmatched predictions overlapping them (IoU or IoS >= 0.5) are not FP. Per band 0-200 / 200-400 /
0-400: detection rate, precision, F1, false alarms/min = FP * 60 * fps / N_frames (extraction fps, 5),
time to first detection = median over detected GT tracks (band of the first box) of (first matched frame - first
GT frame) / fps, never-detected tracks reported as a count; AP@0.5 (all-point, all predictions >= 0.01) as bonus.
Per clip and pooled (FA/min over the summed duration). Tested on val B only.

## 2026-12-03 — Why near (0-200 m) recall on val B is ~3 % (diagnostic, val only)

`scripts/check_near.py` on B frames 0 / 5 / 10 / 14 (output `runs/clean/preds/check_near/`): for every 0-200 m
GT box the best IoU among the **raw** predictions (all tiles + full-frame pass, before the IoS merge, any score
>= 0.01) is <= 0.20, so the merge step removes nothing relevant: the model never fires on these vehicles.
Cause is viewpoint, not size: B is a low-oblique, almost horizontal shot; its "near" vehicles are parked cars
seen from the side in front of houses (dark, partly occluded, long-thin boxes, e.g. T2 80x25 px), while
near-band vehicles in train (A / C / D) are seen top-down or steeply from above on roads. Cars on B's road,
seen from above, are detected. The size-based distance is also least reliable for these side-on boxes
(see "oblique foreshortening"). Consequence: the val near-band numbers measure a viewpoint the training data
does not contain; noted as a limitation and a "What next" item (more low-oblique training footage).
No setting was changed because of this check.

## 2026-12-03 — Eval GT track review applied

**What.** After reviewing the GT track sheets (`data/labels/review/sheets/eval_tracks/`), 51 track fixes were
added to `docs/label_review/eval_gt_fixes.csv` (52 fixes in total with the `b537_t28` relabel):
eval: 3 merges (vehicles entering at the top edge split into 2 tracks: 3+4, 7+9, 17+18), 4 deleted tracks
(5, 10, 11, 13: not vehicles); eval2: 1 merge (77+80), 43 deleted tracks (54 boxes: pipes, tent, blobs, road
furniture, and the cases below). Checked before applying: no duplicate lines, no unknown ids, no id used twice,
merged tracks share no frame. Final GT: eval 417 boxes / 12 tracks (all 0-200 m); eval2 2,005 boxes
(253 / 495 / 1,257 at 0-200 / 200-400 / > 400 m), 74 tracks (24 / 9 / 41), 7 ignore regions.
Remaining flags: eval T3, T15 size jump (cropped first box at the frame edge, real vehicles); eval2 15 short
tracks, 14 of them > 400 m (not reported) and T95 (0-200 m, 2 boxes at the end of the clip).

**Known limitation — parked trucks in the eval2 yard.** Tracks 40, 62, 75, 79, 96, 97, 105 are parked trucks /
trailers in the yard that were labelled only on some frames (the auto-labelers fired intermittently). They were
**deleted rather than completed**: completing them would mean hand-drawing boxes on frames where neither
labeler fired, on objects where the vehicle / standalone-trailer distinction is unclear. Consequence: detector
predictions on these trucks count as false positives (precision and FA/min at 0-200 / 200-400 m are
pessimistic for eval2). Alternative not taken: mark them as `ignore` regions on every frame (would need a new
Label Studio pass, which we avoid during training-free CPU work; can be done later through `relabel` fixes
only for frames where a box exists).

**200-400 m coverage.** Only eval2 has 200-400 m GT (495 boxes, 9 tracks by first appearance), so
time to first detection at 200-400 m rests on 9 tracks; reported with that caveat.

## 2026-12-03 — The single evaluation run

**What.** At commit `8a05ac7` (clean tree), `weights/vehicle_tiny.pt` (md5 `1c97047f80e7bbc51b5d78bc9b564cb8`,
477,427 params) was run once on eval and eval2 with `configs/inference.yaml` unchanged (conf 0.16):
`predict.py --allow-eval` -> `eval_metrics.py` -> `report_results.py` (`docs/results.md`, `docs/results.json`).
Inference ~205 ms per 4K frame on the RTX 4060 Laptop (full-frame pass + 8 tiles, incl. JPEG decode and merge).
Nothing (model, threshold, tiling, merge, GT) was changed after seeing the numbers.

**Secondary run.** `runs/baseline_auto/weights/best.pt` with the same inference at its own val threshold (0.45),
reported as "effect of label review on eval", explicitly not used for any decision. It scores higher than the
shipped model on eval (pooled 0-400 m detection rate 0.42 vs 0.25 at IoU 0.5), while on val B the two were on par:
the label review did not transfer into a better detector; the shipped choice stays as fixed beforehand.

**Figures rule.** Per clip, frames round(k * (N - 1) / 6) for k = 1, 3, 5 (eval 25 / 76 / 127, eval2 10 / 30 / 49),
fixed before rendering. They happen to contain near and far vehicles, misses and false positives.
**Demo.** eval2 full 12 s (59.94 fps) and eval first 15 s (30 fps), every native frame through the frozen
inference, 1280 px wide, H.264 CRF 28 (2.8 + 5.0 MB).

## 2026-12-03 — Reporting additions after the eval run (no logic change)

`docs/results.md` now also shows FP/frame and TTFD over **entering** tracks only (first GT box after frame 0),
next to the original TTFD. Tracks visible in frame 0 are left-censored (their real first appearance is before
the clip), which biases TTFD towards 0. Caveat added that FPs are banded by predicted size, so small FPs on the
nadir eval clip land in the 200-400 m row. Matching, banding, threshold and all pre-existing columns are
unchanged (checked: old columns of `metrics.csv` identical before/after; copies `metrics_before_report_additions.csv`).

## 2026-12-03 — Eval GT and eval predictions committed (reproducibility)

**What.** `.gitignore` exceptions so that the eval metrics can be recomputed from the repo alone, without a GPU,
frames or videos: `data/labels/gt/` and `data/labels/gt_ignore/` (eval GT, tracks, applied fixes),
`data/labels/ls/eval_export.json` (2.2 MB, Label Studio export; contains no names or emails, annotator id only),
`data/frames/manifest.csv` (frame sizes / fps used by the metrics), `runs/eval/*/*.csv|json` (saved predictions
with score >= 0.01, metrics) and `runs/eval_commit.txt`. About 4 MB in total.
Checked in a clean copy of tracked + newly unignored files: `eval_metrics.py` (both models) and
`report_results.py` reproduce `metrics.csv`, `docs/results.md` and `docs/results.json` byte-for-byte.

## 2026-12-04 — Shipped weights keep Ultralytics metadata

**What.** `weights/vehicle_tiny.pt` is left byte-identical to `runs/clean/weights/best.pt`, although Ultralytics
stored training metadata in it: `train_args.project` and `git.root` hold the local project path
(`D:\The_Fourth_law_Test_ML`) and `git.origin` the repository URL.

**Why.** Stripping it would change the md5 recorded as provenance of the single eval run (`docs/results.md`);
the metadata contains no credentials, only the project folder and the public repo URL.

**Alternative not taken.** Strip `train_args` / `git`, re-record the md5 and log the change.
`C:\pagefile.sys` in the "Second interruption" entry above is a system file path and stays as is.
