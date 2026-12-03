# Tiny vehicle detector for drone video, evaluated by range band

A 1-class `vehicle` detector with **477,427 parameters**, trained from scratch on auto-labelled and reviewed
frames of 4 Pexels drone clips. It is evaluated on 2 held-out clips at 0-200 m and 200-400 m.
**Repo map:** `scripts/` holds the pipeline, one script per step. `src/` holds the distance model and tiling,
`configs/` the clips, model and frozen inference settings. The shipped weights are `weights/vehicle_tiny.pt`.
`docs/` has the decision log, results, label edits, figures and demo. Python 3.12 on Windows; Label Studio
runs in a separate env (`requirements-labelstudio.txt`). Time spent: **<X> h** hands-on.

```bash
pip install -r requirements.txt && python scripts/extract_frames.py                              # frames, 5 fps
python scripts/autolabel.py && python scripts/merge_labels.py && python scripts/track_labels.py  # auto-labels + tracks
python scripts/apply_review.py && python scripts/build_dataset.py --labels clean                 # review in docs/label_review/
python scripts/train.py --data datasets/clean/data.yaml --name clean --epochs 75 --batch 4 --workers 0
python scripts/predict.py --allow-eval --clips eval eval2 --out-dir runs/eval/shipped && python scripts/eval_metrics.py --preds-dir runs/eval/shipped --clips eval eval2 && python scripts/report_results.py
```

Recompute the reported metrics from committed files only, with no GPU, frames or videos needed. The eval GT is
in `data/labels/gt*/`, the Label Studio export in `data/labels/ls/eval_export.json` and the saved predictions
in `runs/eval/`:

```bash
python scripts/eval_metrics.py --preds-dir runs/eval/shipped --clips eval eval2 && python scripts/report_results.py
```

## Data

| clip | Pexels ID | role | resolution | frames (5 fps) |
|---|---|---|---|---|
| A / C / D | 8968356 / 8457857 / 3405804 | train | 1920x1080 / 4K / 4K | 97 / 85 / 123 |
| B | 5382494 | **val** | 3840x2160 | 157 |
| eval | 32179597 | eval | 2160x3840 (portrait) | 153 |
| eval2 | 39626813, 0-12 s | eval (rule 4) | 3840x2160 | 60 |

- **eval2.** `eval` is a low near-nadir shot. A COCO coverage check found all its vehicles at 0-200 m, so
  eval2, a highway clip, was added for rule 4. It was chosen only for its range coverage, before any detector
  existed.
- **Val moved from D to B.** Val picks the checkpoint and the threshold, so it must cover both bands. The
  coverage check found 583 / 12 boxes at 0-200 / 200-400 m on D, against 61 / 91 on B. The split is by clip.
- **Distance.** `d = L_car·f_px / L_px`, with `f_px = (max(W,H)/2) / tan(FOV_long/2)`, `L_car` = 4.5 m and
  `L_px` = the box's longer side ([src/geometry.py](src/geometry.py)). `FOV_long` = 72°, because DJI's "84°"
  is diagonal and 2·atan(tan 42°·4/5) ≈ 72°. Using the long side also handles the portrait clip. Assumptions:
  - Every vehicle is car-size.
  - No tilt correction. A car seen end-on is foreshortened, so its distance is overestimated: about 1.3x at a
    30° depression angle, 1.5x at 20°, and up to 2.5x at grazing angles. The 200-400 m band therefore holds
    some nearer cars, and its numbers are likely optimistic.
  - Side-on cars at a low angle are the least reliable case.
- **Class.** `vehicle` = car, van, truck, bus or auto-rickshaw. Motorcycles and bicycles are not vehicles,
  because the 4.5 m model would place them at about twice their true distance. A trailer attached to a
  tractor is part of the truck; a standalone trailer or a cone is not a vehicle.

## Labels

**Auto-labelling.** Two independent labelers, COCO yolo11x (car/bus/truck) and open-vocabulary OWLv2, run
with the same code on every clip: a full-frame pass plus 1280 px tiles with 0.2 overlap, merged by greedy NMS
on intersection-over-smaller-box (IoS) > 0.5. A fixed policy, tuned on pilot frames of A-D only, combines them:
- boxes both models agree on (IoU ≥ 0.3) are accepted;
- single-model boxes with a high score (yolo ≥ 0.4, OWL ≥ 0.30) are accepted and queued for review;
- single-model boxes with a mid score are queued on val and eval and dropped on train.

Flags (`far`, `aspect`, `size_row`, `overlap`) raise review priority.

**Review at track level.** Box-by-box review would have cost more than the 8 h budget. Boxes are tracked
instead (BoT-SORT with camera-motion compensation and 3x buffered IoU, tuned on A-D), and each track gets one
accept/reject decision on contact sheets. Rejected tracks are dropped, and gaps of ≤ 2 frames are interpolated.
- **B (val)** was reviewed in full: **232 of 326 tracks (71%) were junk**.
- **D:** only HIGH-priority tracks were reviewed (142 of 172 rejected).
- **A and C:** not reviewed (time).

Two checks protect the reject lists. Handwritten reject ids were cross-checked against the sheet index, which
caught one transcription error. A re-check sheet of the longest rejected tracks found no parked cars, but did
find mixed tracks on D, where real cars switch IDs with motorcycles. Those tracks stay rejected, which costs
some true train positives.

**Eval GT** was reviewed box by box in Label Studio:
- Pre-annotations came from the same policy, never from our detector (rule 1). Mid-score boxes arrived with a
  `check` label that had to be resolved.
- An `ignore` label marks ambiguous regions (7, all in eval2).
- GT tracks were then reviewed on sheets. 52 fixes (track deletions, merges of tracks split at the frame edge,
  1 relabel) live in [docs/label_review/eval_gt_fixes.csv](docs/label_review/eval_gt_fixes.csv).
- Partially labelled parked trucks in the eval2 yard were deleted, so detections on them count as FP.

Edit counts come from one-to-one IoU matching of the auto snapshot against the reviewed labels, per frame;
`fixed` means matched with IoU < 0.95. Per-band numbers are in [docs/label_edits.md](docs/label_edits.md).

| clip | auto | reviewed | unchanged | fixed | removed | added |
|---|---|---|---|---|---|---|
| A + C (train) | 5,690 | 5,861 | 5,690 | 0 | 0 | 171 |
| D (train) | 6,551 | 4,550 | 4,246 | 1 | 2,304 | 303 |
| B (val) | 2,174 | 1,828 | 1,632 | 0 | 542 | 196 |
| eval + eval2 | 2,990 | 2,422 | 2,171 | 97 | 720 | 154 |

## Training

**Model** ([configs/tiny_p2p4.yaml](configs/tiny_p2p4.yaml)), compared with stock yolo11n (2,590,035 params at
nc=1):
- Depth and width are the same (0.50 / 0.25), but max channels drop from 1024 to 256.
- The P5 stage and the C2PSA attention block are removed.
- The neck adds **P2**, and the heads sit on **P2 / P3 / P4** (strides 4 / 8 / 16).
- One class.

The result is **477,427 params**. The stride-4 head keeps 10-20 px vehicles resolvable, while P5 would only
help large objects, which do not occur here. No pretrained checkpoint matches this graph, so it is trained
from scratch.

**Recipe.** Training uses 1280 px tiles at native resolution, the same grid as labelling and inference. Clean
train has 1,684 tiles and 17,528 boxes; val B has 751 tiles. Settings: imgsz 1280, flipud 0.5, Ultralytics
defaults otherwise, 75 epochs (the last 10 without mosaic), batch 4, workers 0, seed 0. Batch and workers are
set by 8 GB of VRAM and the Windows commit limit. The epoch count is set by an overnight budget, not tuned.
The checkpoint is the epoch with the best val mAP@0.5 on B.

**Two runs, identical recipe:** one on labels before review (`baseline_auto`), one after (`clean`). The clean
run was interrupted twice (a power outage after epoch 35, RAM exhaustion after epoch 40) and resumed from
`last.pt`, so it is not bit-for-bit reproducible.

**Shipped model:** clean `best.pt` (epoch 19) → `weights/vehicle_tiny.pt`, fixed before any eval run.
Threshold **conf 0.16** = argmax F1 over 0-400 m at IoU 0.5 on val B. All inference settings are frozen in
[configs/inference.yaml](configs/inference.yaml). Inference takes about 205 ms per 4K frame on an RTX 4060
Laptop (full frame + 8 tiles).

## Eval setup

- **GT:** eval has 417 boxes in 12 tracks, all at 0-200 m. eval2 has 253 boxes at 0-200 m (24 tracks), 495 at
  200-400 m (9 tracks) and 1,257 beyond 400 m.
- **Matching:**
  - Greedy by score, one-to-one, against all GT including > 400 m, at IoU 0.5 (primary) and 0.3.
  - TP and FN are banded by the GT box. FP are unmatched predictions, banded by their own size; a match to a
    > 400 m GT is not an FP.
  - An ignore region is never a miss, and unmatched predictions on it (IoU or IoS ≥ 0.5) are not FP.
- **Metrics:**
  - Detection rate = TP/(TP+FN); precision = TP/(TP+FP).
  - **False alarms/min = FP·60·fps/N_frames** (fps = 5). The task's FP/N_frames·60 is only right at 1 fps.
  - Time to first detection (TTFD) = median over GT tracks of (first matched frame − first GT frame)/fps. A
    track's band is that of its first box; never-detected tracks are counted separately.
  - mAP@0.5 over 0-400 m is a bonus.
- **One run** at commit `8a05ac7`; provenance, including the weights' md5, is in [docs/results.md](docs/results.md).

## Results

Shipped detector, eval + eval2 pooled, IoU 0.5, conf 0.16. Per-clip tables, IoU 0.3 and caveats are in
[docs/results.md](docs/results.md).

| band | GT boxes / tracks | detection rate | precision | false alarms/min | FP/frame | TTFD median, all / entering tracks | tracks never detected |
|---|---|---|---|---|---|---|---|
| 0-200 m | 670 / 36 | 0.251 | 0.205 | 915 | 3.05 | 0.2 s / 0.2 s | 17 of 36 |
| 200-400 m | 495 / 9 | 0.251 | 0.289 | 430 | 1.43 | 0.3 s / 0.6 s | 1 of 9 |

mAP@0.5 over 0-400 m is 0.133. At IoU 0.3 the 0-200 m detection rate is 0.370; on eval alone it rises from
0.28 to 0.45, so many near cars are found but boxed loosely.

Caveats:
- TTFD for tracks visible in frame 0 is left-censored (biased towards 0). "Entering" uses only tracks that
  appear later, which at 200-400 m is 4 tracks.
- On the nadir clip, small FPs such as manholes have the size of a 200-400 m car and land in that band.

<p><img src="docs/figures/eval/eval2_010.jpg" width="560"> <img src="docs/figures/eval/eval_025.jpg" width="250"></p>

*GT green, predictions red with score, ignore grey. Frames are evenly spaced, not picked by result. Demo
videos: [docs/demo/](docs/demo/).*

**Effect of label review, honestly:**
- **On val B** the two models are on par: 0-400 m F1 is 0.328 clean vs 0.333 baseline
  ([docs/val_results.md](docs/val_results.md)).
- **On eval the baseline trained on raw auto-labels is clearly better:** pooled 0-400 m detection rate 0.42 vs
  0.25, and 0.75 vs 0.28 at 0-200 m on `eval`.
- Following rule 1, the shipped model was **not** switched; the baseline is reported as a secondary result only.
- Likely contributors: whole-track rejection on D removed 1,687 near-band train boxes, including true cars in
  mixed tracks, and the clean checkpoint (epoch 19) was picked on a noisy val curve.

**Near-band failure on val B is viewpoint, not merging.** Before the IoS merge, no raw prediction at any score
≥ 0.01 overlaps a near GT box by more than IoU 0.20. B's near vehicles are side-on parked cars seen at a low
angle; every near vehicle in train is seen from above.

## What next

1. Add low-oblique and side-on training footage like B; this is the largest error source on val.
2. Review D's mixed tracks box by box instead of rejecting whole tracks, add a motorcycle-vs-car check to the
   label policy, and review A and C.
3. Make checkpoint selection robust (more val data, or a smoothed val curve) instead of trusting one noisy
   best epoch.
4. Compute distance from the ground plane (camera tilt and height from the horizon or lane widths) instead of
   from box size.
5. Check whether truncated tile-edge boxes win the IoS merge; this may explain the IoU 0.3 / 0.5 gap.

**Deliberately not done:**
- No tuning of epochs, augmentations or tile size: one val clip is too noisy to tune more than a threshold.
- No pretrained backbone, because none matches the P2-P4 graph.
- No hand-completion of the eval2 yard trucks, which would mean drawing boxes where neither labeler fired.
- No detector-assisted eval GT and no model switch after eval (rule 1).
- A and C were left unreviewed because of the time budget.

**AI use.** Claude Code wrote most of the scripts, ran them, proposed options with trade-offs, and
cross-checked consistency: reject ids against sheet indices, GT fixes against track ids, and frozen settings
before the eval run. I made the decisions (class definition, label policy, track-level review, val split,
threshold rule, single-eval protocol, shipped model) and did all visual review myself. Details are in
[docs/ai_usage.md](docs/ai_usage.md) and [docs/decisions.md](docs/decisions.md).
