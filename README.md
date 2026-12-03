# Tiny vehicle detector for drone video, evaluated by range band

A 1-class `vehicle` detector with **477,427 parameters**, trained from scratch on auto-labelled and reviewed
frames of 4 Pexels drone clips. It is evaluated on 2 held-out clips at 0-200 m and 200-400 m.
**Repo map:** `scripts/` pipeline, `src/` distance and tiling, `configs/` clips / model / frozen inference,
`weights/vehicle_tiny.pt`, `docs/` decisions, results, figures, demo. Python 3.12, Windows. Time spent: ~10 h of hands-on work (over the 8 h guideline — a power outage and a RAM crash interrupted training, and the training runs were long; unattended training time is not counted).

```bash
pip install -r requirements.txt && python scripts/extract_frames.py
python scripts/autolabel.py && python scripts/merge_labels.py && python scripts/track_labels.py
python scripts/apply_review.py && python scripts/build_dataset.py --labels clean
python scripts/train.py --data datasets/clean/data.yaml --name clean --epochs 75 --batch 4 --workers 0
python scripts/predict.py --allow-eval --clips eval eval2 --out-dir runs/eval/shipped && python scripts/eval_metrics.py --preds-dir runs/eval/shipped --clips eval eval2 && python scripts/report_results.py
# GPU-free: recompute the metrics from the committed eval GT and saved predictions only
python scripts/eval_metrics.py --preds-dir runs/eval/shipped --clips eval eval2 && python scripts/report_results.py
```

## Data

Train A, C, D; val B; eval `eval` + `eval2` (Pexels IDs, files, trims: [configs/clips.yaml](configs/clips.yaml)),
frames at 5 fps, native resolution (1080p to 4K; `eval` is 2160x3840 portrait).

- **eval2** (highway) was added for rule 4: a COCO coverage check found all vehicles of the near-nadir `eval`
  at 0-200 m. Chosen only for range coverage, before any detector existed.
- **Val moved from D to B.** Val picks checkpoint and threshold, so it must cover both bands: the coverage
  check found 583 / 12 boxes at 0-200 / 200-400 m on D vs 61 / 91 on B. Split by clip.
- **Distance.** `d = L_car·f_px / L_px`, `f_px = (max(W,H)/2) / tan(36°)` (72° long-side FOV; DJI's "84°" is
  diagonal), `L_car` = 4.5 m, `L_px` = longer box side. Car-size vehicles, no tilt correction: end-on cars are
  overestimated 1.3-1.5x at 20-30°, up to 2.5x at grazing angles; side-on cars at a low angle are least reliable
  ([docs/notes.pdf](docs/notes.pdf)).
- **Class.** `vehicle` = car, van, truck, bus, auto-rickshaw; not motorcycles/bicycles (~2x distance error),
  standalone trailers or cones; a trailer on a tractor is part of the truck.

## Labels

**Auto-labelling.** COCO yolo11x and OWLv2 on full frame + 1280 px tiles, merged by NMS on
intersection-over-smaller-box (IoS) > 0.5. Fixed policy (tuned on A-D pilot frames): agreed boxes (IoU ≥ 0.3)
accepted; single-model high-score (yolo ≥ 0.4, OWL ≥ 0.30) accepted and queued; mid-score queued on val/eval,
dropped on train; flags (`far`, `aspect`, `size_row`, `overlap`) raise priority.

**Review at track level** (box-level would exceed the 8 h budget): BoT-SORT tracks (camera-motion compensation,
3x buffered IoU), one accept/reject per track on contact sheets, gaps ≤ 2 frames interpolated. **B (val) was reviewed in full: 232 of 326 tracks (71%) were junk.**
D: HIGH-priority tracks only (142 of 172 rejected). A and C: not reviewed (time). Reject ids were cross-checked
against the sheet index (caught one typo); a re-check of the longest rejected tracks found no parked cars but
mixed car/motorcycle tracks on D, kept rejected (costs some true train positives).

**Eval GT:** box-level review in Label Studio, pre-annotated by the policy, never by our detector (rule 1);
mid-score boxes as `check` to resolve; `ignore` for ambiguous regions (7, eval2). A GT-track review added 52 fixes
([docs/label_review/eval_gt_fixes.csv](docs/label_review/eval_gt_fixes.csv)); partially labelled parked trucks
in the eval2 yard were deleted, so detections on them count as FP.

Edit counts: per-frame one-to-one IoU matching, auto snapshot vs reviewed; `fixed` = IoU < 0.95
(per band: [docs/label_edits.md](docs/label_edits.md)).

| clip | auto | reviewed | unchanged | fixed | removed | added |
|---|---|---|---|---|---|---|
| A + C (train) | 5,690 | 5,861 | 5,690 | 0 | 0 | 171 |
| D (train) | 6,551 | 4,550 | 4,246 | 1 | 2,304 | 303 |
| B (val) | 2,174 | 1,828 | 1,632 | 0 | 542 | 196 |
| eval + eval2 | 2,990 | 2,422 | 2,171 | 97 | 720 | 154 |

## Training

**Model** ([configs/tiny_p2p4.yaml](configs/tiny_p2p4.yaml)) vs stock yolo11n (2,590,035 params at nc=1): same
depth/width (0.50 / 0.25), max channels 1024 → 256, P5 stage and C2PSA removed, neck extended to **P2**, heads on
**P2 / P3 / P4** (strides 4 / 8 / 16), one class → **477,427 params**. Stride 4 keeps 10-20 px vehicles resolvable; trained
from scratch (no matching checkpoint).

**Recipe.** Native-resolution 1280 px tiles (same grid as labelling and inference; clean train 1,684 tiles /
17,528 boxes), imgsz 1280, flipud 0.5, Ultralytics defaults otherwise, 75 epochs, batch 4, workers 0, seed 0.
Batch, workers and epochs are set by VRAM, RAM and an overnight budget, not tuned; checkpoint = best val mAP@0.5 on B.

**Two runs, identical recipe:** labels before review (`baseline_auto`) and after (`clean`); the clean run was
resumed from `last.pt` after a power outage (epoch 35) and a RAM crash (epoch 40), so not bit-for-bit reproducible.

**Shipped:** clean `best.pt` (epoch 19) → `weights/vehicle_tiny.pt`, fixed before any eval run; **conf 0.16** =
argmax F1 over 0-400 m at IoU 0.5 on val B; inference frozen in [configs/inference.yaml](configs/inference.yaml);
~205 ms per 4K frame on an RTX 4060 Laptop (full frame + 8 tiles).

## Eval setup

- **GT:** eval 417 boxes / 12 tracks, all 0-200 m; eval2 253 (24 tracks) at 0-200 m, 495 (9) at 200-400 m,
  1,257 beyond 400 m.
- **Matching:** greedy by score, one-to-one, against all GT including > 400 m, at IoU 0.5 (primary) and 0.3.
  TP / FN are banded by the GT box; FP (unmatched predictions) by their own size; a match to a > 400 m GT is
  not an FP. An ignore region is never a miss, and unmatched predictions on it (IoU or IoS ≥ 0.5) are not FP.
- **Metrics:** detection rate = TP/(TP+FN); precision = TP/(TP+FP); **false alarms/min = FP·60·fps/N_frames**
  (fps = 5; the task's FP/N_frames·60 is only right at 1 fps); time to first detection (TTFD) = median over GT
  tracks of (first matched frame − first GT frame)/fps, a track banded by its first box, never-detected tracks
  counted separately; mAP@0.5 over 0-400 m as a bonus.
- **One run** at commit `8a05ac7`; provenance, including the weights' md5, is in [docs/results.md](docs/results.md).

## Results

Shipped detector, eval + eval2 pooled, IoU 0.5, conf 0.16. Per-clip tables, IoU 0.3 and caveats are in
[docs/results.md](docs/results.md).

| band | GT boxes / tracks | det. rate | precision | FA/min | FP/frame | TTFD median (all / entering) | never detected |
|---|---|---|---|---|---|---|---|
| 0-200 m | 670 / 36 | 0.251 | 0.205 | 915 | 3.05 | 0.2 s / 0.2 s | 17 of 36 |
| 200-400 m | 495 / 9 | 0.251 | 0.289 | 430 | 1.43 | 0.3 s / 0.6 s | 1 of 9 |

mAP@0.5 over 0-400 m is 0.133. At IoU 0.3 the 0-200 m detection rate is 0.370; on eval alone it rises from
0.28 to 0.45, so many near cars are found but boxed loosely.

Caveats: TTFD of tracks visible in frame 0 is left-censored (biased to 0); "entering" = tracks appearing later
(4 at 200-400 m). On the nadir clip, small FPs (manholes) are 200-400 m car-sized and land in that band.

**Effect of label review, honestly:**

- **On val B** the two models are on par: 0-400 m F1 is 0.328 clean vs 0.333 baseline
  ([docs/val_results.md](docs/val_results.md)).
- **On eval the baseline trained on raw auto-labels is clearly better:** pooled 0-400 m detection rate 0.42 vs
  0.25, and 0.75 vs 0.28 at 0-200 m on `eval`.
- Per rule 1 the shipped model was **not** switched; the baseline is a secondary result only.
- Likely contributors: whole-track rejection on D removed 1,687 near-band train boxes, including true cars in
  mixed tracks, and the clean checkpoint (epoch 19) was picked on a noisy val curve.

<p><img src="docs/figures/eval/eval2_010.jpg" width="350"> <img src="docs/figures/eval/eval_025.jpg" width="155"></p>

*GT green, predictions red with score, ignore grey; evenly spaced frames, not picked by result. Demo:
[docs/demo/](docs/demo/).*

**Near-band failure on val B is viewpoint, not merging:** no raw pre-merge prediction (score ≥ 0.01) reaches
IoU 0.20 with a near GT box; B's near cars are side-on and parked at a low angle, train's are seen from above.

## What next

(1) Low-oblique / side-on training footage like B; (2) box-level review of D's mixed tracks, a motorcycle
check, review of A and C; (3) checkpoint selection on more val data or a smoothed curve; (4) distance from the
ground plane (camera tilt, height); (5) check whether truncated tile-edge boxes win the IoS merge (IoU 0.3 / 0.5 gap).

**Deliberately not done:**

- tuning epochs, augmentations, tile size: one val clip is too noisy;
- a pretrained backbone: none matches the P2-P4 graph;
- hand-completing the eval2 yard trucks: no labeler fired on those frames;
- detector-assisted eval GT, or switching models after eval: rule 1;
- reviewing A and C: time budget.

**AI use.** I used Claude for looking things up and to speed up development. All key decisions were mine. I worked in a spec-driven way: a local spec file with the task rules and my decisions, one step per prompt, every decision logged with its reasoning in [docs/decisions.md](docs/decisions.md). The full step-by-step record of how AI was used is in [docs/ai_usage.md](docs/ai_usage.md).

I got quite interested in the task, so I wrote down most of the maths and my reasoning in a short personal note: docs/notes.pdf — in case you'd like to read it.
