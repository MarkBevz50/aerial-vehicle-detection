# Validation results (clip B) — effect of label review

Generated from `runs/<run>/preds/metrics.csv` (`scripts/predict.py` + `scripts/eval_metrics.py`). Val only:
no eval clip was used for anything here.

Both checkpoints (`best.pt` = epoch with the best val mAP@0.5 during training) are evaluated on the same
**reviewed (clean) labels of B**, on full frames with the frozen tiled inference of `configs/inference.yaml`
(full frame + 1280 px tiles, overlap 0.2, IoS-NMS 0.5 merge). Each model at its own F1-optimal threshold
(argmax F1 over 0-400 m at IoU 0.5 on B): baseline 0.45, clean 0.16. AP is threshold-free.
Matching to all GT (incl. > 400 m) first; FP banded by predicted box size. 157 frames at 5 fps (31.4 s).

|   iou | band    | trained on                  |   conf |   gt |   tp |   fp |   precision |   recall |    f1 |    AP |   fa_per_min |
|------:|:--------|:----------------------------|-------:|-----:|-----:|-----:|------------:|---------:|------:|------:|-------------:|
|   0.5 | 0-200   | auto labels (baseline_auto) |   0.45 |  370 |   20 |   98 |       0.169 |    0.054 | 0.082 | 0.042 |          187 |
|   0.5 | 0-200   | reviewed labels (clean)     |   0.16 |  370 |   12 |  144 |       0.077 |    0.032 | 0.046 | 0.013 |          275 |
|   0.5 | 200-400 | auto labels (baseline_auto) |   0.45 |  730 |  228 |   42 |       0.844 |    0.312 | 0.456 | 0.389 |           80 |
|   0.5 | 200-400 | reviewed labels (clean)     |   0.16 |  730 |  240 |   42 |       0.851 |    0.329 | 0.474 | 0.36  |           80 |
|   0.5 | >400    | auto labels (baseline_auto) |   0.45 |  728 |   82 |   59 |       0.582 |    0.113 | 0.189 | 0.151 |          113 |
|   0.5 | >400    | reviewed labels (clean)     |   0.16 |  728 |  146 |  367 |       0.285 |    0.201 | 0.235 | 0.181 |          701 |
|   0.5 | 0-400   | auto labels (baseline_auto) |   0.45 | 1100 |  248 |  140 |       0.639 |    0.225 | 0.333 | 0.246 |          268 |
|   0.5 | 0-400   | reviewed labels (clean)     |   0.16 | 1100 |  252 |  186 |       0.575 |    0.229 | 0.328 | 0.217 |          355 |
|   0.3 | 0-200   | auto labels (baseline_auto) |   0.45 |  370 |   20 |   98 |       0.169 |    0.054 | 0.082 | 0.044 |          187 |
|   0.3 | 0-200   | reviewed labels (clean)     |   0.16 |  370 |   12 |  142 |       0.078 |    0.032 | 0.046 | 0.013 |          271 |
|   0.3 | 200-400 | auto labels (baseline_auto) |   0.45 |  730 |  228 |   42 |       0.844 |    0.312 | 0.456 | 0.408 |           80 |
|   0.3 | 200-400 | reviewed labels (clean)     |   0.16 |  730 |  242 |   42 |       0.852 |    0.332 | 0.477 | 0.37  |           80 |
|   0.3 | >400    | auto labels (baseline_auto) |   0.45 |  728 |   82 |   59 |       0.582 |    0.113 | 0.189 | 0.155 |          113 |
|   0.3 | >400    | reviewed labels (clean)     |   0.16 |  728 |  147 |  366 |       0.287 |    0.202 | 0.237 | 0.185 |          699 |
|   0.3 | 0-400   | auto labels (baseline_auto) |   0.45 | 1100 |  248 |  140 |       0.639 |    0.225 | 0.333 | 0.254 |          268 |
|   0.3 | 0-400   | reviewed labels (clean)     |   0.16 | 1100 |  254 |  184 |       0.58  |    0.231 | 0.33  | 0.222 |          352 |

## Training curves (val mAP@0.5 from Ultralytics, tiles)

Not comparable as is: baseline_auto was validated on the raw auto labels of B, clean on the reviewed labels.

|   epoch |   baseline_auto |   clean |
|--------:|----------------:|--------:|
|       1 |           0.001 |   0     |
|      10 |           0.092 |   0.027 |
|      19 |           0.06  |   0.148 |
|      20 |           0.077 |   0.114 |
|      30 |           0.105 |   0.102 |
|      40 |           0.092 |   0.096 |
|      50 |           0.144 |   0.122 |
|      60 |           0.115 |   0.113 |
|      70 |           0.109 |   0.094 |
|      75 |           0.109 |   0.084 |

| run | best epoch | val mAP@0.5 at best | last epoch (75) |
|---|---|---|---|
| baseline_auto | 50 | 0.144 | 0.109 |
| clean | 19 | 0.148 | 0.084 |
