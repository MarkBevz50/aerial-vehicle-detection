"""Figures of GT vs predictions on the eval clips (from saved predictions; no inference here).

Frame rule (fixed before looking at results): per clip, frame indices round(k * (N - 1) / 6) for k = 1, 3, 5
(evenly spaced, avoiding the first and last frame). GT green, predictions (score >= conf of
configs/inference.yaml) red with score, ignore regions grey. Title: TP / FP / FN at IoU 0.5 (eval_metrics rules,
all bands). Images are downscaled to at most --max-width px.

Output: docs/figures/eval/<clip>_<frame>.jpg

Usage:
    python scripts/eval_figures.py
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics as em  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds-dir", type=Path, default=Path("runs") / "eval" / "shipped")
    ap.add_argument("--clips", nargs="+", default=["eval", "eval2"])
    ap.add_argument("--config", type=Path, default=Path("configs") / "inference.yaml")
    ap.add_argument("--labels-root", type=Path, default=Path("data") / "labels")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument("--out-dir", type=Path, default=Path("docs") / "figures" / "eval")
    args = ap.parse_args()

    conf = yaml.safe_load(args.config.read_text(encoding="utf-8"))["conf"]
    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    man = pd.read_csv(args.manifest, dtype={"clip": str})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xy = ["x1", "y1", "x2", "y2"]
    for clip in args.clips:
        c = em.load_clip(clip, roles[clip], args, man)
        p = em.match(c, 0.5)
        frames = c["frames"].reset_index(drop=True)
        n = len(frames)
        for k in (1, 3, 5):
            fr = frames.iloc[round(k * (n - 1) / 6)]
            f = int(fr["frame_idx"])
            img = cv2.imread(str(fr["path"]))
            s = args.max_width / img.shape[1] if img.shape[1] > args.max_width else 1.0
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            gt = c["gt"][c["gt"]["frame_idx"] == f]
            ig = c["ign"][c["ign"]["frame_idx"] == f]
            pf = p[(p["frame_idx"] == f) & (p["conf"] >= conf)]
            for r in ig[xy].to_numpy() * s:
                cv2.rectangle(img, tuple(r[:2].astype(int)), tuple(r[2:].astype(int)), (160, 160, 160), 2)
            for r in gt[xy].to_numpy() * s:
                cv2.rectangle(img, tuple(r[:2].astype(int) - 2), tuple(r[2:].astype(int) + 2), (0, 220, 0), 2)
            for r, sc in zip(pf[xy].to_numpy() * s, pf["conf"]):
                cv2.rectangle(img, tuple(r[:2].astype(int)), tuple(r[2:].astype(int)), (0, 0, 255), 1)
                cv2.putText(img, f"{sc:.2f}", (int(r[0]), int(r[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 0, 255), 1, cv2.LINE_AA)
            tp = int((pf["gt_row"] >= 0).sum())
            fp = int(((pf["gt_row"] < 0) & ~pf["ignored"]).sum())
            near = int((gt["band"] == "0-200").sum())
            title = (f"{clip} frame {f}  GT {len(gt)} (0-200 m: {near})  pred {len(pf)}  TP {tp}  FP {fp}  "
                     f"FN {len(gt) - tp}   [IoU 0.5, conf {conf}; all bands]")
            bar = np.zeros((34, img.shape[1], 3), np.uint8)
            cv2.putText(bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            out = args.out_dir / f"{clip}_{f:03d}.jpg"
            cv2.imwrite(str(out), np.vstack([bar, img]), [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"{out}: {title}")


if __name__ == "__main__":
    main()
