"""Sanity check of a trained detector on dataset tiles (train/val only, never eval clips).

Runs the model on the val tiles and on a random subset of train tiles, matches predictions to the tile GT
(greedy in confidence order, one-to-one), and reports precision / recall per range band at the conf that
maximises overall F1, at IoU 0.5 and 0.3.
    recall band    = band of the GT box (from its size in the full frame, src/geometry.py)
    precision band = band of the predicted box (FP are assigned by predicted size)
Also draws the GT boxes on a few random train and val tiles for a label-alignment check.

Outputs: <run>/check/metrics.csv, <run>/check/gt_{train,val}_*.jpg

Usage:
    python scripts/check_detector.py --run runs/baseline_auto --data datasets/auto
"""
import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import distance_m, range_band  # noqa: E402

BANDS = ["0-200", "200-400", ">400"]


def load_gt(lbl: Path, tw: int, th: int) -> np.ndarray:
    rows = [ln.split() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32)
    a = np.array(rows, np.float32)[:, 1:]
    cx, cy, w, h = a[:, 0] * tw, a[:, 1] * th, a[:, 2] * tw, a[:, 3] * th
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)


def bands_of(boxes: np.ndarray, W: int, H: int) -> list[str]:
    return [range_band(distance_m(b[2] - b[0], b[3] - b[1], W, H)) for b in boxes]


def evaluate(records: list[dict], iou_thr: float) -> pd.DataFrame:
    """records: per tile {gt, gt_band, pred, conf, pred_band}. Returns metrics per band at the F1-optimal conf."""
    preds, gts = [], {b: 0 for b in BANDS}
    for r in records:
        for b in r["gt_band"]:
            gts[b] += 1
        order = np.argsort(-r["conf"])
        used = set()
        iou = iou_matrix(r["pred"], r["gt"]) if len(r["pred"]) and len(r["gt"]) else None
        for i in order:
            j_best, best = -1, iou_thr
            if iou is not None:
                for j in np.argsort(-iou[i]):
                    if iou[i, j] < iou_thr:
                        break
                    if j not in used:
                        j_best, best = j, iou[i, j]
                        break
            if j_best >= 0:
                used.add(j_best)
            preds.append({"conf": float(r["conf"][i]), "tp": j_best >= 0, "pred_band": r["pred_band"][i],
                          "gt_band": r["gt_band"][j_best] if j_best >= 0 else None})
    p = pd.DataFrame(preds, columns=["conf", "tp", "pred_band", "gt_band"])
    n_gt = sum(gts.values())
    best_t, best_f1 = 0.0, -1.0
    for t in np.arange(0.01, 0.96, 0.01):
        s = p[p["conf"] >= t]
        tp = int(s["tp"].sum())
        prec, rec = tp / max(len(s), 1), tp / max(n_gt, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    s = p[p["conf"] >= best_t]
    rows = []
    for b in BANDS + ["all"]:
        sb = s if b == "all" else s[s["pred_band"] == b]
        tp_rec = int(s["tp"].sum()) if b == "all" else int((s["gt_band"] == b).sum())
        n = n_gt if b == "all" else gts[b]
        rows.append({"band": b, "conf": round(best_t, 2), "gt": n, "pred": len(sb),
                     "precision": round(sb["tp"].mean(), 3) if len(sb) else np.nan,
                     "recall": round(tp_rec / n, 3) if n else np.nan})
    return pd.DataFrame(rows)


def draw_gt(img_path: Path, lbl: Path, out: Path) -> int:
    img = cv2.imread(str(img_path))
    gt = load_gt(lbl, img.shape[1], img.shape[0])
    for x1, y1, x2, y2 in gt.astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 1)
    cv2.putText(img, f"{img_path.stem}  GT={len(gt)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return len(gt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="dataset folder (datasets/<labels>)")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--n-train", type=int, default=150, help="random train tiles to evaluate")
    ap.add_argument("--n-draw", type=int, default=6, help="tiles per split with GT drawn")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--min-conf", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    man = pd.read_csv(args.manifest, dtype={"clip": str})
    wh = {Path(p).stem: (int(w), int(h)) for p, w, h in zip(man["path"], man["W"], man["H"])}
    model = YOLO(str(args.run / "weights" / args.weights))
    out = args.run / "check"
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for split in ("val", "train"):
        imgs = sorted((args.data / "images" / split).glob("*.jpg"))
        if split == "train":
            imgs = rng.sample(imgs, min(args.n_train, len(imgs)))
        for k, p in enumerate(rng.sample(imgs, args.n_draw)):
            draw_gt(p, args.data / "labels" / split / f"{p.stem}.txt", out / f"gt_{split}_{k}_{p.stem}.jpg")
        records = []
        for i in range(0, len(imgs), 16):
            chunk = imgs[i:i + 16]
            for p, r in zip(chunk, model.predict([str(c) for c in chunk], imgsz=args.imgsz, conf=args.min_conf,
                                                 max_det=1000, verbose=False)):
                th, tw = r.orig_shape
                W, H = wh[p.stem.rsplit("_t", 1)[0]]
                gt = load_gt(args.data / "labels" / split / f"{p.stem}.txt", tw, th)
                pred = r.boxes.xyxy.cpu().numpy()
                records.append({"gt": gt, "gt_band": bands_of(gt, W, H), "pred": pred,
                                "conf": r.boxes.conf.cpu().numpy(), "pred_band": bands_of(pred, W, H)})
        for thr in (0.5, 0.3):
            m = evaluate(records, thr)
            m.insert(0, "iou", thr)
            m.insert(0, "split", f"{split} ({len(imgs)} tiles)")
            results.append(m)

    df = pd.concat(results, ignore_index=True)
    df.to_csv(out / "metrics.csv", index=False)
    print(df.to_string(index=False))
    print(f"-> {out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
