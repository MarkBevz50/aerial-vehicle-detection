"""Val-only diagnostic: are near (0-200 m) vehicles on B missed by the model or removed by the tile merge?

For a few B frames: (a) raw predictions of every region (full-frame pass + tiles) before the IoS-NMS merge,
(b) after the merge, (c) GT. Both prediction panels at the frozen operating conf (configs/inference.yaml).
Prints, per near GT box, the best IoU / score among raw and merged predictions (any score >= min_conf).
Also a sheet of random near-band GT crops from train clips (A, C, D) vs val B, same scale rule.
Never runs on eval clips.

Outputs: <out-dir>/frame_<frame>.jpg (zoom on the near GT, 3 panels), <out-dir>/overview_<frame>.jpg,
         <out-dir>/near_crops_train_vs_B.jpg, <out-dir>/near_boxes.csv

Usage:
    python scripts/check_near.py --frames 0 5 10 14
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_metrics import box_iou  # noqa: E402
from src.tiling import nms_ios, tile_grid  # noqa: E402

GREEN, RED, CYAN, YELLOW = (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)


def raw_regions(model, img, cfg):
    """Per region: (origin, xyxy in frame coords, scores, is_full_frame). Same calls as predict.detect_frame."""
    h, w = img.shape[:2]
    regions = ([(0, 0, w, h)] if cfg["full_frame_pass"] else []) + tile_grid(w, h, cfg["tile"], cfg["overlap"])
    res = model.predict([img[y1:y2, x1:x2] for x1, y1, x2, y2 in regions], imgsz=cfg["imgsz"], conf=cfg["min_conf"],
                        iou=cfg["model_nms_iou"], max_det=cfg["max_det"], verbose=False)
    b, s, full = [], [], []
    for k, ((ox, oy, _, _), r) in enumerate(zip(regions, res)):
        b.append(r.boxes.xyxy.cpu().numpy() + np.array([ox, oy, ox, oy], np.float32))
        s.append(r.boxes.conf.cpu().numpy())
        full.append(np.full(len(r.boxes), k == 0 and cfg["full_frame_pass"]))
    b, s, full = np.concatenate(b), np.concatenate(s), np.concatenate(full)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    idx = np.flatnonzero((b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1))
    keep = idx[nms_ios(b[idx], s[idx], cfg["merge_ios"])]
    return b, s, full, keep


def draw(img, boxes, colors, th=2):
    for (x1, y1, x2, y2), c in zip(boxes.astype(int), colors):
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
    return img


def label(img, text):
    cv2.putText(img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="B")
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 5, 10, 14])
    ap.add_argument("--config", type=Path, default=Path("configs") / "inference.yaml")
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--train-clips", nargs="+", default=["A", "C", "D"])
    ap.add_argument("--n-crops", type=int, default=3)
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--out-dir", type=Path, default=Path("runs") / "clean" / "preds" / "check_near")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    if "eval" in {roles[c] for c in [args.clip] + args.train_clips}:
        raise SystemExit("ERROR: eval clips are not allowed here (hard rule 1)")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    conf = cfg["conf"]
    model = YOLO(str(args.weights or cfg["weights"]))
    man = pd.read_csv(args.manifest, dtype={"clip": str})
    gt_all = pd.read_csv(Path("data") / "labels" / "clean" / f"{args.clip}.csv")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xy = ["x1", "y1", "x2", "y2"]
    rows = []
    for f in args.frames:
        fr = man[(man["clip"] == args.clip) & (man["frame_idx"] == f)].iloc[0]
        img = cv2.imread(str(fr["path"]))
        b, s, full, keep = raw_regions(model, img, cfg)
        gt = gt_all[gt_all["frame_idx"] == f]
        g = gt[xy].to_numpy(float)
        near = (gt["band"] == "0-200").to_numpy()
        iou_raw = box_iou(g, b)[0] if len(b) else np.zeros((len(g), 0))
        iou_m = iou_raw[:, keep]
        for i in np.flatnonzero(near):
            jr = int(np.argmax(iou_raw[i])) if len(b) else -1
            jm = int(np.argmax(iou_m[i])) if len(keep) else -1
            ov = iou_raw[i] > 0.1
            rows.append({"frame_idx": f, "track_id": int(gt["track_id"].iloc[i]), "dist_m": gt["dist_m"].iloc[i],
                         "w": round(g[i, 2] - g[i, 0]), "h": round(g[i, 3] - g[i, 1]),
                         "raw_best_iou": round(float(iou_raw[i, jr]), 2) if jr >= 0 else 0,
                         "raw_best_iou_score": round(float(s[jr]), 3) if jr >= 0 else 0,
                         "raw_best_from_full_frame": bool(full[jr]) if jr >= 0 else False,
                         "raw_max_score_iou>0.1": round(float(s[ov].max()), 3) if ov.any() else 0,
                         "merged_best_iou": round(float(iou_m[i, jm]), 2) if jm >= 0 else 0,
                         "merged_best_iou_score": round(float(s[keep][jm]), 3) if jm >= 0 else 0})
        sel = s >= conf
        km = keep[s[keep] >= conf]
        pa = draw(img.copy(), b[sel], [YELLOW if x else CYAN for x in full[sel]])
        pb = draw(img.copy(), b[km], [RED] * len(km))
        pc = draw(img.copy(), g, [GREEN if n else (0, 140, 0) for n in near])
        titles = [f"(a) raw before merge, conf>={conf} (cyan tiles / yellow full-frame): {int(sel.sum())}",
                  f"(b) after IoS-NMS merge, conf>={conf}: {len(km)}",
                  f"(c) GT (bright = 0-200 m): {len(g)}"]
        # zoom on the near GT boxes
        if near.any():
            n = g[near]
            x1, y1 = max(int(n[:, 0].min()) - 250, 0), max(int(n[:, 1].min()) - 250, 0)
            x2, y2 = min(int(n[:, 2].max()) + 250, img.shape[1]), min(int(n[:, 3].max()) + 250, img.shape[0])
            panels = []
            for p, t in zip((pa, pb, pc), titles):
                z = p[y1:y2, x1:x2]
                z = cv2.resize(z, None, fx=640 / z.shape[1], fy=640 / z.shape[1])
                panels.append(label(z, t.split(":")[0][:40]))
            hh = max(z.shape[0] for z in panels)
            panels = [np.pad(z, ((0, hh - z.shape[0]), (0, 6), (0, 0))) for z in panels]
            cv2.imwrite(str(args.out_dir / f"frame_{fr['path'][-11:-4]}.jpg"), np.hstack(panels),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        ov = [label(cv2.resize(p, (1280, 720)), t) for p, t in zip((pa, pb, pc), titles)]
        cv2.imwrite(str(args.out_dir / f"overview_{fr['path'][-11:-4]}.jpg"), np.vstack(ov),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "near_boxes.csv", index=False)
    print(df.to_string(index=False))

    # near crops: train clips vs B, crop = box with 1.5x context, shown at native pixels (padded to 256)
    rng = random.Random(args.seed)
    def crops(clips):  # noqa: E306
        out = []
        for c in clips:
            d = pd.read_csv(Path("data") / "labels" / "clean" / f"{c}.csv")
            d = d[d["band"] == "0-200"]
            out += [(c, r) for r in d.itertuples()]
        return rng.sample(out, args.n_crops)
    paths = {Path(p).stem: p for p in man["path"]}
    tiles = []
    for group in (crops(args.train_clips), crops([args.clip])):
        row = []
        for c, r in group:
            img = cv2.imread(str(paths[r.frame]))
            cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
            half = max(r.x2 - r.x1, r.y2 - r.y1) * 1.5
            x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
            x2, y2 = int(min(cx + half, img.shape[1])), int(min(cy + half, img.shape[0]))
            z = img[y1:y2, x1:x2].copy()
            cv2.rectangle(z, (int(r.x1 - x1), int(r.y1 - y1)), (int(r.x2 - x1), int(r.y2 - y1)), GREEN, 1)
            z = cv2.resize(z, (256, 256 * z.shape[0] // max(z.shape[1], 1)))[:256]
            z = np.pad(z, ((0, 256 - z.shape[0]), (0, 4), (0, 0)))
            cv2.putText(z, f"{r.frame} {r.x2 - r.x1:.0f}x{r.y2 - r.y1:.0f}px {r.dist_m:.0f}m", (4, 248),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            row.append(z)
        tiles.append(np.hstack(row))
    sheet = np.vstack([np.pad(t, ((0, 4), (0, 0), (0, 0))) for t in tiles])
    cv2.imwrite(str(args.out_dir / "near_crops_train_vs_B.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"-> {args.out_dir}  (top row: {'/'.join(args.train_clips)}, bottom row: {args.clip})")


if __name__ == "__main__":
    main()
