"""Run the tiny detector on full frames with the frozen tiled inference (configs/inference.yaml).

Same tiling and merge as the auto-labelling (scripts/autolabel.py, src/tiling.py):
    one full-frame pass + tiles of `tile` px with `overlap` (edge tiles shifted inward), each run at `imgsz`;
    boxes mapped back to frame coords, clipped, merged by class-agnostic greedy NMS with IoS > `merge_ios`.
All boxes with score >= `min_conf` are saved (the operating threshold `conf` is applied by
scripts/eval_metrics.py), so AP and threshold sweeps need only one inference pass.

Hard rule 1: eval clips are refused unless --allow-eval is given; run them only after every setting in
configs/inference.yaml is frozen on train/val.

Output: <out-dir>/<clip>.csv (clip, frame, frame_idx, x1, y1, x2, y2, conf) + <out-dir>/predict_meta.json

Usage:
    python scripts/predict.py --weights runs/clean/weights/best.pt --clips B --out-dir runs/clean/preds
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tiling import nms_ios, tile_grid  # noqa: E402


def detect_frame(model: YOLO, img_bgr: np.ndarray, cfg: dict, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Full frame + tiles -> merged (N,4) xyxy boxes and (N,) scores, sorted by score."""
    h, w = img_bgr.shape[:2]
    regions = ([(0, 0, w, h)] if cfg["full_frame_pass"] else []) + tile_grid(w, h, cfg["tile"], cfg["overlap"])
    all_b, all_s = [], []
    for i in range(0, len(regions), cfg["batch"]):
        part = regions[i:i + cfg["batch"]]
        res = model.predict([img_bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in part], imgsz=cfg["imgsz"],
                            conf=cfg["min_conf"], iou=cfg["model_nms_iou"], max_det=cfg["max_det"],
                            device=device, verbose=False)
        for (ox, oy, _, _), r in zip(part, res):
            if len(r.boxes):
                all_b.append(r.boxes.xyxy.cpu().numpy() + np.array([ox, oy, ox, oy], np.float32))
                all_s.append(r.boxes.conf.cpu().numpy())
    if not all_s:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    b, s = np.concatenate(all_b), np.concatenate(all_s)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    idx = np.flatnonzero((b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1))
    keep = idx[nms_ios(b[idx], s[idx], cfg["merge_ios"])]
    keep = keep[np.argsort(-s[keep])]
    return b[keep], s[keep]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs") / "inference.yaml")
    ap.add_argument("--weights", type=Path, default=None, help="default: `weights` from the config")
    ap.add_argument("--clips", nargs="+", default=["B"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--allow-eval", action="store_true", help="required to run on eval clips (hard rule 1)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    weights = args.weights or Path(cfg["weights"])
    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    bad = [c for c in args.clips if c not in roles]
    if bad:
        raise SystemExit(f"ERROR: unknown clips {bad}")
    ev = [c for c in args.clips if roles[c] == "eval"]
    if ev and not args.allow_eval:
        raise SystemExit(f"ERROR: {ev} are eval clips; pass --allow-eval only once configs/inference.yaml is frozen")

    man = pd.read_csv(args.manifest, dtype={"clip": str})
    model = YOLO(str(weights))
    n_params = sum(p.numel() for p in model.model.parameters())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    detect_frame(model, cv2.imread(str(man.iloc[0]["path"])), cfg, args.device)  # warm-up
    timing = {}
    for clip in args.clips:
        frames = man[man["clip"] == clip].sort_values("frame_idx")
        t0, rows = time.perf_counter(), []
        for fr in frames.itertuples():
            b, s = detect_frame(model, cv2.imread(str(fr.path)), cfg, args.device)
            rows += [{"clip": clip, "frame": Path(fr.path).stem, "frame_idx": int(fr.frame_idx),
                      "x1": round(float(x[0]), 1), "y1": round(float(x[1]), 1), "x2": round(float(x[2]), 1),
                      "y2": round(float(x[3]), 1), "conf": round(float(c), 4)} for x, c in zip(b, s)]
        dt = time.perf_counter() - t0
        pd.DataFrame(rows, columns=["clip", "frame", "frame_idx", "x1", "y1", "x2", "y2", "conf"]).to_csv(
            args.out_dir / f"{clip}.csv", index=False)
        timing[clip] = {"frames": len(frames), "boxes": len(rows), "s": round(dt, 1),
                        "ms_per_frame": round(1000 * dt / max(len(frames), 1), 1)}
        print(f"{clip}: {len(frames)} frames, {len(rows)} boxes (conf >= {cfg['min_conf']}), "
              f"{timing[clip]['ms_per_frame']} ms/frame")
    meta = {"weights": weights.as_posix(), "params": n_params, "config": cfg, "clips": timing}
    (args.out_dir / "predict_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"weights {weights} ({n_params:,} params) -> {args.out_dir}")


if __name__ == "__main__":
    main()
