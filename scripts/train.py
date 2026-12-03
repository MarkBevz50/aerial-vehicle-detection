"""Train the tiny 1-class vehicle detector (configs/tiny_p2p4.yaml) from scratch with Ultralytics.

Recipe (identical for the auto-label and the reviewed-label run; only --data differs):
    imgsz 1280 (= tile size, native resolution), flipud 0.5, other augmentations at Ultralytics defaults,
    fixed seed, deterministic, workers 2 (Windows paging-file limits), early stopping off.
Checkpoint selection: best.pt = epoch with the highest val mAP@0.5 on clip B (Ultralytics' default fitness is
mAP@0.5:0.95; it is overridden here because the task metrics are IoU-0.5/0.3 detection rates, not tight boxes).

Usage:
    python scripts/train.py --data datasets/auto/data.yaml --name baseline_auto --epochs 1 --batch 8   # smoke
    python scripts/train.py --data datasets/auto/data.yaml --name baseline_auto --epochs N --batch B
    python scripts/train.py --resume runs/baseline_auto/weights/last.pt   # continue after a crash
last.pt is written after every epoch (Ultralytics default), so a crashed run loses at most one epoch.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import metrics as ul_metrics


def fitness_map50(self) -> float:
    """Checkpoint fitness = mAP@0.5 (replaces Ultralytics' mAP@0.5:0.95)."""
    return float(np.nan_to_num(self.map50))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resume", type=Path, default=None, help="last.pt of an interrupted run (other args ignored)")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--model", type=Path, default=Path("configs") / "tiny_p2p4.yaml")
    ap.add_argument("--name", help="run name -> runs/<name>/")
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--close-mosaic", type=int, default=10, help="last N epochs without mosaic (Ultralytics default)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--flipud", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--exist-ok", action="store_true", help="overwrite runs/<name>/")
    args = ap.parse_args()

    ul_metrics.Metric.fitness = fitness_map50  # also needed on resume: best.pt selection continues
    if args.resume:
        t0 = time.perf_counter()
        model = YOLO(str(args.resume))
        model.train(resume=True)
        print(f"resumed run finished in {time.perf_counter() - t0:.0f} s -> {model.trainer.save_dir}")
        return
    if not (args.data and args.name and args.epochs):
        raise SystemExit("ERROR: --data, --name and --epochs are required (or --resume)")
    model = YOLO(str(args.model))
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"model {args.model}: {n_params:,} params")
    if n_params >= 500_000:
        raise SystemExit("ERROR: model has >= 500,000 parameters")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.train(data=str(args.data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                workers=args.workers, seed=args.seed, deterministic=True, flipud=args.flipud,
                patience=args.epochs + 1, close_mosaic=args.close_mosaic, pretrained=False, single_cls=True,
                device=args.device,
                project=str(args.project.resolve()), name=args.name, exist_ok=args.exist_ok,
                plots=True, verbose=True)
    dt = time.perf_counter() - t0

    save_dir = Path(model.trainer.save_dir)
    info = {"data": args.data.as_posix(), "model": args.model.as_posix(), "params": n_params,
            "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz, "workers": args.workers,
            "seed": args.seed, "flipud": args.flipud, "close_mosaic": args.close_mosaic,
            "checkpoint_fitness": "val mAP@0.5",
            "best_fitness_map50": float(model.trainer.best_fitness or 0),
            "train_time_s": round(dt, 1), "s_per_epoch": round(dt / args.epochs, 1),
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            "gpu": torch.cuda.get_device_name(0)}
    (save_dir / "train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
