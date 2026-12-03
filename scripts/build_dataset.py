"""Build a tiled YOLO dataset from native-resolution frames and one label set.

    --labels auto   data/labels/auto/<clip>/*.txt   (raw auto-labels, "before review" snapshot)
    --labels clean  data/labels/clean/<clip>/*.txt  (after scripts/apply_review.py)
Same tiling as scripts/autolabel.py (src/tiling.py): --tile px, --overlap ratio, edge tiles shifted inward.
Splits come from configs/clips.yaml roles: train clips -> train, val clips -> val. Eval clips are never used.

Per tile: a box is clipped to the tile and kept if >= --min-visible of its area is inside (the rest of a cut
vehicle is fully inside a neighbouring tile thanks to the overlap); clipped boxes cut below that are dropped.
All tiles with >= 1 box are kept; empty tiles are sampled at random, --empty-frac x the number of kept
vehicle tiles per split (fixed seed). Range band per box from its full-frame size (src/geometry.py).

Output: datasets/<labels>/images/{train,val}/<frame>_t<k>.jpg, labels/{train,val}/*.txt, data.yaml,
        build_meta.json (settings + counts).

Usage:
    python scripts/build_dataset.py --labels auto
"""
import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import distance_m, range_band  # noqa: E402
from src.tiling import tile_grid  # noqa: E402


def read_labels(path: Path, W: int, H: int) -> np.ndarray:
    """YOLO txt -> (N, 4) pixel xyxy. A missing file is an error (every frame has a file, maybe empty)."""
    if not path.exists():
        raise SystemExit(f"ERROR: missing label file {path}")
    rows = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32)
    a = np.array(rows, np.float32)
    if (a[:, 0] != 0).any():
        raise SystemExit(f"ERROR: {path}: class id other than 0")
    cx, cy, w, h = a[:, 1] * W, a[:, 2] * H, a[:, 3] * W, a[:, 4] * H
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, choices=["auto", "clean"])
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-root", type=Path, default=Path("data") / "labels")
    ap.add_argument("--out-root", type=Path, default=Path("datasets"))
    ap.add_argument("--tile", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--min-visible", type=float, default=0.5, help="keep a cut box if this share of it is inside")
    ap.add_argument("--empty-frac", type=float, default=0.10, help="empty tiles = this x vehicle tiles, per split")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality of the tiles")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    split_of = {c: {"train": "train", "val": "val"}[r] for c, r in roles.items() if r in ("train", "val")}
    manifest = pd.read_csv(args.manifest, dtype={"clip": str})
    manifest = manifest[manifest["clip"].isin(split_of)].sort_values(["clip", "frame_idx"])

    out = args.out_root / args.labels
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    # Pass 1: tile geometry + boxes per tile (no image IO yet).
    tiles, n_cut = [], 0
    for fr in manifest.itertuples():
        W, H = int(fr.W), int(fr.H)
        boxes = read_labels(args.labels_root / args.labels / fr.clip / f"{Path(fr.path).stem}.txt", W, H)
        bands = [range_band(distance_m(b[2] - b[0], b[3] - b[1], W, H)) for b in boxes]
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        for k, (x1, y1, x2, y2) in enumerate(tile_grid(W, H, args.tile, args.overlap)):
            c = boxes.copy()
            c[:, [0, 2]] = c[:, [0, 2]].clip(x1, x2)
            c[:, [1, 3]] = c[:, [1, 3]].clip(y1, y2)
            vis = (c[:, 2] - c[:, 0]).clip(0) * (c[:, 3] - c[:, 1]).clip(0)
            inside = vis > 0
            keep = vis >= args.min_visible * np.maximum(area, 1e-6)
            n_cut += int((inside & ~keep).sum())
            tiles.append({"clip": fr.clip, "split": split_of[fr.clip], "path": fr.path,
                          "name": f"{Path(fr.path).stem}_t{k}", "xyxy": (x1, y1, x2, y2),
                          "boxes": c[keep] - np.array([x1, y1, x1, y1], np.float32),
                          "bands": [b for b, kp in zip(bands, keep) if kp]})

    # Empty-tile sampling per split.
    selected = []
    for s in ("train", "val"):
        pos = [t for t in tiles if t["split"] == s and len(t["boxes"])]
        neg = [t for t in tiles if t["split"] == s and not len(t["boxes"])]
        n_neg = min(len(neg), round(args.empty_frac * len(pos)))
        selected += pos + rng.sample(neg, n_neg)

    # Pass 2: write tiles, one frame read per frame.
    by_path = {}
    for t in selected:
        by_path.setdefault(t["path"], []).append(t)
    for path, ts in by_path.items():
        img = cv2.imread(str(Path(path)))
        if img is None:
            raise SystemExit(f"ERROR: cannot read {path}")
        for t in ts:
            x1, y1, x2, y2 = t["xyxy"]
            cv2.imwrite(str(out / "images" / t["split"] / f"{t['name']}.jpg"), img[y1:y2, x1:x2],
                        [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            tw, th = x2 - x1, y2 - y1
            lines = [f"0 {(b[0] + b[2]) / 2 / tw:.6f} {(b[1] + b[3]) / 2 / th:.6f} "
                     f"{(b[2] - b[0]) / tw:.6f} {(b[3] - b[1]) / th:.6f}" for b in t["boxes"]]
            (out / "labels" / t["split"] / f"{t['name']}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # data.yaml without 'path': Ultralytics resolves train/val relative to the yaml's folder.
    (out / "data.yaml").write_text(yaml.safe_dump({"train": "images/train", "val": "images/val",
                                                   "nc": 1, "names": {0: "vehicle"}}, sort_keys=False),
                                   encoding="utf-8")

    rows = []
    for s in ("train", "val"):
        ts = [t for t in selected if t["split"] == s]
        bands = pd.Series([b for t in ts for b in t["bands"]], dtype=str).value_counts()
        rows.append({"split": s, "clips": ",".join(sorted({t["clip"] for t in ts})),
                     "frames": len({t["path"] for t in ts}), "tiles": len(ts),
                     "vehicle_tiles": sum(1 for t in ts if len(t["boxes"])),
                     "empty_tiles": sum(1 for t in ts if not len(t["boxes"])),
                     "boxes": int(sum(len(t["boxes"]) for t in ts)),
                     **{f"boxes_{b}m": int(bands.get(b, 0)) for b in ("0-200", "200-400", ">400")}})
    summary = pd.DataFrame(rows)
    meta = {"labels": args.labels, "tile": args.tile, "overlap": args.overlap, "min_visible": args.min_visible,
            "empty_frac": args.empty_frac, "seed": args.seed, "jpeg_quality": args.quality,
            "cut_boxes_dropped": n_cut, "splits": summary.to_dict("records")}
    (out / "build_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"(box counts are per tile: a box in the tile overlap is counted once per tile; "
          f"{n_cut} cut boxes < {args.min_visible:.0%} visible dropped)")
    print(f"-> {out / 'data.yaml'} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
