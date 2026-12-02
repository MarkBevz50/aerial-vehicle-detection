"""Auto-labelling pilot report: overlays, far-region crops, box counts, time projection.

Reads <raw-dir>/<backend>/<clip>.jsonl + run_meta.json written by scripts/autolabel.py (pilot frames
of train/val clips only) and writes to <fig-dir>:
    <frame>_full.jpg   whole frame (long side <= --max-side), both models, colour by model, score printed
    <frame>_far.jpg    zoomed crop of the window with the most far (>= 200 m) candidates of either model
    counts.md          box counts per model at score thresholds, split by range band (+ per clip),
                       timing and projected full-run time for every frame in the manifest
Boxes below --draw-min are not drawn (they are still counted in the table at their thresholds).

Usage:
    python scripts/autolabel_pilot_report.py
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autolabel import tile_grid  # noqa: E402
from src.geometry import BANDS, distance_m, range_band  # noqa: E402

BACKENDS = ["yolo", "owlv2"]
COLOR = {"yolo": (0, 140, 255), "owlv2": (255, 220, 0)}  # BGR: orange, cyan
LEGEND = {"yolo": "yolo11x COCO", "owlv2": "OWLv2"}
BAND_NAMES = [b[2] for b in BANDS]


def load(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for b in BACKENDS:
        for p in sorted((raw_dir / b).glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                fr = json.loads(line)
                base = {"backend": b, "clip": p.stem, "frame": fr["frame"], "W": fr["W"], "H": fr["H"]}
                if not fr["boxes"]:
                    rows.append({**base, "score": np.nan})
                for bx in fr["boxes"]:
                    x1, y1, x2, y2 = bx["xyxy"]
                    d = distance_m(x2 - x1, y2 - y1, fr["W"], fr["H"])
                    rows.append({**base, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": bx["score"],
                                 "label": bx["src_label"], "dist_m": d, "band": range_band(d)})
    return pd.DataFrame(rows)


def draw_boxes(img: np.ndarray, boxes: pd.DataFrame, ox: float, oy: float, s: float) -> None:
    """Draw boxes (frame coords) onto img that shows the frame region starting at (ox, oy), scaled by s."""
    fs = 0.42
    for r in boxes.sort_values("score").itertuples():
        p1 = (int((r.x1 - ox) * s), int((r.y1 - oy) * s))
        p2 = (int((r.x2 - ox) * s), int((r.y2 - oy) * s))
        c = COLOR[r.backend]
        cv2.rectangle(img, p1, p2, c, 1, cv2.LINE_AA)
        txt = f"{r.score:.2f}"
        # yolo score above the box, owlv2 score below, so the two models' labels rarely overlap
        org = (p1[0], p1[1] - 3) if r.backend == "yolo" else (p1[0], p2[1] + 11)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, c, 1, cv2.LINE_AA)


def legend(img: np.ndarray, text: str) -> None:
    lines = [text] + [f"{LEGEND[b]} (score above box)" if b == "yolo" else f"{LEGEND[b]} (score below box)"
                      for b in BACKENDS]
    cv2.rectangle(img, (0, 0), (430, 22 * len(lines) + 6), (0, 0, 0), -1)
    for k, t in enumerate(lines):
        c = (255, 255, 255) if k == 0 else COLOR[BACKENDS[k - 1]]
        cv2.putText(img, t, (8, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)


def far_window(boxes: pd.DataFrame, w: int, h: int, cw: int, ch: int) -> tuple[int, int, int]:
    """Top-left of the cw x ch window containing the most far (>= 200 m) box centres; (x, y, count)."""
    far = boxes[boxes.dist_m >= 200]
    if far.empty:
        return max((w - cw) // 2, 0), 0, 0  # fallback: top centre (far field in oblique views)
    cx, cy = ((far.x1 + far.x2) / 2).to_numpy(), ((far.y1 + far.y2) / 2).to_numpy()
    best = (0, 0, -1)
    for y in range(0, max(h - ch, 0) + 1, 40):
        for x in range(0, max(w - cw, 0) + 1, 40):
            n = int(((cx >= x) & (cx < x + cw) & (cy >= y) & (cy < y + ch)).sum())
            if n > best[2]:
                best = (x, y, n)
    return best


def count_table(df: pd.DataFrame, thresholds: list[float]) -> str:
    lines = ["| model | score >= | " + " | ".join(f"{b} m" for b in BAND_NAMES) + " | total | boxes/frame |",
             "|---|---|" + "---|" * (len(BAND_NAMES) + 2)]
    for b in BACKENDS:
        d = df[df.backend == b]
        n_frames = d.frame.nunique()
        for t in thresholds:
            dd = d[d.score >= t]
            c = dd.band.value_counts()
            lines.append(f"| {b} | {t} | " + " | ".join(str(c.get(n, 0)) for n in BAND_NAMES)
                         + f" | {len(dd)} | {len(dd) / n_frames:.1f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=Path("data") / "labels" / "raw_pilot")
    ap.add_argument("--fig-dir", type=Path, default=Path("docs") / "figures" / "autolabel_pilot")
    ap.add_argument("--frames-dir", type=Path, default=Path("data") / "frames")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--draw-min", type=float, default=0.1)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--crop", type=int, nargs=2, default=[640, 400], help="far crop size in frame px (w h)")
    args = ap.parse_args()

    df = load(args.raw_dir)
    boxes = df.dropna(subset=["score"])
    if set(df[df.backend == "yolo"].frame) != set(df[df.backend == "owlv2"].frame):
        raise SystemExit("ERROR: the two backends were run on different frames")
    clips = list(dict.fromkeys(df["clip"]))
    if {"eval", "eval2"} & set(clips):
        raise SystemExit("ERROR: the pilot must not include eval clips")
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    for old in args.fig_dir.glob("*.jpg"):
        old.unlink()

    # ---- overlays
    cw, ch = args.crop
    scale_up = args.max_side / cw
    for frame, fb in df.groupby("frame", sort=False):
        clip = fb["clip"].iloc[0]
        img = cv2.imread(str(args.frames_dir / clip / f"{frame}.jpg"))
        h, w = img.shape[:2]
        shown = boxes[(boxes.frame == frame) & (boxes.score >= args.draw_min)]

        s = min(1.0, args.max_side / max(w, h))
        full = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        draw_boxes(full, shown, 0, 0, s)
        n = shown.backend.value_counts()
        legend(full, f"{frame}  score>={args.draw_min}  yolo {n.get('yolo', 0)}  owlv2 {n.get('owlv2', 0)}")
        cv2.imwrite(str(args.fig_dir / f"{frame}_full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 80])

        x, y, nfar = far_window(shown, w, h, cw, ch)
        crop = cv2.resize(img[y:y + ch, x:x + cw], None, fx=scale_up, fy=scale_up, interpolation=cv2.INTER_CUBIC)
        inside = shown[(shown.x2 > x) & (shown.x1 < x + cw) & (shown.y2 > y) & (shown.y1 < y + ch)]
        draw_boxes(crop, inside, x, y, scale_up)
        legend(crop, f"{frame}  crop x{x} y{y} {cw}x{ch} (x{scale_up:.1f})  far boxes {nfar}")
        cv2.imwrite(str(args.fig_dir / f"{frame}_far.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 80])

    # ---- counts
    n_frames = df.frame.nunique()
    md = [f"# Auto-labelling pilot ({n_frames} frames: {', '.join(f'{c} x{df[df["clip"] == c].frame.nunique()}' for c in clips)})",
          "", "Train/val frames only. Raw candidates (score >= 0.05) after tiling + IoS-NMS; band from box size "
          "(src/geometry.py). Counts are boxes, not verified vehicles.", "",
          "## All pilot frames", "", count_table(boxes, args.thresholds), ""]
    for c in clips:
        md += [f"## {c}", "", count_table(boxes[boxes["clip"] == c], args.thresholds), ""]

    # ---- timing + projection (s/frame by number of forward passes, i.e. by frame size)
    man = pd.read_csv(args.manifest, dtype={"clip": str})
    man["passes"] = [1 + len(tile_grid(int(W), int(H), 1280, 0.2)) for W, H in zip(man.W, man.H)]
    md += ["## Speed (RTX 4060 Laptop)", "", "| model | pilot s/frame | " + " | ".join(
        f"s/frame @ {p} passes" for p in sorted(man.passes.unique())) + " | projected full run (all "
        f"{len(man)} frames) |", "|---|---|" + "---|" * (man.passes.nunique() + 1)]
    for b in BACKENDS:
        meta = json.loads((args.raw_dir / b / "run_meta.json").read_text(encoding="utf-8"))
        per_pass = {}
        for c, v in meta["clips"].items():
            per_pass.setdefault(v["forward_passes"] // v["frames"], []).append(v["s_per_frame"])
        spf = {p: float(np.mean(v)) for p, v in per_pass.items()}
        missing = set(man.passes) - set(spf)
        if missing:
            raise SystemExit(f"ERROR: no pilot timing for frames with {missing} passes")
        proj = sum(spf[p] for p in man.passes)
        md.append(f"| {b} | {meta['s_per_frame']:.2f} | " + " | ".join(f"{spf[p]:.2f}" for p in sorted(spf))
                  + f" | {proj / 60:.1f} min |")
    md.append("")
    text = "\n".join(md)
    (args.fig_dir / "counts.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n{2 * n_frames} images -> {args.fig_dir}")


if __name__ == "__main__":
    main()
