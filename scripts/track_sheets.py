"""Contact sheets of HIGH-priority tracks for fast accept/reject review (train/val clips only).

Per track one row: a text panel (track id, length, frame span, model sources, max score, distance, flags)
and 3 crops (first / middle / last box of the track). Each crop is a square of --context x the box's long
side (at least --min-crop px) centred on the box, with the box drawn, resized to --tile px (>= 96).
--per-sheet tracks per JPG, in two columns, ordered by first appearance.

Review: write rejected track ids into <labels-dir>/review/<clip>_reject.txt (one per line; an empty file
means "accept all"), then run scripts/apply_review.py.

Also lists, per clip, very short tracks (<= --short boxes) and gaps inside tracks (missing frames between
two boxes of one track; candidates for interpolation) as CSVs next to the sheets.

Outputs: <labels-dir>/review/sheets/<clip>/sheet_NNN.jpg, index.csv (sheet -> track ids),
         short_tracks.csv, gaps.csv

Usage:
    python scripts/track_sheets.py                # all train/val clips
    python scripts/track_sheets.py --clips B
"""
import argparse
import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

FONT = cv2.FONT_HERSHEY_SIMPLEX


@lru_cache(maxsize=6)
def read_frame(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"ERROR: cannot read {path}")
    return img


def crop_tile(img: np.ndarray, box, args) -> np.ndarray:
    x1, y1, x2, y2 = box
    side = max(args.context * max(x2 - x1, y2 - y1), args.min_crop)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = img.shape[:2]
    cx1, cy1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    cx2, cy2 = cx1 + int(round(side)), cy1 + int(round(side))
    # Pad with grey where the square leaves the frame, so the box stays centred.
    canvas = np.full((cy2 - cy1, cx2 - cx1, 3), 90, np.uint8)
    sx1, sy1, sx2, sy2 = max(cx1, 0), max(cy1, 0), min(cx2, w), min(cy2, h)
    canvas[sy1 - cy1:sy2 - cy1, sx1 - cx1:sx2 - cx1] = img[sy1:sy2, sx1:sx2]
    s = args.tile / canvas.shape[0]
    tile = cv2.resize(canvas, (args.tile, args.tile), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    p1 = (int((x1 - cx1) * s) - 1, int((y1 - cy1) * s) - 1)
    p2 = (int((x2 - cx1) * s) + 1, int((y2 - cy1) * s) + 1)
    cv2.rectangle(tile, p1, p2, (0, 255, 255), 1)
    return tile


def put_lines(img, lines, x, y, scale=0.5, step=20):
    for i, (txt, color) in enumerate(lines):
        cv2.putText(img, txt, (x, y + i * step), FONT, scale, color, 1, cv2.LINE_AA)


def track_row(tr, g: pd.DataFrame, paths: dict, args) -> np.ndarray:
    g = g.sort_values("frame_idx")
    picks = [g.iloc[0], g.iloc[len(g) // 2], g.iloc[-1]]
    tiles = []
    for r in picks:
        t = crop_tile(read_frame(paths[r["frame"]]), (r["x1"], r["y1"], r["x2"], r["y2"]), args)
        cv2.putText(t, f"f{int(r['frame_idx'])} {r['source'][:4]} {r['score']:.2f}", (3, args.tile - 5), FONT, 0.4,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    panel = np.full((args.tile, args.panel, 3), 30, np.uint8)
    flags = tr["flags"] if isinstance(tr["flags"], str) else ""
    put_lines(panel, [(f"T{tr['track_id']}", (0, 255, 255)),
                      (f"len {tr['n_boxes']}  f{tr['first_idx']}-{tr['last_idx']}", (230, 230, 230)),
                      (f"{tr['sources']}"[:30], (230, 230, 230)),
                      (f"max {tr['max_score']:.2f}  ~{tr['median_dist_m']:.0f} m", (230, 230, 230)),
                      (f"{flags}"[:30], (80, 160, 255))], 6, 22, step=26)
    if tr["n_boxes"] <= args.short:
        cv2.putText(panel, "SHORT", (6, args.tile - 10), FONT, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return np.hstack([panel] + tiles)


def gap_rows(df: pd.DataFrame, pos_of: dict[int, int]) -> pd.DataFrame:
    rows = []
    for tid, g in df.sort_values("frame_idx").groupby("track_id"):
        idx = g["frame_idx"].to_numpy()
        for a, b in zip(idx[:-1], idx[1:]):
            n = pos_of[b] - pos_of[a] - 1
            if n > 0:
                rows.append({"track_id": tid, "after_frame_idx": int(a), "before_frame_idx": int(b), "missing": n})
    return pd.DataFrame(rows, columns=["track_id", "after_frame_idx", "before_frame_idx", "missing"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=None, help="default: all train/val clips")
    ap.add_argument("--select", default="high", choices=["high", "rest"],
                    help="high: HIGH-priority tracks -> sheets/<clip>/; rest: all other tracks -> sheets/<clip>_rest/")
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-dir", type=Path, default=Path("data") / "labels")
    ap.add_argument("--per-sheet", type=int, default=30)
    ap.add_argument("--columns", type=int, default=2)
    ap.add_argument("--tile", type=int, default=160, help="crop tile size in px (>= 96)")
    ap.add_argument("--panel", type=int, default=250, help="text panel width in px")
    ap.add_argument("--context", type=float, default=3.0, help="crop side = context x box long side")
    ap.add_argument("--min-crop", type=float, default=48.0)
    ap.add_argument("--short", type=int, default=2, help="tracks with <= this many boxes are listed as short")
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()
    if args.tile < 96:
        raise SystemExit("ERROR: --tile must be >= 96")

    t0 = time.perf_counter()
    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    clips = args.clips or [c for c, r in roles.items() if r in ("train", "val")]
    bad = [c for c in clips if roles.get(c) not in ("train", "val")]
    if bad:
        raise SystemExit(f"ERROR: sheets are for train/val clips only, got {bad}")
    manifest = pd.read_csv(args.manifest, dtype={"clip": str})
    paths = {Path(p).stem: p for p in manifest["path"]}

    for clip in clips:
        df = pd.read_csv(args.labels_dir / "tracks" / f"{clip}.csv")
        tracks = pd.read_csv(args.labels_dir / "tracks" / f"{clip}_tracks.csv")
        out = args.labels_dir / "review" / "sheets" / (clip if args.select == "high" else f"{clip}_rest")
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("sheet_*.jpg"):
            old.unlink()

        sel = (tracks["priority"] == "HIGH") if args.select == "high" else (tracks["priority"] != "HIGH")
        high = tracks[sel].sort_values(["first_idx", "track_id"])
        groups = {k: g for k, g in df.groupby("track_id")}
        index = []
        n_sheets = math.ceil(len(high) / args.per_sheet)
        for s in range(n_sheets):
            part = high.iloc[s * args.per_sheet:(s + 1) * args.per_sheet]
            rows = [track_row(tr, groups[tr["track_id"]], paths, args) for _, tr in part.iterrows()]
            rows_per_col = math.ceil(args.per_sheet / args.columns)
            blank = np.zeros_like(rows[0])
            cols = []
            for c in range(args.columns):
                col = rows[c * rows_per_col:(c + 1) * rows_per_col]
                col += [blank] * (rows_per_col - len(col))
                cols.append(np.vstack([np.pad(r, ((0, 4), (0, 12), (0, 0))) for r in col]))
            sheet = np.hstack(cols)
            name = f"sheet_{s:03d}.jpg"
            cv2.imwrite(str(out / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            index += [{"sheet": name, "track_id": int(t)} for t in part["track_id"]]
        pd.DataFrame(index, columns=["sheet", "track_id"]).to_csv(out / "index.csv", index=False)

        frame_idxs = sorted(manifest.loc[manifest["clip"] == clip, "frame_idx"])
        gaps = gap_rows(df, {f: i for i, f in enumerate(frame_idxs)})
        gaps.to_csv(out / "gaps.csv", index=False)
        short = tracks[tracks["n_boxes"] <= args.short]
        short.to_csv(out / "short_tracks.csv", index=False)
        print(f"{clip} ({roles[clip]}): {len(high)} {args.select} tracks -> {n_sheets} sheets; "
              f"short tracks {len(short)} (HIGH {int((short['priority'] == 'HIGH').sum())}); "
              f"gaps {len(gaps)} (<= 2 frames: {int((gaps['missing'] <= 2).sum())})")
    print(f"-> {args.labels_dir / 'review' / 'sheets'} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
