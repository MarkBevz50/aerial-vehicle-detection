"""GT track ids for the eval clips (needed for time to first detection) + review sheets + band summary.

Runs the same tracker as the train/val labels (scripts/track_labels.py: BoT-SORT with camera motion compensation,
no ReID, buffered IoU) over the GT `vehicle` boxes of each eval clip (data/labels/gt/<clip>.csv from
scripts/ls_import_gt.py). Ignore regions are not tracked.

GT fixes from docs/label_review/eval_gt_fixes.csv are applied after tracking (scripts/ls_import_gt.py format):
    delete_track,<clip>,<track_id>          GT error: all boxes of the track are removed (also from gt/<clip>/*.txt)
    merge_tracks,<clip>,<track_a>,<track_b>  same vehicle split at the frame edge: b's boxes get a's id
Unknown track ids, or merging tracks that share a frame, are errors. Applied fixes are logged to
data/labels/gt/fixes_applied_tracks.csv. gt/<clip>.csv (the import) is never modified, so re-running gives
the same track ids and the same fixes.

Flags per track:
    short        fewer than --min-len boxes
    size_jump    consecutive boxes differ in long side by more than --jump x (likely ID switch)
Sheets: one row per track (first frame + the 2 following boxes of the track), flagged tracks marked,
ordered by first appearance -> data/labels/review/sheets/eval_tracks/<clip>/.
Band of a track = band of its first box (first appearance), src/geometry.py.

Outputs: data/labels/gt/<clip>_tracked.csv (vehicle boxes + track_id), data/labels/gt/<clip>_tracks.csv (per track)

Usage:
    python scripts/gt_tracks.py
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import distance_m, range_band  # noqa: E402
from ls_import_gt import read_fixes  # noqa: E402
from track_labels import track_clip  # noqa: E402
from track_sheets import crop_tile, put_lines, read_frame  # noqa: E402

BANDS = ["0-200", "200-400", ">400"]


def summarize(df: pd.DataFrame, pos_of: dict, args) -> pd.DataFrame:
    rows = []
    for tid, g in df.sort_values("frame_idx").groupby("track_id"):
        L = np.maximum(g["x2"] - g["x1"], g["y2"] - g["y1"]).to_numpy()
        jump = float(np.max(np.maximum(L[1:] / L[:-1], L[:-1] / L[1:]))) if len(L) > 1 else 1.0
        pos = np.array([pos_of[f] for f in g["frame_idx"]])
        flags = (["short"] if len(g) < args.min_len else []) + (["size_jump"] if jump > args.jump else [])
        rows.append({"track_id": tid, "n_boxes": len(g), "first_frame": g["frame"].iloc[0],
                     "first_idx": int(g["frame_idx"].iloc[0]), "last_idx": int(g["frame_idx"].iloc[-1]),
                     "max_gap": int((np.diff(pos) - 1).max()) if len(pos) > 1 else 0,
                     "max_size_jump": round(jump, 2), "first_dist_m": round(float(g["dist_m"].iloc[0]), 1),
                     "first_band": g["band"].iloc[0], "flags": ";".join(flags)})
    return pd.DataFrame(rows)


def sheet_row(tr, g: pd.DataFrame, paths: dict, args) -> np.ndarray:
    g = g.sort_values("frame_idx").iloc[:3]
    tiles = []
    for r in g.itertuples():
        t = crop_tile(read_frame(paths[r.frame]), (r.x1, r.y1, r.x2, r.y2), args)
        cv2.putText(t, f"f{r.frame_idx}", (3, args.tile - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(t)
    tiles += [np.zeros_like(tiles[0])] * (3 - len(tiles))
    panel = np.full((args.tile, args.panel, 3), 30, np.uint8)
    put_lines(panel, [(f"T{tr.track_id}", (0, 255, 255)),
                      (f"len {tr.n_boxes}  f{tr.first_idx}-{tr.last_idx}", (230, 230, 230)),
                      (f"first ~{tr.first_dist_m:.0f} m  ({tr.first_band})", (230, 230, 230)),
                      (f"gap {tr.max_gap}  jump {tr.max_size_jump:.1f}x", (230, 230, 230)),
                      (tr.flags.upper(), (0, 0, 255))], 6, 22, step=26)
    return np.hstack([panel] + tiles)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["eval", "eval2"])
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-dir", type=Path, default=Path("data") / "labels")
    # tracker: same defaults as scripts/track_labels.py
    ap.add_argument("--tracker", default="botsort", choices=["botsort", "bytetrack"])
    ap.add_argument("--box-scale", type=float, default=3.0)
    ap.add_argument("--track-buffer", type=int, default=5)
    ap.add_argument("--match-thresh", type=float, default=0.9)
    ap.add_argument("--fixes", type=Path, default=Path("docs") / "label_review" / "eval_gt_fixes.csv")
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--jump", type=float, default=2.0)
    # sheets: same style as scripts/track_sheets.py
    ap.add_argument("--per-sheet", type=int, default=30)
    ap.add_argument("--tile", type=int, default=160)
    ap.add_argument("--panel", type=int, default=250)
    ap.add_argument("--context", type=float, default=3.0)
    ap.add_argument("--min-crop", type=float, default=48.0)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest, dtype={"clip": str})
    paths = {Path(p).stem: p for p in man["path"]}
    fixes = [f for f in read_fixes(args.fixes) if f["action"] in ("delete_track", "merge_tracks")]
    unknown = sorted({f["clip"] for f in fixes} - set(args.clips))
    if unknown:
        raise SystemExit(f"ERROR: fixes for clips not processed here: {unknown}")
    summary, applied = [], []
    for clip in args.clips:
        gt = pd.read_csv(args.labels_dir / "gt" / f"{clip}.csv")
        veh = gt[gt["label"] == "vehicle"].reset_index(drop=True)
        veh["box_id"] = np.arange(len(veh))
        veh["dist_m"] = [distance_m(r.x2 - r.x1, r.y2 - r.y1, r.W, r.H) for r in veh.itertuples()]
        veh["band"] = veh["dist_m"].map(range_band)
        frames = man[man["clip"] == clip].sort_values("frame_idx")
        df, _ = track_clip(veh, frames, args)
        n_deleted = 0
        for f in [f for f in fixes if f["clip"] == clip]:
            ids = set(df["track_id"])
            need = [f["track_a"]] + ([f["track_b"]] if f["action"] == "merge_tracks" else [])
            missing = [t for t in need if t not in ids]
            if missing:
                raise SystemExit(f"ERROR: fixes line {f['line']}: {clip} has no track {missing}")
            if f["action"] == "delete_track":
                n = int((df["track_id"] == f["track_a"]).sum())
                df = df[df["track_id"] != f["track_a"]]
                n_deleted += n
            else:
                fa = set(df.loc[df["track_id"] == f["track_a"], "frame_idx"])
                fb = set(df.loc[df["track_id"] == f["track_b"], "frame_idx"])
                if fa & fb:
                    raise SystemExit(f"ERROR: fixes line {f['line']}: {clip} tracks {f['track_a']} and "
                                     f"{f['track_b']} share frames {sorted(fa & fb)[:5]}")
                n = len(fb)
                df.loc[df["track_id"] == f["track_b"], "track_id"] = f["track_a"]
            applied.append({"line": f["line"], "action": f["action"], "clip": clip, "track_a": f["track_a"],
                            "track_b": f["track_b"], "boxes": n})
        if n_deleted:  # GT files must match the final vehicle boxes
            by_frame = {k: g for k, g in df.groupby("frame")}
            for fr in frames.itertuples():
                g = by_frame.get(Path(fr.path).stem)
                lines = [] if g is None else [
                    f"0 {(r.x1 + r.x2) / 2 / r.W:.6f} {(r.y1 + r.y2) / 2 / r.H:.6f} "
                    f"{(r.x2 - r.x1) / r.W:.6f} {(r.y2 - r.y1) / r.H:.6f}" for r in g.itertuples()]
                (args.labels_dir / "gt" / clip / f"{Path(fr.path).stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tracks = summarize(df, {f: i for i, f in enumerate(frames["frame_idx"])}, args)
        df.to_csv(args.labels_dir / "gt" / f"{clip}_tracked.csv", index=False)
        tracks.to_csv(args.labels_dir / "gt" / f"{clip}_tracks.csv", index=False)

        out = args.labels_dir / "review" / "sheets" / "eval_tracks" / clip
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("sheet_*.jpg"):
            old.unlink()
        groups = {k: g for k, g in df.groupby("track_id")}
        order = tracks.sort_values(["first_idx", "track_id"])
        n_sheets = math.ceil(len(order) / args.per_sheet)
        index = []
        for s in range(n_sheets):
            part = order.iloc[s * args.per_sheet:(s + 1) * args.per_sheet]
            rows = [sheet_row(tr, groups[tr.track_id], paths, args) for tr in part.itertuples()]
            half = math.ceil(args.per_sheet / 2)
            cols = [rows[:half], rows[half:]]
            cols[1] += [np.zeros_like(rows[0])] * (len(cols[0]) - len(cols[1]))
            cols = [c for c in cols if c]
            sheet = np.hstack([np.vstack([np.pad(r, ((0, 4), (0, 12), (0, 0))) for r in c]) for c in cols])
            cv2.imwrite(str(out / f"sheet_{s:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            index += [{"sheet": f"sheet_{s:03d}.jpg", "track_id": int(t)} for t in part["track_id"]]
        pd.DataFrame(index).to_csv(out / "index.csv", index=False)

        n_ign = int((gt["label"] == "ignore").sum())
        boxes_b = df["band"].value_counts()
        tracks_b = tracks["first_band"].value_counts()
        summary.append({"clip": clip, "frames": len(frames), "gt_boxes": len(df),
                        **{f"boxes_{b}": int(boxes_b.get(b, 0)) for b in BANDS}, "ignore": n_ign,
                        "tracks": len(tracks), **{f"tracks_{b}": int(tracks_b.get(b, 0)) for b in BANDS},
                        "short": int(tracks["flags"].str.contains("short").sum()),
                        "size_jump": int(tracks["flags"].str.contains("size_jump").sum()), "sheets": n_sheets})
    pd.DataFrame(applied, columns=["line", "action", "clip", "track_a", "track_b", "boxes"]).astype(
        {"track_b": "Int64"}).to_csv(
        args.labels_dir / "gt" / "fixes_applied_tracks.csv", index=False)
    print(f"track fixes applied: {len(applied)}")
    s = pd.DataFrame(summary)
    print(s.to_string(index=False))
    print(f"-> {args.labels_dir / 'gt'}/*_tracks.csv, {args.labels_dir / 'review' / 'sheets' / 'eval_tracks'}")


if __name__ == "__main__":
    main()
