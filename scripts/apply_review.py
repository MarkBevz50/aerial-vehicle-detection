"""Apply the track-level review: reject lists + gap interpolation -> clean labels.

For each clip:
    1. read <labels-dir>/tracks/<clip>.csv (boxes with track_id) and <clip>_reject.txt from the first of
       --review-dirs that has it (default: data/labels/review, then the committed copy in docs/label_review)
       (rejected track ids, one per line, '#' comments allowed; an empty file = accept all; a missing file
       is an error, so an unreviewed clip is never silently accepted);
    2. drop every box of a rejected track; keep every box of the other tracks (incl. SINGLE-MID boxes of
       reviewed HIGH tracks, which were not in the "before review" snapshot);
    3. inside kept tracks, fill gaps of <= --max-gap missing frames by linear interpolation of the box;
    4. write <labels-dir>/clean/<clip>/<frame>.txt (YOLO format, every frame of the clip) and
       <labels-dir>/clean/<clip>.csv (boxes + track_id + origin).
Never reads or writes <labels-dir>/auto/ (the "before review" snapshot).

Counts vs the snapshot (box level, exact: the same boxes are carried through):
    removed  boxes of rejected tracks that were in the snapshot
    added    kept SINGLE-MID boxes + interpolated boxes
    fixed    0 here (box geometry edits come later, if any)

Usage:
    python scripts/apply_review.py                # all train/val clips
    python scripts/apply_review.py --clips B
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def read_rejects(path: Path, valid: set[int]) -> set[int]:
    if not path.exists():
        raise SystemExit(f"ERROR: missing {path} (create it; an empty file means 'accept all tracks')")
    ids = set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.split("#")[0].strip()
        if ln:
            ids.add(int(ln))
    unknown = ids - valid
    if unknown:
        raise SystemExit(f"ERROR: {path}: unknown track ids {sorted(unknown)}")
    return ids


def find_reject_file(clip: str, dirs: list[Path]) -> Path:
    """First existing <clip>_reject.txt in dirs; warns if a later copy differs from the one used."""
    found = [d / f"{clip}_reject.txt" for d in dirs if (d / f"{clip}_reject.txt").exists()]
    if not found:
        raise SystemExit(f"ERROR: no {clip}_reject.txt in {[str(d) for d in dirs]} "
                         "(create it; an empty file means 'accept all tracks')")
    for other in found[1:]:
        if other.read_bytes() != found[0].read_bytes():
            print(f"  WARNING: {other} differs from {found[0]} (using the latter)")
    return found[0]


def interpolate(df: pd.DataFrame, frames: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Linear box interpolation for gaps of 1..max_gap missing frames inside each track."""
    pos_of = {f: i for i, f in enumerate(frames["frame_idx"])}
    by_pos = frames.reset_index(drop=True)
    new = []
    for tid, g in df.sort_values("frame_idx").groupby("track_id"):
        recs = g.to_dict("records")
        for a, b in zip(recs[:-1], recs[1:]):
            pa, pb = pos_of[a["frame_idx"]], pos_of[b["frame_idx"]]
            n = pb - pa - 1
            if not 0 < n <= max_gap:
                continue
            for k in range(1, n + 1):
                t = k / (n + 1)
                fr = by_pos.iloc[pa + k]
                box = {c: round((1 - t) * a[c] + t * b[c], 1) for c in ("x1", "y1", "x2", "y2")}
                new.append({"clip": a["clip"], "frame": Path(fr["path"]).stem, "frame_idx": int(fr["frame_idx"]),
                            "W": a["W"], "H": a["H"], **box, "track_id": tid, "source": "interp",
                            "decision": "INTERP", "in_labels": False, "origin": "interp"})
    return pd.DataFrame(new)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=None, help="default: all train/val clips")
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-dir", type=Path, default=Path("data") / "labels")
    ap.add_argument("--review-dirs", type=Path, nargs="+",
                    default=[Path("data") / "labels" / "review", Path("docs") / "label_review"],
                    help="folders searched in order for <clip>_reject.txt")
    ap.add_argument("--max-gap", type=int, default=2, help="interpolate gaps of up to this many missing frames")
    args = ap.parse_args()

    t0 = time.perf_counter()
    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    clips = args.clips or [c for c, r in roles.items() if r in ("train", "val")]
    manifest = pd.read_csv(args.manifest, dtype={"clip": str})
    out_root = args.labels_dir / "clean"
    rows = []
    for clip in clips:
        df = pd.read_csv(args.labels_dir / "tracks" / f"{clip}.csv")
        tracks = pd.read_csv(args.labels_dir / "tracks" / f"{clip}_tracks.csv")
        reject_file = find_reject_file(clip, args.review_dirs)
        rejects = read_rejects(reject_file, set(tracks["track_id"]))
        print(f"  {clip}: rejects from {reject_file}")
        not_high = sorted(set(tracks.loc[tracks["track_id"].isin(rejects) & (tracks["priority"] != "HIGH"),
                                         "track_id"]))
        if not_high:
            print(f"  note: {clip}: rejected tracks that were not HIGH: {not_high}")

        rej = df["track_id"].isin(rejects)
        kept = df[~rej].copy()
        kept["origin"] = np.where(kept["in_labels"], "auto", "review_added")
        frames = manifest[manifest["clip"] == clip].sort_values("frame_idx")
        interp = interpolate(kept, frames, args.max_gap)
        clean = pd.concat([kept, interp], ignore_index=True).sort_values(["frame_idx", "track_id"])

        out = out_root / clip
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("*.txt"):
            old.unlink()
        by_frame = {k: g for k, g in clean.groupby("frame_idx")}
        for fr in frames.itertuples():
            g = by_frame.get(fr.frame_idx)
            lines = [] if g is None else [
                f"0 {(r.x1 + r.x2) / 2 / fr.W:.6f} {(r.y1 + r.y2) / 2 / fr.H:.6f} "
                f"{(r.x2 - r.x1) / fr.W:.6f} {(r.y2 - r.y1) / fr.H:.6f}" for r in g.itertuples()]
            (out / f"{Path(fr.path).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                          encoding="utf-8")
        clean.to_csv(out_root / f"{clip}.csv", index=False)

        n_auto = int(df["in_labels"].sum())
        removed = int((rej & df["in_labels"]).sum())
        added_mid = int((kept["origin"] == "review_added").sum())
        rows.append({"clip": clip, "role": roles[clip], "auto_boxes": n_auto,
                     "rejected_tracks": len(rejects), "removed": removed, "added_mid": added_mid,
                     "added_interp": len(interp), "added": added_mid + len(interp), "fixed": 0,
                     "clean_boxes": len(clean), "clean_tracks": clean["track_id"].nunique()})
    s = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    s.to_csv(out_root / "review_counts.csv", index=False)
    print(s.to_string(index=False))
    print(f"-> {out_root} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
