"""Contact sheet of the longest REJECTED tracks (review sanity check: were parked cars rejected?).

Same row style as scripts/track_sheets.py (first / middle / last crop with context), clip name on each row.
Reject ids are read like scripts/apply_review.py does (data/labels/review, then docs/label_review).

Usage:
    python scripts/long_rejected_sheet.py --top D:15 B:10
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_review import find_reject_file, read_rejects  # noqa: E402
from track_sheets import track_row  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", nargs="+", default=["D:15", "B:10"], help="clip:N longest rejected tracks")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-dir", type=Path, default=Path("data") / "labels")
    ap.add_argument("--review-dirs", type=Path, nargs="+",
                    default=[Path("data") / "labels" / "review", Path("docs") / "label_review"])
    ap.add_argument("--out", type=Path, default=Path("data") / "labels" / "review" / "sheets" / "long_rejected.jpg")
    ap.add_argument("--tile", type=int, default=160)
    ap.add_argument("--panel", type=int, default=250)
    ap.add_argument("--context", type=float, default=3.0)
    ap.add_argument("--min-crop", type=float, default=48.0)
    ap.add_argument("--short", type=int, default=2)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest, dtype={"clip": str})
    paths = {Path(p).stem: p for p in man["path"]}
    rows, table = [], []
    for spec in args.top:
        clip, n = spec.split(":")
        tracks = pd.read_csv(args.labels_dir / "tracks" / f"{clip}_tracks.csv")
        df = pd.read_csv(args.labels_dir / "tracks" / f"{clip}.csv")
        rej = read_rejects(find_reject_file(clip, args.review_dirs), set(tracks["track_id"]))
        top = (tracks[tracks["track_id"].isin(rej)]
               .sort_values(["n_boxes", "track_id"], ascending=[False, True]).head(int(n)))
        groups = {k: g for k, g in df.groupby("track_id")}
        for _, tr in top.iterrows():
            row = track_row(tr, groups[tr["track_id"]], paths, args)
            cv2.putText(row, clip, (args.panel - 45, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2,
                        cv2.LINE_AA)
            rows.append(np.pad(row, ((0, 4), (0, 0), (0, 0))))
            table.append({"clip": clip, "track_id": int(tr["track_id"]), "n_boxes": int(tr["n_boxes"]),
                          "frames": f"{tr['first_idx']}-{tr['last_idx']}", "sources": tr["sources"],
                          "max_score": tr["max_score"], "median_dist_m": tr["median_dist_m"],
                          "flags": tr["flags"] if isinstance(tr["flags"], str) else ""})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    half = (len(rows) + 1) // 2  # two columns, filled top to bottom, left column first
    cols = [rows[:half], rows[half:] + [np.zeros_like(rows[0])] * (2 * half - len(rows))]
    sheet = np.hstack([np.pad(np.vstack(c), ((0, 0), (0, 12), (0, 0))) for c in cols])
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(pd.DataFrame(table).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
