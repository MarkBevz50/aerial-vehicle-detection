"""Count label edits (added / removed / fixed) between the auto-label snapshot and the reviewed labels.

Independent of how the review was applied: per frame, boxes of data/labels/auto/<clip>/ and the reviewed
labels are matched one-to-one (greedy by IoU, IoU >= --match-iou). Reviewed labels: data/labels/clean/<clip>/
for train/val clips (track review), data/labels/gt/<clip>/ for eval clips (Label Studio, `vehicle` only).
    unchanged  matched with IoU >= --same-iou
    fixed      matched with IoU in [--match-iou, --same-iou)   (box geometry edited)
    removed    auto box without a match
    added      clean box without a match
Eval clips also have `ignore` regions (data/labels/gt_ignore/<clip>/), counted separately: an auto box left unmatched
by the vehicle GT that matches an ignore box (IoU >= --match-iou) counts as `to_ignore`, not `removed`.
Also reports per range band (src/geometry.py, from the auto box for removed/fixed, from the clean box for added).

Output: docs/label_edits.md (overwritten) + printed table.

Usage:
    python scripts/label_edits.py --clips A B C D
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import distance_m, range_band  # noqa: E402


def read_yolo(path: Path, W: int, H: int) -> np.ndarray:
    if not path.exists():
        raise SystemExit(f"ERROR: missing {path}")
    rows = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows, float)[:, 1:]
    cx, cy, w, h = a[:, 0] * W, a[:, 1] * H, a[:, 2] * W, a[:, 3] * H
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["A", "B", "C", "D", "eval", "eval2"])
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-root", type=Path, default=Path("data") / "labels")
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--same-iou", type=float, default=0.95)
    ap.add_argument("--out", type=Path, default=Path("docs") / "label_edits.md")
    args = ap.parse_args()

    man = pd.read_csv(args.manifest, dtype={"clip": str})
    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    rows, band_rows = [], []
    for clip in args.clips:
        after = "gt" if roles[clip] == "eval" else "clean"
        c = {"auto": 0, "reviewed": 0, "unchanged": 0, "fixed": 0, "removed": 0, "added": 0,
             "ignore": 0, "to_ignore": 0}
        bands = {k: {"removed": 0, "added": 0, "fixed": 0} for k in ("0-200", "200-400", ">400")}
        for fr in man[man["clip"] == clip].itertuples():
            name = f"{Path(fr.path).stem}.txt"
            a = read_yolo(args.labels_root / "auto" / clip / name, fr.W, fr.H)
            b = read_yolo(args.labels_root / after / clip / name, fr.W, fr.H)
            ign = (read_yolo(args.labels_root / "gt_ignore" / clip / name, fr.W, fr.H) if after == "gt"
                   else np.zeros((0, 4)))
            c["auto"] += len(a)
            c["reviewed"] += len(b)
            c["ignore"] += len(ign)
            m = iou(a, b) if len(a) and len(b) else np.zeros((len(a), len(b)))
            ua, ub = set(), set()
            for k in np.argsort(-m, axis=None):
                i, j = np.unravel_index(k, m.shape)
                if m[i, j] < args.match_iou:
                    break
                if i in ua or j in ub:
                    continue
                ua.add(i)
                ub.add(j)
                if m[i, j] >= args.same_iou:
                    c["unchanged"] += 1
                else:
                    c["fixed"] += 1
                    bx = a[i]
                    bands[range_band(distance_m(bx[2] - bx[0], bx[3] - bx[1], fr.W, fr.H))]["fixed"] += 1
            for i in set(range(len(a))) - ua:
                if len(ign) and iou(a[i:i + 1], ign).max() >= args.match_iou:
                    c["to_ignore"] += 1
                    continue
                c["removed"] += 1
                bands[range_band(distance_m(a[i, 2] - a[i, 0], a[i, 3] - a[i, 1], fr.W, fr.H))]["removed"] += 1
            for j in set(range(len(b))) - ub:
                c["added"] += 1
                bands[range_band(distance_m(b[j, 2] - b[j, 0], b[j, 3] - b[j, 1], fr.W, fr.H))]["added"] += 1
        rows.append({"clip": clip, "reviewed_in": after, **c})
        band_rows += [{"clip": clip, "band": k, **v} for k, v in bands.items()]

    df, bdf = pd.DataFrame(rows), pd.DataFrame(band_rows)
    tot = df.drop(columns=["clip", "reviewed_in"]).sum()
    df = pd.concat([df, pd.DataFrame([{"clip": "TOTAL", **tot.to_dict()}])], ignore_index=True)
    md = ["# Label edits: auto-label snapshot -> reviewed labels", "",
          "Generated by `scripts/label_edits.py` (do not edit by hand). Train/val clips: track review "
          "(`data/labels/clean/`); eval clips: box-level review in Label Studio (`data/labels/gt/`).",
          f"Per frame, auto and clean boxes are matched one-to-one by IoU (>= {args.match_iou}); "
          f"`fixed` = matched with IoU < {args.same_iou}; `removed` / `added` = unmatched auto / clean boxes. "
          "Added boxes come from SINGLE-MID boxes accepted in review and from gap interpolation "
          "(see `docs/decisions.md`) for train/val, and from manual boxes / resolved `check` boxes in Label Studio "
          "for eval. `ignore` = ignore regions in eval GT; `to_ignore` = auto boxes turned into ignore regions "
          "(not counted as removed). Review inputs: `docs/label_review/`.", "",
          df.to_markdown(index=False), "", "Per range band (band of the auto box for removed/fixed, of the clean box "
          "for added):", "", bdf.to_markdown(index=False), ""]
    # Eval GT fixes applied on top of the Label Studio export (docs/label_review/eval_gt_fixes.csv); their box
    # effects are already inside the counts above, this lists them explicitly.
    fx = []
    rel = args.labels_root / "gt" / "fixes_applied_relabel.csv"
    trk = args.labels_root / "gt" / "fixes_applied_tracks.csv"
    if rel.exists():
        r = pd.read_csv(rel)
        fx += [{"clip": c, "fix": f"relabel -> {t}", "count": len(g), "boxes": len(g)}
               for (c, t), g in r.groupby(["clip", "to"])]
    if trk.exists():
        t = pd.read_csv(trk)
        fx += [{"clip": c, "fix": a, "count": len(g), "boxes": int(g["boxes"].sum())}
               for (c, a), g in t.groupby(["clip", "action"])]
    if rel.exists() or trk.exists():
        md += ["## Eval GT fixes (`docs/label_review/eval_gt_fixes.csv`)", "",
               "Applied after the Label Studio export (`ls_import_gt.py`: relabel; `gt_tracks.py`: delete_track, "
               "merge_tracks). Box effects are included in the table above; merge_tracks changes track ids only.", "",
               pd.DataFrame(fx, columns=["clip", "fix", "count", "boxes"]).to_markdown(index=False)
               if fx else "No fixes applied.", ""]
    args.out.write_text("\n".join(md), encoding="utf-8")
    print(df.to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
