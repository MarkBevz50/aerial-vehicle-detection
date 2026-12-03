"""Convert the Label Studio export of the eval clips into GT label files.

Input:  data/labels/ls/eval_export.json (Export -> JSON, tasks made by scripts/ls_make_tasks.py)
Output: data/labels/gt/<clip>/<frame>.txt         YOLO format, `vehicle` boxes only (every frame has a file)
        data/labels/gt_ignore/<clip>/<frame>.txt  YOLO format, `ignore` regions
        data/labels/gt/<clip>.csv                 all boxes: frame, frame_idx, W, H, xyxy, label, region id, origin

GT fixes (docs/label_review/eval_gt_fixes.csv, applied on top of the export, so Label Studio need not be reopened):
    relabel,<clip>,<region_id>,vehicle|ignore|delete     applied here, before validation
    delete_track,<clip>,<track_id>                        applied by scripts/gt_tracks.py
    merge_tracks,<clip>,<track_a>,<track_b>               applied by scripts/gt_tracks.py
Applied relabels are logged to data/labels/gt/fixes_applied_relabel.csv; an unknown region id is an error.

Fails loudly (and lists every problem) if: a task has no annotation or more than one, an annotation was
cancelled (skipped), a `check` box remains, a box is rotated, a label is unknown, or a frame of a clip is missing.

Usage:
    python scripts/ls_import_gt.py
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

LABELS = {"vehicle", "ignore"}
ACTIONS = {"relabel": 4, "delete_track": 3, "merge_tracks": 4}  # action -> number of fields


def read_fixes(path: Path) -> list[dict]:
    """Parse the GT fixes file ('#' comments, blank lines allowed). Fails on malformed lines."""
    if not path.exists():
        return []
    fixes, bad = [], []
    for n, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        f = [x.strip() for x in ln.split(",")]
        if f[0] not in ACTIONS or len(f) != ACTIONS[f[0]]:
            bad.append(f"line {n}: {ln!r}")
            continue
        if f[0] == "relabel" and f[3] not in ("vehicle", "ignore", "delete"):
            bad.append(f"line {n}: bad label {f[3]!r}")
            continue
        try:
            fix = {"line": n, "action": f[0], "clip": f[1]}
            if f[0] == "relabel":
                fix.update(region_id=f[2], label=f[3])
            else:
                fix.update(track_a=int(f[2]), track_b=int(f[3]) if f[0] == "merge_tracks" else None)
        except ValueError:
            bad.append(f"line {n}: track ids must be integers: {ln!r}")
            continue
        fixes.append(fix)
    if bad:
        raise SystemExit(f"ERROR: malformed lines in {path}:\n  " + "\n  ".join(bad))
    return fixes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, default=Path("data") / "labels" / "ls" / "eval_export.json")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--out-root", type=Path, default=Path("data") / "labels")
    ap.add_argument("--fixes", type=Path, default=Path("docs") / "label_review" / "eval_gt_fixes.csv")
    args = ap.parse_args()

    tasks = json.loads(args.export.read_text(encoding="utf-8"))
    relabel = {(f["clip"], f["region_id"]): f for f in read_fixes(args.fixes) if f["action"] == "relabel"}
    applied = []
    rows, problems = [], []
    for t in tasks:
        d = t["data"]
        where = f"LS #{t.get('inner_id', t['id'])} {d['frame']}"
        anns = [a for a in t["annotations"] if not a.get("was_cancelled")]
        if any(a.get("was_cancelled") for a in t["annotations"]):
            problems.append(f"{where}: annotation was cancelled (skipped)")
        if len(anns) != 1:
            problems.append(f"{where}: {len(anns)} submitted annotations (need exactly 1)")
            continue
        for r in anns[0]["result"]:
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            lab = v["rectanglelabels"][0] if v.get("rectanglelabels") else None
            fix = relabel.get((d["clip"], r.get("id")))
            if fix:
                applied.append({"line": fix["line"], "clip": d["clip"], "frame": d["frame"],
                                "region_id": r.get("id"), "from": lab, "to": fix["label"]})
                if fix["label"] == "delete":
                    continue
                lab = fix["label"]
            if lab == "check":
                problems.append(f"{where}: unresolved 'check' box {r.get('id')}")
            elif lab not in LABELS:
                problems.append(f"{where}: unknown label {lab!r} on {r.get('id')}")
            if v.get("rotation", 0):
                problems.append(f"{where}: rotated box {r.get('id')}")
            W, H = r["original_width"], r["original_height"]
            if (W, H) != (d["W"], d["H"]):
                problems.append(f"{where}: image size {W}x{H} != task {d['W']}x{d['H']}")
            x1, y1 = v["x"] / 100 * W, v["y"] / 100 * H
            rows.append({"clip": d["clip"], "frame": d["frame"], "frame_idx": d["frame_idx"], "W": W, "H": H,
                         "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x1 + v["width"] / 100 * W, 1),
                         "y2": round(y1 + v["height"] / 100 * H, 1), "label": lab, "region_id": r.get("id"),
                         "origin": r.get("origin", "")})

    done = {(a["clip"], a["region_id"]) for a in applied}
    for key, f in relabel.items():
        if key not in done:
            problems.append(f"fixes line {f['line']}: region {key[1]!r} not found in clip {key[0]!r}")
    man = pd.read_csv(args.manifest, dtype={"clip": str})
    clips = sorted({t["data"]["clip"] for t in tasks})
    seen = {t["data"]["frame"] for t in tasks}
    for c in clips:
        missing = [Path(p).stem for p in man.loc[man["clip"] == c, "path"] if Path(p).stem not in seen]
        if missing:
            problems.append(f"{c}: {len(missing)} frames have no task, e.g. {missing[:3]}")
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"ERROR: {len(problems)} problem(s) in {args.export}; fix them in Label Studio "
                         f"(re-export) or in {args.fixes}, then run again. Nothing was written.")

    df = pd.DataFrame(rows)
    for c in clips:
        frames = man[man["clip"] == c].sort_values("frame_idx")
        for sub, lab in (("gt", "vehicle"), ("gt_ignore", "ignore")):
            out = args.out_root / sub / c
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            sel = df[(df["clip"] == c) & (df["label"] == lab)]
            by_frame = {k: g for k, g in sel.groupby("frame")}
            for fr in frames.itertuples():
                g = by_frame.get(Path(fr.path).stem)
                lines = [] if g is None else [
                    f"0 {(r.x1 + r.x2) / 2 / r.W:.6f} {(r.y1 + r.y2) / 2 / r.H:.6f} "
                    f"{(r.x2 - r.x1) / r.W:.6f} {(r.y2 - r.y1) / r.H:.6f}" for r in g.itertuples()]
                (out / f"{Path(fr.path).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                               encoding="utf-8")
        df[df["clip"] == c].to_csv(args.out_root / "gt" / f"{c}.csv", index=False)
    pd.DataFrame(applied, columns=["line", "clip", "frame", "region_id", "from", "to"]).to_csv(
        args.out_root / "gt" / "fixes_applied_relabel.csv", index=False)
    print(f"relabel fixes applied: {len(applied)}")
    print(df.groupby(["clip", "label"]).size().unstack(fill_value=0).to_string())
    print(df.groupby(["clip", "origin"]).size().unstack(fill_value=0).to_string())
    print(f"-> {args.out_root / 'gt'}, {args.out_root / 'gt_ignore'}")


if __name__ == "__main__":
    main()
