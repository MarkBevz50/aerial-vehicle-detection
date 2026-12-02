"""Merge the two auto-labelers into "before review" labels + a review queue.

Policy (same rules for every clip, eval included; see docs/decisions.md, "Label policy"):
    AGREE        yolo and owlv2 boxes match (IoU >= --match-iou), each score >= --agree-min -> accept
                 (box = mean of the two boxes, score = max)
    SINGLE-HIGH  unmatched yolo >= --yolo-high or unmatched owlv2 >= --owl-high -> accept, LOW-priority review
    SINGLE-MID   unmatched yolo in [--yolo-mid, --yolo-high) or owlv2 in [--owl-mid, --owl-high)
                 -> NOT in labels, HIGH-priority review on val/eval clips; on train clips dropped by policy
                 (DROP-MID, review budget)
    below        dropped, written to hints/ for the missed-vehicle search
Extra HIGH-priority flags on accepted boxes:
    far       implied distance > --max-dist m (src/geometry.py); SINGLE-HIGH only (AGREE far boxes are trusted)
    aspect    long/short box side > --max-aspect
    size_row  box long side differs by more than --size-ratio x from the median long side of accepted
              boxes in the same horizontal strip of the clip (same image row ~ same range)
    overlap   IoS > --overlap-ios with an accepted box ranked higher (AGREE first, then by score)

Inputs:  <raw-dir>/{yolo,owlv2}/<clip>.jsonl  (scripts/autolabel.py), clip roles from configs/clips.yaml
Outputs: <out-dir>/auto/<clip>/<frame>.txt   YOLO format, class 0 = vehicle (accepted boxes; the
                                             "before review" snapshot - never overwritten without --force)
         <out-dir>/boxes/<clip>.csv          every accepted + queued box (input for scripts/track_labels.py)
         <out-dir>/queue/<clip>.csv          review items only (priority LOW/HIGH)
         <out-dir>/hints/<clip>.csv          dropped candidates (incl. DROP-MID on train clips)
         <out-dir>/auto/merge_summary.csv    per-clip counts

Usage:
    python scripts/merge_labels.py
    python scripts/merge_labels.py --raw-dir data/labels/raw_pilot --out-dir <scratch> --clips A B C D
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import distance_m, range_band  # noqa: E402

BACKENDS = ("yolo", "owlv2")
ACCEPTED = ("AGREE", "SINGLE-HIGH")
COLS = ["box_id", "clip", "frame", "frame_idx", "W", "H", "x1", "y1", "x2", "y2", "score", "yolo_score",
        "owl_score", "source", "decision", "in_labels", "dist_m", "band", "reasons", "priority"]


def load_raw(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise SystemExit(f"ERROR: missing raw labels {path}")
    with path.open(encoding="utf-8") as f:
        return {r["frame"]: r for r in map(json.loads, f)}


def to_arrays(boxes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return (np.array([b["xyxy"] for b in boxes], np.float32), np.array([b["score"] for b in boxes], np.float32))


def pairwise(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU and IoS (intersection over the smaller box) matrices, shape (len(a), len(b))."""
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iou = inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    ios = inter / np.maximum(np.minimum(area_a[:, None], area_b[None, :]), 1e-6)
    return iou, ios


def greedy_match(iou: np.ndarray, thr: float) -> list[tuple[int, int]]:
    """One-to-one matching, highest IoU first."""
    pairs, used_a, used_b = [], set(), set()
    for k in np.argsort(-iou, axis=None):
        i, j = np.unravel_index(k, iou.shape)
        if iou[i, j] < thr:
            break
        if i not in used_a and j not in used_b:
            pairs.append((int(i), int(j)))
            used_a.add(i)
            used_b.add(j)
    return pairs


def classify_frame(yb, ys, ob, os_, args, train: bool) -> list[dict]:
    """All candidates of one frame with a decision: AGREE / SINGLE-HIGH / SINGLE-MID / DROP-MID / DROP."""
    ya, oa = np.flatnonzero(ys >= args.agree_min), np.flatnonzero(os_ >= args.agree_min)
    pairs = []
    if len(ya) and len(oa):
        iou, _ = pairwise(yb[ya], ob[oa])
        pairs = [(ya[i], oa[j]) for i, j in greedy_match(iou, args.match_iou)]
    y_used, o_used = {p[0] for p in pairs}, {p[1] for p in pairs}

    items = [{"xyxy": (yb[i] + ob[j]) / 2, "score": float(max(ys[i], os_[j])), "yolo_score": float(ys[i]),
              "owl_score": float(os_[j]), "source": "both", "decision": "AGREE"} for i, j in pairs]
    for src, boxes, scores, used, hi, mid in (("yolo", yb, ys, y_used, args.yolo_high, args.yolo_mid),
                                              ("owlv2", ob, os_, o_used, args.owl_high, args.owl_mid)):
        for i in range(len(scores)):
            if i in used:
                continue
            s = float(scores[i])
            dec = "SINGLE-HIGH" if s >= hi else ("DROP-MID" if train else "SINGLE-MID") if s >= mid else "DROP"
            items.append({"xyxy": boxes[i].copy(), "score": s,
                          "yolo_score": s if src == "yolo" else np.nan,
                          "owl_score": s if src == "owlv2" else np.nan, "source": src, "decision": dec})
    return items


def add_flags(items: list[dict], W: int, H: int, args) -> None:
    """Distance for every item; far/aspect/overlap flags on accepted boxes (size_row is added per clip)."""
    for it in items:
        x1, y1, x2, y2 = it["xyxy"]
        w, h = x2 - x1, y2 - y1
        it["dist_m"], it["L_px"], it["cy_rel"], it["flags"] = distance_m(w, h, W, H), max(w, h), (y1 + y2) / 2 / H, []
    kept = [it for it in items if it["decision"] in ACCEPTED]
    # Rank: AGREE first, then score; a lower-ranked accepted box mostly inside a higher one is flagged.
    kept.sort(key=lambda it: (it["decision"] != "AGREE", -it["score"]))
    if len(kept) > 1:
        xy = np.stack([it["xyxy"] for it in kept])
        _, ios = pairwise(xy, xy)
    for r, it in enumerate(kept):
        x1, y1, x2, y2 = it["xyxy"]
        w, h = x2 - x1, y2 - y1
        if it["decision"] != "AGREE" and it["dist_m"] > args.max_dist:
            it["flags"].append("far")
        if max(w, h) / max(min(w, h), 1e-6) > args.max_aspect:
            it["flags"].append("aspect")
        if r > 0 and (ios[r, :r] > args.overlap_ios).any():
            it["flags"].append("overlap")


def flag_size_by_row(kept: list[dict], args) -> None:
    """Flag boxes whose long side does not fit the median of accepted boxes in the same image strip."""
    if not kept:
        return
    L = np.array([it["L_px"] for it in kept])
    strip = np.minimum((np.array([it["cy_rel"] for it in kept]) * args.row_bins).astype(int), args.row_bins - 1)
    clip_med = float(np.median(L))
    med = {s: float(np.median(L[strip == s])) if (strip == s).sum() >= args.row_min_boxes else clip_med
           for s in np.unique(strip)}
    for it, l_px, s in zip(kept, L, strip):
        ratio = l_px / med[s]
        if ratio > args.size_ratio or ratio < 1 / args.size_ratio:
            it["flags"].append("size_row")


def priority_of(it: dict) -> tuple[str, list[str]]:
    if it["decision"] == "SINGLE-MID":
        return "HIGH", ["single_mid"]
    if it["decision"] in ACCEPTED and it["flags"]:
        return "HIGH", it["flags"]
    if it["decision"] == "SINGLE-HIGH":
        return "LOW", ["single_high"]
    return "NONE", []


def yolo_line(xyxy: np.ndarray, W: int, H: int) -> str:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    return f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def clip_roles(path: Path) -> dict[str, str]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {k: v["role"] for k, v in cfg["clips"].items()}


def process_clip(clip: str, role: str, args) -> dict:
    raw = {b: load_raw(args.raw_dir / b / f"{clip}.jsonl") for b in BACKENDS}
    if raw["yolo"].keys() != raw["owlv2"].keys():
        raise SystemExit(f"ERROR: {clip}: yolo and owlv2 cover different frames")

    auto_dir = args.out_dir / "auto" / clip
    if auto_dir.exists() and any(auto_dir.iterdir()) and not args.force:
        raise SystemExit(f"ERROR: {auto_dir} already exists (the pre-review snapshot is never overwritten); "
                         "use --force only if review has not started")
    auto_dir.mkdir(parents=True, exist_ok=True)
    for old in auto_dir.glob("*.txt"):
        old.unlink()

    frames = {}
    for name in sorted(raw["yolo"]):
        ry, ro = raw["yolo"][name], raw["owlv2"][name]
        items = classify_frame(*to_arrays(ry["boxes"]), *to_arrays(ro["boxes"]), args, train=role == "train")
        add_flags(items, ry["W"], ry["H"], args)
        frames[name] = (ry["frame_idx"], ry["W"], ry["H"], items)
    flag_size_by_row([it for *_, its in frames.values() for it in its if it["decision"] in ACCEPTED], args)

    boxes, hints = [], []
    for name, (fidx, W, H, items) in frames.items():
        lines = []
        for it in items:
            prio, reasons = priority_of(it)
            x1, y1, x2, y2 = (round(float(v), 1) for v in it["xyxy"])
            row = {"box_id": len(boxes) + len(hints), "clip": clip, "frame": name, "frame_idx": fidx, "W": W, "H": H,
                   "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": round(it["score"], 4),
                   "yolo_score": round(it["yolo_score"], 4), "owl_score": round(it["owl_score"], 4),
                   "source": it["source"], "decision": it["decision"], "in_labels": it["decision"] in ACCEPTED,
                   "dist_m": round(it["dist_m"], 1), "band": range_band(it["dist_m"]),
                   "reasons": ";".join(reasons), "priority": prio}
            if it["decision"] in ACCEPTED:
                lines.append(yolo_line(it["xyxy"], W, H))
            (boxes if it["decision"] in (*ACCEPTED, "SINGLE-MID") else hints).append(row)
        (auto_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    bdf = pd.DataFrame(boxes, columns=COLS)
    qdf = bdf[bdf["priority"] != "NONE"].copy()
    qdf["_p"] = (qdf["priority"] != "HIGH").astype(int)
    qdf = qdf.sort_values(["_p", "frame_idx", "x1"]).drop(columns="_p")
    hdf = pd.DataFrame(hints, columns=COLS).drop(columns=["reasons", "priority", "in_labels"])
    for sub, df in (("boxes", bdf), ("queue", qdf), ("hints", hdf)):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_dir / sub / f"{clip}.csv", index=False)

    dec = pd.concat([bdf["decision"], hdf["decision"]]).value_counts()
    reasons = qdf["reasons"].str.split(";").explode().value_counts()
    n_high = int((qdf["priority"] == "HIGH").sum())
    return {"clip": clip, "role": role, "frames": len(frames), "agree": int(dec.get("AGREE", 0)),
            "single_high": int(dec.get("SINGLE-HIGH", 0)), "accepted": int(bdf["in_labels"].sum()),
            "queue_high": n_high, "queue_low": int((qdf["priority"] == "LOW").sum()),
            "single_mid": int(dec.get("SINGLE-MID", 0)), "drop_mid": int(dec.get("DROP-MID", 0)),
            "dropped": int(dec.get("DROP", 0)),
            **{f"flag_{k}": int(reasons.get(k, 0)) for k in ("far", "aspect", "size_row", "overlap")},
            "review_min_high_boxes": round(n_high * args.sec_per_high / 60, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["A", "B", "C", "D", "eval", "eval2"])
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--raw-dir", type=Path, default=Path("data") / "labels" / "raw")
    ap.add_argument("--out-dir", type=Path, default=Path("data") / "labels")
    ap.add_argument("--match-iou", type=float, default=0.3)
    ap.add_argument("--agree-min", type=float, default=0.10)
    ap.add_argument("--yolo-high", type=float, default=0.40)
    ap.add_argument("--yolo-mid", type=float, default=0.15)
    ap.add_argument("--owl-high", type=float, default=0.30)
    ap.add_argument("--owl-mid", type=float, default=0.25)
    ap.add_argument("--max-dist", type=float, default=450.0, help="flag non-AGREE boxes farther than this (m)")
    ap.add_argument("--max-aspect", type=float, default=3.0)
    ap.add_argument("--size-ratio", type=float, default=3.0, help="flag if L_px / strip median > x or < 1/x")
    ap.add_argument("--row-bins", type=int, default=8, help="horizontal strips for the size_row check")
    ap.add_argument("--row-min-boxes", type=int, default=10, help="fewer boxes in a strip -> use clip median")
    ap.add_argument("--overlap-ios", type=float, default=0.5)
    ap.add_argument("--sec-per-high", type=float, default=5.0, help="review time estimate per HIGH box")
    ap.add_argument("--force", action="store_true", help="overwrite existing auto/ snapshot")
    args = ap.parse_args()

    t0 = time.perf_counter()
    roles = clip_roles(args.clips_cfg)
    missing = [c for c in args.clips if c not in roles]
    if missing:
        raise SystemExit(f"ERROR: clips not in {args.clips_cfg}: {missing}")
    df = pd.DataFrame([process_clip(c, roles[c], args) for c in args.clips])
    tot = df.drop(columns=["clip", "role"]).sum(numeric_only=True)
    df = pd.concat([df, pd.DataFrame([{"clip": "TOTAL", "role": "", **tot.to_dict()}])], ignore_index=True)
    int_cols = [k for k in df.columns if k not in ("clip", "role", "review_min_high_boxes")]
    df[int_cols] = df[int_cols].astype(int)
    df.to_csv(args.out_dir / "auto" / "merge_summary.csv", index=False)

    print(df[["clip", "role", "frames", "agree", "single_high", "accepted", "queue_high", "queue_low",
              "drop_mid", "dropped"]].to_string(index=False))
    print("\nHIGH-queue reasons (boxes):")
    print(df[["clip", "single_mid", "flag_far", "flag_aspect", "flag_size_row", "flag_overlap",
              "review_min_high_boxes"]].to_string(index=False))
    print(f"\n-> {args.out_dir / 'auto'}, boxes/, queue/, hints/ ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
