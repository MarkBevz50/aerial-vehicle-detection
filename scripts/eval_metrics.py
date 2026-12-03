"""Per-range-band detection metrics from saved predictions (scripts/predict.py) against reviewed labels.

GT by clip role (configs/clips.yaml):
    train / val  data/labels/clean/<clip>.csv          (track review; track_id from scripts/track_labels.py)
    eval         data/labels/gt/<clip>_tracked.csv     (Label Studio GT + fixes; track_id from scripts/gt_tracks.py)
                 + `ignore` regions from data/labels/gt/<clip>.csv
Band of a box = src/geometry.py range band of its size in the full frame.

Matching (per frame, per IoU threshold): predictions in descending score order, each takes the unmatched GT box
with the highest IoU >= thr, one-to-one, against ALL GT boxes (> 400 m included). Then:
    TP in band b       prediction matched to a GT box of band b (band of the GT)
    FN in band b       GT box of band b left unmatched; ignore regions are never FN
    FP in band b       unmatched prediction whose OWN box size is in band b; unmatched predictions overlapping an
                       ignore region (IoU >= 0.5 or intersection / smaller box >= 0.5) are neither TP nor FP;
                       predictions matched to > 400 m GT and unmatched > 400 m predictions are not counted
Metrics per band (0-200, 200-400, and 0-400 = both):
    detection rate = TP / (TP + FN), precision = TP / (TP + FP), F1
    false alarms / min = FP * 60 * fps / N_frames   (fps = extraction fps of the clip, manifest)
    time to first detection: per GT track (band = band of its first box), (first frame with a matched box of the
        track - first frame of the track) / fps; median over detected tracks; never-detected tracks are counted;
        also reported only for tracks entering after the first frame of the clip (tracks visible in frame 0 are
        left-censored: their true first appearance is unknown)
    AP (bonus): area under the precision envelope of the score-ranked TP/FP list of the band (all-point),
        all saved predictions (score >= min_conf); "mAP@0.5" = AP at IoU 0.5 (one class)
--with-far adds a > 400 m band (TP = matched to > 400 m GT, FP = unmatched > 400 m predictions), for val diagnostics.
Reported per clip and pooled (counts summed; FA/min over the summed duration; TTFD median over all tracks).

--sweep-conf: choose the operating threshold = score that maximises F1 over 0-400 m at IoU 0.5 (pooled over the
given clips). Refused on eval clips (hard rule 1).

Usage:
    python scripts/eval_metrics.py --preds-dir runs/clean/preds --clips B --sweep-conf
    python scripts/eval_metrics.py --preds-dir runs/clean/preds --clips B --out runs/clean/val_metrics.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import distance_m, range_band  # noqa: E402

REPORT = {"0-200": ["0-200"], "200-400": ["200-400"], "0-400": ["0-200", "200-400"]}


def box_iou(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU and intersection / smaller-box area, (len(a), len(b))."""
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return (inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9),
            inter / np.maximum(np.minimum(aa[:, None], ab[None, :]), 1e-9))


def load_clip(clip: str, role: str, args, man: pd.DataFrame) -> dict:
    frames = man[man["clip"] == clip].sort_values("frame_idx")
    W, H, fps = int(frames["W"].iloc[0]), int(frames["H"].iloc[0]), float(frames["extract_fps"].iloc[0])
    root = args.labels_root
    if role == "eval":
        gt = pd.read_csv(root / "gt" / f"{clip}_tracked.csv")
        raw = pd.read_csv(root / "gt" / f"{clip}.csv")
        ign = raw[raw["label"] == "ignore"]
    else:
        gt = pd.read_csv(root / "clean" / f"{clip}.csv")
        ign = gt.iloc[0:0]
    if gt["track_id"].isna().any():
        raise SystemExit(f"ERROR: {clip}: GT boxes without track_id")
    preds = pd.read_csv(args.preds_dir / f"{clip}.csv")
    band = lambda d: [range_band(distance_m(r.x2 - r.x1, r.y2 - r.y1, W, H)) for r in d.itertuples()]  # noqa: E731
    gt = gt.assign(band=band(gt), track_id=gt["track_id"].astype(int))
    preds = preds.assign(band=band(preds))
    return {"clip": clip, "frames": frames, "fps": fps, "gt": gt, "ign": ign, "preds": preds}


def match(c: dict, thr: float) -> pd.DataFrame:
    """Predictions + gt_row (index into c["gt"], -1 = unmatched), gt_band, ignored."""
    xy = ["x1", "y1", "x2", "y2"]
    gt_by = {k: g for k, g in c["gt"].groupby("frame_idx")}
    ign_by = {k: g for k, g in c["ign"].groupby("frame_idx")}
    out = []
    for fidx, p in c["preds"].groupby("frame_idx"):
        p = p.sort_values("conf", ascending=False)
        g = gt_by.get(fidx)
        gb = g[xy].to_numpy(float) if g is not None else np.zeros((0, 4))
        pb = p[xy].to_numpy(float)
        iou = box_iou(pb, gb)[0] if len(gb) else np.zeros((len(pb), 0))
        used, gt_row = set(), []
        for i in range(len(pb)):
            cand = [j for j in np.flatnonzero(iou[i] >= thr) if j not in used]
            j_best = max(cand, key=lambda j: iou[i, j]) if cand else -1
            if j_best >= 0:
                used.add(j_best)
            gt_row.append(int(g.index[j_best]) if j_best >= 0 else -1)
        ignored = np.zeros(len(pb), bool)
        ig = ign_by.get(fidx)
        if ig is not None:
            iu, ios = box_iou(pb, ig[xy].to_numpy(float))
            ignored = ((iu >= 0.5) | (ios >= 0.5)).any(axis=1)
        p = p.assign(gt_row=gt_row)
        p["ignored"] = ignored & (p["gt_row"] < 0)
        out.append(p)
    p = pd.concat(out) if out else c["preds"].assign(gt_row=[], ignored=[])
    p["gt_band"] = p["gt_row"].map(lambda r: c["gt"].at[r, "band"] if r >= 0 else None)
    return p


def ap_score(conf: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-conf, kind="stable")
    ctp = np.cumsum(tp[o])
    rec = np.concatenate([[0], ctp / n_gt, [ctp[-1] / n_gt if len(ctp) else 0]])
    prec = np.concatenate([[1], ctp / np.arange(1, len(ctp) + 1), [0]])
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(rec) * prec[1:]))


def band_metrics(items: list[tuple[dict, pd.DataFrame]], conf: float, bands: list[str]) -> dict:
    """items: [(clip dict, matched preds)]; counts pooled over items."""
    tp = fp = n_gt = n_frames = 0
    seconds, ttfd, never, n_tracks = 0.0, [], 0, 0
    ttfd_e, never_e, n_tracks_e = [], 0, 0  # tracks entering after the first frame of the clip
    ap_conf, ap_tp = [], []
    for c, p in items:
        gt = c["gt"]
        in_b = gt["band"].isin(bands)
        n_gt += int(in_b.sum())
        n_frames += len(c["frames"])
        seconds += len(c["frames"]) / c["fps"]
        is_tp = (p["gt_row"] >= 0) & p["gt_band"].isin(bands)
        is_fp = (p["gt_row"] < 0) & ~p["ignored"] & p["band"].isin(bands)
        ap_conf.append(p.loc[is_tp | is_fp, "conf"].to_numpy())
        ap_tp.append(is_tp[is_tp | is_fp].to_numpy())
        sel = p["conf"] >= conf
        tp += int((is_tp & sel).sum())
        fp += int((is_fp & sel).sum())
        # time to first detection, band of the track = band of its first box
        hit = set(p.loc[sel & (p["gt_row"] >= 0), "gt_row"])
        f_first = int(c["frames"]["frame_idx"].min())
        for _, g in gt.sort_values("frame_idx").groupby("track_id"):
            if g["band"].iloc[0] not in bands:
                continue
            enters = int(g["frame_idx"].iloc[0]) > f_first
            n_tracks += 1
            n_tracks_e += enters
            det = g.loc[g.index.isin(hit), "frame_idx"]
            if det.empty:
                never += 1
                never_e += enters
            else:
                t = (det.min() - g["frame_idx"].iloc[0]) / c["fps"]
                ttfd.append(t)
                if enters:
                    ttfd_e.append(t)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    dr = tp / n_gt if n_gt else float("nan")
    f1 = 2 * prec * dr / (prec + dr) if tp else 0.0
    return {"frames": n_frames, "gt": n_gt, "tp": tp, "fn": n_gt - tp, "fp": fp,
            "det_rate": dr, "precision": prec, "f1": f1, "fa_per_min": fp * 60 / seconds,
            "ap": ap_score(np.concatenate(ap_conf), np.concatenate(ap_tp), n_gt),
            "tracks": n_tracks, "tracks_detected": n_tracks - never, "tracks_never": never,
            "ttfd_median_s": float(np.median(ttfd)) if ttfd else float("nan"),
            "tracks_enter": n_tracks_e, "tracks_enter_never": never_e,
            "ttfd_enter_median_s": float(np.median(ttfd_e)) if ttfd_e else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--clips", nargs="+", default=["B"])
    ap.add_argument("--config", type=Path, default=Path("configs") / "inference.yaml")
    ap.add_argument("--conf", type=float, default=None, help="override the operating threshold of the config")
    ap.add_argument("--ious", type=float, nargs="+", default=[0.5, 0.3])
    ap.add_argument("--with-far", action="store_true", help="also report the > 400 m band (val diagnostics)")
    ap.add_argument("--sweep-conf", action="store_true", help="pick conf = argmax F1 (0-400 m, IoU 0.5)")
    ap.add_argument("--labels-root", type=Path, default=Path("data") / "labels")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--out", type=Path, default=None, help="CSV with all rows (default <preds-dir>/metrics.csv)")
    args = ap.parse_args()

    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    man = pd.read_csv(args.manifest, dtype={"clip": str})
    clips = [load_clip(c, roles[c], args, man) for c in args.clips]

    if args.sweep_conf:
        ev = [c for c in args.clips if roles[c] == "eval"]
        if ev:
            raise SystemExit(f"ERROR: conf sweep on eval clips {ev} is forbidden (hard rule 1)")
        items = [(c, match(c, 0.5)) for c in clips]
        rows = [{"conf": round(t, 2), **band_metrics(items, t, REPORT["0-400"])}
                for t in np.arange(0.01, 0.96, 0.01)]
        s = pd.DataFrame(rows)
        best = s.loc[s["f1"].idxmax()]
        print(s.iloc[::5][["conf", "tp", "fp", "fn", "det_rate", "precision", "f1"]].round(3).to_string(index=False))
        print(f"best F1 (0-400 m, IoU 0.5, clips {args.clips}): conf {best['conf']:.2f}  F1 {best['f1']:.3f}  "
              f"DR {best['det_rate']:.3f}  P {best['precision']:.3f}")
        s.to_csv(args.preds_dir / "conf_sweep.csv", index=False)
        return

    conf = args.conf if args.conf is not None else yaml.safe_load(args.config.read_text(encoding="utf-8"))["conf"]
    rows = []
    for thr in args.ious:
        matched = [(c, match(c, thr)) for c in clips]
        groups = [(c["clip"], [(c, p)]) for c, p in matched] + ([("pooled", matched)] if len(matched) > 1 else [])
        for name, items in groups:
            for b, bl in {**REPORT, **({">400": [">400"]} if args.with_far else {})}.items():
                rows.append({"clip": name, "iou": thr, "band": b, "conf": conf, **band_metrics(items, conf, bl)})
    df = pd.DataFrame(rows)
    out = args.out or args.preds_dir / "metrics.csv"
    df.to_csv(out, index=False)
    show = ["clip", "iou", "band", "gt", "tp", "fp", "det_rate", "precision", "f1", "fa_per_min", "ap",
            "tracks", "tracks_never", "ttfd_median_s"]
    print(f"conf {conf}")
    print(df[show].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
