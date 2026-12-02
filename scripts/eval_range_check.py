"""Data-coverage check: does the eval clip contain vehicles in both range bands?

Runs COCO yolo11x (car/truck/bus/motorcycle -> vehicle) with SAHI slicing on ~N evenly spaced
eval frames, converts every box to a distance (src/geometry.py) and reports counts per band.
This is a coverage check ONLY: nothing from it is used to choose models, thresholds or settings.

Outputs:
    docs/figures/range_check/eval_distance_hist.png   histogram of distances
    docs/figures/range_check/sample_<k>.jpg           4 frames with boxes + distance labels
    runs/range_check/detections.csv                   all boxes (git-ignored)

Usage:
    python scripts/eval_range_check.py [--n-frames 30] [--conf 0.3] [--slice 1280]
"""
import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import BANDS, FOV_LONG_DEG, distance_m, range_band  # noqa: E402

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}
BAND_BGR = {"0-200": (80, 200, 60), "200-400": (0, 165, 255), ">400": (220, 60, 220)}


def load_model(weights: Path, conf: float, slice_size: int, device: str):
    from sahi import AutoDetectionModel
    from ultralytics.utils.downloads import attempt_download_asset

    weights.parent.mkdir(parents=True, exist_ok=True)
    attempt_download_asset(str(weights))
    # image_size = slice size, so each 1280 slice is inferred at full resolution (not shrunk to 640).
    return AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(weights),
                                              confidence_threshold=conf, device=device,
                                              image_size=slice_size)


def detect(model, img_rgb: np.ndarray, slice_size: int, overlap: float) -> list[dict]:
    from sahi.predict import get_sliced_prediction

    res = get_sliced_prediction(img_rgb, model, slice_height=slice_size, slice_width=slice_size,
                                overlap_height_ratio=overlap, overlap_width_ratio=overlap,
                                perform_standard_pred=True, postprocess_type="NMS",
                                postprocess_match_metric="IOS", postprocess_match_threshold=0.5,
                                postprocess_class_agnostic=True, verbose=0)
    out = []
    for p in res.object_prediction_list:
        if p.category.name not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = p.bbox.to_xyxy()
        out.append({"cls": p.category.name, "conf": float(p.score.value),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


def draw(img_bgr: np.ndarray, dets: list[dict], out_path: Path, long_side: int = 1600) -> None:
    img = img_bgr.copy()
    th = max(2, round(max(img.shape[:2]) / 900))
    for d in dets:
        p1, p2 = (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"]))
        color = BAND_BGR[d["band"]]
        cv2.rectangle(img, p1, p2, color, th)
        cv2.putText(img, f"{d['dist_m']:.0f}m", (p1[0], max(p1[1] - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, color, th, cv2.LINE_AA)
    s = long_side / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def histogram(dists: list[float], counts: Counter, out_path: Path) -> None:
    upper = max(600.0, min(max(dists) * 1.05, 1500.0)) if dists else 600.0
    over = sum(d > upper for d in dists)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.hist(np.clip(dists, 0, upper), bins=np.arange(0, upper + 25, 25), color="#3B6FB6",
            edgecolor="white", linewidth=1.5)
    for edge in (200, 400):
        ax.axvline(edge, color="#555555", linestyle="--", linewidth=1)
    ymax = ax.get_ylim()[1]
    for lo, hi, name in BANDS:
        xc = (lo + min(hi, upper)) / 2
        ax.text(xc, ymax * 0.95, f"{name} m\nn = {counts.get(name, 0)}", ha="center", va="top",
                fontsize=9, color="#333333")
    ax.set_xlim(0, upper)
    ax.set_xlabel(f"estimated distance, m (L_car = 4.5 m, FOV_long = {FOV_LONG_DEG:.0f} deg)")
    ax.set_ylabel("vehicle boxes")
    title = "Eval clip: distance of COCO-detected vehicles (coverage check)"
    if over:
        title += f"  [{over} boxes > {upper:.0f} m clipped into last bin]"
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--weights", type=Path, default=Path("weights") / "pretrained" / "yolo11x.pt")
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--slice", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fig-dir", type=Path, default=Path("docs") / "figures" / "range_check")
    ap.add_argument("--run-dir", type=Path, default=Path("runs") / "range_check")
    args = ap.parse_args()

    t0 = time.perf_counter()
    with args.manifest.open(newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == "eval"]
    if not frames:
        raise SystemExit(f"ERROR: no eval frames in {args.manifest}; run scripts/extract_frames.py first")
    frames.sort(key=lambda r: int(r["frame_idx"]))
    idx = np.unique(np.linspace(0, len(frames) - 1, min(args.n_frames, len(frames))).round().astype(int))
    picked = [frames[i] for i in idx]
    sample_ids = set(np.linspace(0, len(picked) - 1, 4).round().astype(int).tolist())

    model = load_model(args.weights, args.conf, args.slice, args.device)
    t_load = time.perf_counter()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    all_dets, frames_with = [], Counter()
    for k, r in enumerate(picked):
        img_bgr = cv2.imread(r["path"])
        h, w = img_bgr.shape[:2]
        dets = detect(model, cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), args.slice, args.overlap)
        for d in dets:
            d["dist_m"] = distance_m(d["x2"] - d["x1"], d["y2"] - d["y1"], w, h)
            d["band"] = range_band(d["dist_m"])
            d.update(frame_idx=int(r["frame_idx"]), timestamp_s=float(r["timestamp_s"]),
                     long_px=max(d["x2"] - d["x1"], d["y2"] - d["y1"]))
        for band in {d["band"] for d in dets}:
            frames_with[band] += 1
        all_dets += dets
        if k in sample_ids:
            draw(img_bgr, dets, args.fig_dir / f"sample_{r['frame_idx']}.jpg")
    t_det = time.perf_counter()

    cols = ["frame_idx", "timestamp_s", "cls", "conf", "x1", "y1", "x2", "y2", "long_px", "dist_m", "band"]
    with (args.run_dir / "detections.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(all_dets)

    counts = Counter(d["band"] for d in all_dets)
    histogram([d["dist_m"] for d in all_dets], counts, args.fig_dir / "eval_distance_hist.png")

    print(f"Eval frames checked: {len(picked)} of {len(frames)} (t = {picked[0]['timestamp_s']}..{picked[-1]['timestamp_s']} s)")
    print(f"Vehicle boxes: {len(all_dets)}  (conf >= {args.conf}, classes {sorted(VEHICLE_CLASSES)})")
    print(f"{'band':8} {'boxes':>6} {'frames':>7} {'long_px min..max':>17}")
    for _, _, name in BANDS:
        px = [d["long_px"] for d in all_dets if d["band"] == name]
        rng = f"{min(px):.0f}..{max(px):.0f}" if px else "-"
        print(f"{name:8} {counts.get(name, 0):6d} {frames_with.get(name, 0):7d} {rng:>17}")
    print(f"Classes: {dict(Counter(d['cls'] for d in all_dets))}")
    print(f"Outputs: {args.fig_dir}/eval_distance_hist.png, 4 samples; {args.run_dir}/detections.csv")
    print(f"Time: model load {t_load - t0:.1f}s, detection {t_det - t_load:.1f}s "
          f"({(t_det - t_load) / len(picked):.2f}s/frame), total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
