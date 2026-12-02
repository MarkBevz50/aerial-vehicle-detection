"""Range-coverage check: in which distance bands does a clip contain vehicles?

For each target (a clip name from configs/clips.yaml or a path to a video) runs COCO yolo11x
(car/truck/bus/motorcycle -> vehicle) with SAHI slicing on ~N evenly spaced frames read straight from
the video, converts every box to a distance (src/geometry.py) and counts boxes per band.
Data-coverage check ONLY: nothing from it is used to choose models, thresholds or settings.
COCO models miss many vehicles seen from straight above, so counts are a lower bound.

Outputs per target <name> (clip name or file stem):
    docs/figures/range_check/<name>/hist.png, sample_<src_frame>.jpg (2 frames, long side <= 1600 px)
    runs/range_check/<name>/detections.csv (git-ignored)
and a combined table on stdout + runs/range_check/summary.csv.

Usage:
    python scripts/range_check.py A B C D Data_Candidates/Candidate_A.mp4 [--n-frames 30]
"""
import argparse
import csv
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import BANDS, FOV_LONG_DEG, distance_m, range_band  # noqa: E402

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}
BAND_BGR = {"0-200": (80, 200, 60), "200-400": (0, 165, 255), ">400": (220, 60, 220)}
BAND_NAMES = [b[2] for b in BANDS]


def resolve_targets(targets: list[str], config: Path) -> list[tuple[str, Path]]:
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    out = []
    for t in targets:
        if t in cfg["clips"]:
            out.append((t, Path(cfg["raw_dir"]) / cfg["clips"][t]["file"]))
        elif Path(t).is_file():
            out.append((Path(t).stem, Path(t)))
        else:
            raise SystemExit(f"ERROR: {t!r} is neither a clip in {config} nor an existing file")
    return out


def read_frames(video: Path, n: int) -> list[tuple[int, np.ndarray]]:
    """~n evenly spaced frames (sequential decode, exact indices)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:  # container without a frame count: count by decoding once
        while cap.grab():
            total += 1
        cap.release()
        cap = cv2.VideoCapture(str(video))
    wanted = set(np.linspace(0, max(total - 1, 0), min(n, total)).round().astype(int).tolist())
    frames, i = [], 0
    while wanted and cap.grab():
        if i in wanted:
            ok, img = cap.retrieve()
            if ok:
                frames.append((i, img))
            wanted.discard(i)
        i += 1
    cap.release()
    return frames


def load_model(weights: Path, conf: float, slice_size: int, device: str):
    from sahi import AutoDetectionModel
    from ultralytics.utils.downloads import attempt_download_asset

    weights.parent.mkdir(parents=True, exist_ok=True)
    attempt_download_asset(str(weights))
    # image_size = slice size, so each slice is inferred at full resolution (not shrunk to 640).
    return AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(weights),
                                              confidence_threshold=conf, device=device,
                                              image_size=slice_size)


def detect(model, img_bgr: np.ndarray, slice_size: int, overlap: float) -> list[dict]:
    from sahi.predict import get_sliced_prediction

    res = get_sliced_prediction(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), model,
                                slice_height=slice_size, slice_width=slice_size,
                                overlap_height_ratio=overlap, overlap_width_ratio=overlap,
                                perform_standard_pred=True, postprocess_type="NMS",
                                postprocess_match_metric="IOS", postprocess_match_threshold=0.5,
                                postprocess_class_agnostic=True, verbose=0)
    h, w = img_bgr.shape[:2]
    out = []
    for p in res.object_prediction_list:
        if p.category.name not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = p.bbox.to_xyxy()
        d = distance_m(x2 - x1, y2 - y1, w, h)
        out.append({"cls": p.category.name, "conf": round(float(p.score.value), 4),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "long_px": max(x2 - x1, y2 - y1), "dist_m": d, "band": range_band(d)})
    return out


def draw(img_bgr: np.ndarray, dets: list[dict], out_path: Path, max_side: int) -> None:
    img = img_bgr.copy()
    th = max(2, round(max(img.shape[:2]) / 900))
    for d in dets:
        p1, p2 = (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"]))
        color = BAND_BGR[d["band"]]
        cv2.rectangle(img, p1, p2, color, th)
        cv2.putText(img, f"{d['dist_m']:.0f}m", (p1[0], max(p1[1] - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, color, th, cv2.LINE_AA)
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def histogram(name: str, dists: list[float], counts: Counter, out_path: Path) -> None:
    upper = max(600.0, min(max(dists) * 1.05, 1500.0)) if dists else 600.0
    over = sum(d > upper for d in dists)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.hist(np.clip(dists, 0, upper), bins=np.arange(0, upper + 25, 25), color="#3B6FB6",
            edgecolor="white", linewidth=1.5)
    for edge in (200, 400):
        ax.axvline(edge, color="#555555", linestyle="--", linewidth=1)
    ymax = ax.get_ylim()[1]
    for lo, hi, band in BANDS:
        ax.text((lo + min(hi, upper)) / 2, ymax * 0.95, f"{band} m\nn = {counts.get(band, 0)}",
                ha="center", va="top", fontsize=9, color="#333333")
    ax.set_xlim(0, upper)
    ax.set_xlabel(f"estimated distance, m (L_car = 4.5 m, FOV_long = {FOV_LONG_DEG:.0f} deg)")
    ax.set_ylabel("vehicle boxes")
    title = f"{name}: distance of COCO-detected vehicles (coverage check, lower bound)"
    if over:
        title += f"  [{over} > {upper:.0f} m in last bin]"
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
    ap.add_argument("targets", nargs="+", help="clip names from the config and/or video paths")
    ap.add_argument("--config", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--weights", type=Path, default=Path("weights") / "pretrained" / "yolo11x.pt")
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--n-samples", type=int, default=2)
    ap.add_argument("--sample-max-side", type=int, default=1600)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--slice", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fig-dir", type=Path, default=Path("docs") / "figures" / "range_check")
    ap.add_argument("--run-dir", type=Path, default=Path("runs") / "range_check")
    args = ap.parse_args()

    targets = resolve_targets(args.targets, args.config)
    t0 = time.perf_counter()
    model = load_model(args.weights, args.conf, args.slice, args.device)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    summary = []
    for name, video in targets:
        t1 = time.perf_counter()
        fig_dir, run_dir = args.fig_dir / name, args.run_dir / name
        fig_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        for old in fig_dir.glob("sample_*.jpg"):
            old.unlink()

        frames = read_frames(video, args.n_frames)
        h, w = frames[0][1].shape[:2]
        per_frame = [(i, img, detect(model, img, args.slice, args.overlap)) for i, img in frames]
        dets = [dict(d, src_frame=i) for i, _, ds in per_frame for d in ds]

        # Samples: evenly spaced among frames that have at least one box (fallback: any frames).
        pool = [x for x in per_frame if x[2]] or per_frame
        for k in sorted(set(np.linspace(0, len(pool) - 1, args.n_samples).round().astype(int).tolist())):
            i, img, ds = pool[k]
            draw(img, ds, fig_dir / f"sample_{i:05d}.jpg", args.sample_max_side)

        counts = Counter(d["band"] for d in dets)
        histogram(name, [d["dist_m"] for d in dets], counts, fig_dir / "hist.png")
        cols = ["src_frame", "cls", "conf", "x1", "y1", "x2", "y2", "long_px", "dist_m", "band"]
        with (run_dir / "detections.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(dets)

        row = {"clip": name, "file": video.as_posix(), "res": f"{w}x{h}", "frames": len(frames),
               "boxes": len(dets), **{b: counts.get(b, 0) for b in BAND_NAMES},
               "frames_200_400": sum(any(d["band"] == "200-400" for d in ds) for _, _, ds in per_frame),
               "median_long_px": round(statistics.median(d["long_px"] for d in dets), 1) if dets else "",
               "median_dist_m": round(statistics.median(d["dist_m"] for d in dets), 1) if dets else "",
               "time_s": round(time.perf_counter() - t1, 1)}
        summary.append(row)
        print(f"  {name}: {row['boxes']} boxes, {row['time_s']}s")

    with (args.run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)

    print("\nRange coverage (COCO yolo11x + SAHI; counts are a LOWER BOUND: COCO models miss many "
          "top-down vehicles)")
    hdr = (f"{'clip':12} {'res':>9} {'frm':>4} {'boxes':>5} {'0-200':>6} {'200-400':>7} {'>400':>5} "
           f"{'frm@200-400':>11} {'med_px':>7} {'med_m':>6} {'time_s':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in summary:
        print(f"{r['clip']:12} {r['res']:>9} {r['frames']:>4} {r['boxes']:>5} {r['0-200']:>6} "
              f"{r['200-400']:>7} {r['>400']:>5} {r['frames_200_400']:>11} {r['median_long_px']!s:>7} "
              f"{r['median_dist_m']!s:>6} {r['time_s']:>6}")
    print(f"\nTotal {time.perf_counter() - t0:.1f}s. Figures: {args.fig_dir}/<clip>/, "
          f"CSV: {args.run_dir}/summary.csv")


if __name__ == "__main__":
    main()
