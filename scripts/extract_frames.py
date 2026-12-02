"""Extract frames from the raw clips at a fixed sampling rate (by timestamp), native resolution.

For target times t_k = start_s + k / fps (t_k < end_s, default: whole clip) the source frame is
round(t_k * native_fps). start_s / end_s come from configs/clips.yaml (optional trim).
timestamp_s in the manifest is relative to start_s (time within the used segment).
Output: data/frames/<clip>/<clip>_<frame_idx:05d>.jpg and data/frames/manifest.csv.
Re-running a clip deletes its old JPGs first (derived data).

Usage:
    python scripts/extract_frames.py [--fps 5] [--clips A B eval] [--quality 95]
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import yaml

MANIFEST_COLS = ["clip", "role", "frame_idx", "src_frame_idx", "timestamp_s", "path",
                 "W", "H", "extract_fps", "native_fps"]


def extract_clip(video: Path, out_dir: Path, clip: str, fps: float, quality: int,
                 start_s: float = 0.0, end_s: float | None = None) -> list[dict]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_src / native_fps
    end_s = duration if end_s is None else min(end_s, duration)
    if not 0 <= start_s < end_s:
        raise SystemExit(f"ERROR {clip}: bad trim start_s={start_s}, end_s={end_s} (duration {duration:.2f}s)")

    # Source frame index for every target timestamp (deduplicated, in range).
    targets, k = {}, 0
    while start_s + k / fps < end_s:
        src = round((start_s + k / fps) * native_fps)
        if src < n_src and src not in targets:
            targets[src] = k / fps
        k += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    rows, src_idx = [], 0
    while targets:
        if not cap.grab():  # sequential decode: exact frame indices, no seek drift
            break
        if src_idx in targets:
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"{video}: failed to decode frame {src_idx}")
            ts = targets.pop(src_idx)
            frame_idx = len(rows)
            path = out_dir / f"{clip}_{frame_idx:05d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            h, w = frame.shape[:2]
            rows.append({"clip": clip, "frame_idx": frame_idx, "src_frame_idx": src_idx,
                         "timestamp_s": round(ts, 4), "path": path.as_posix(), "W": w, "H": h,
                         "extract_fps": fps, "native_fps": round(native_fps, 4)})
        src_idx += 1
    cap.release()
    if targets:
        print(f"  WARNING {clip}: {len(targets)} target frames not reached (stream shorter than reported)")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--out", type=Path, default=Path("data") / "frames")
    ap.add_argument("--fps", type=float, default=5.0, help="sampling rate, frames per second of video")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--clips", nargs="*", help="subset of clip names (default: all in config)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = Path(cfg["raw_dir"])
    names = args.clips or list(cfg["clips"])
    unknown = set(names) - set(cfg["clips"])
    if unknown:
        raise SystemExit(f"ERROR: unknown clips {sorted(unknown)}; known: {list(cfg['clips'])}")

    manifest = args.out / "manifest.csv"
    # Keep manifest rows of clips not re-extracted in this run.
    kept = []
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r["clip"] not in names]

    t_all = time.perf_counter()
    new_rows = []
    for name in names:
        c = cfg["clips"][name]
        t0 = time.perf_counter()
        rows = extract_clip(raw_dir / c["file"], args.out / name, name, args.fps, args.quality,
                            float(c.get("start_s", 0.0)), c.get("end_s"))
        for r in rows:
            r["role"] = c["role"]
        size_mb = sum((args.out / name / Path(r["path"]).name).stat().st_size for r in rows) / 1e6
        trim = f"  trim {c.get('start_s', 0)}-{c['end_s']}s" if "end_s" in c or "start_s" in c else ""
        print(f"{name:5} {c['role']:5} {len(rows):4d} frames  {rows[0]['W']}x{rows[0]['H']}  "
              f"{size_mb:7.1f} MB  {time.perf_counter() - t0:5.1f}s{trim}")
        new_rows += rows

    all_rows = sorted(kept + new_rows, key=lambda r: (r["clip"], int(r["frame_idx"])))
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(all_rows)

    total_mb = sum(p.stat().st_size for p in args.out.rglob("*.jpg")) / 1e6
    print(f"\nTotal: {len(all_rows)} frames in manifest, {total_mb:.1f} MB on disk under {args.out}, "
          f"{time.perf_counter() - t_all:.1f}s. Manifest: {manifest}")


if __name__ == "__main__":
    main()
