"""Demo video: the shipped detector on every native frame of a clip (frozen configs/inference.yaml).

Reads the raw video (configs/clips.yaml, honours start_s / end_s), runs scripts/predict.detect_frame on each
frame, draws boxes with score >= conf, downscales to --width px and pipes raw frames into ffmpeg (H.264, yuv420p,
+faststart, native fps). No metrics here; eval GT is not used.

Usage:
    python scripts/demo_video.py --clip eval2 --seconds 12
    python scripts/demo_video.py --clip eval --seconds 15
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import detect_frame  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seconds", type=float, default=None, help="max duration from the clip start (after trim)")
    ap.add_argument("--config", type=Path, default=Path("configs") / "inference.yaml")
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--crf", type=int, default=28)
    ap.add_argument("--out-dir", type=Path, default=Path("docs") / "demo")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cc = yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))
    info = cc["clips"][args.clip]
    src = Path(cc["raw_dir"]) / info["file"]
    if not src.exists():
        raise SystemExit(f"ERROR: missing {src}")
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = float(info.get("start_s", 0.0))
    end = float(info.get("end_s", 1e9))
    if args.seconds is not None:
        end = min(end, start + args.seconds)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"ERROR: cannot read {src}")
    h, w = frame.shape[:2]
    ow, oh = args.width, int(round(h * args.width / w / 2)) * 2
    s = ow / w
    model = YOLO(cfg["weights"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.clip}_detector.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{ow}x{oh}", "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "slow",
                           "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    n, t0 = 0, time.perf_counter()
    while ok and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 <= end + 1e-6:
        b, sc = detect_frame(model, frame, cfg, args.device)
        keep = sc >= cfg["conf"]
        img = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        for (x1, y1, x2, y2), v in zip(b[keep] * s, sc[keep]):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(img, f"{v:.2f}", (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                        cv2.LINE_AA)
        cv2.putText(img, f"{args.clip}  t={n / fps:5.2f}s  vehicle_tiny (477k params), conf>={cfg['conf']}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
        n += 1
        ok, frame = cap.read()
    ff.stdin.close()
    ff.wait()
    dt = time.perf_counter() - t0
    print(f"{args.clip}: {n} frames at {fps:.2f} fps ({n / fps:.1f} s), {1000 * dt / n:.0f} ms/frame -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
