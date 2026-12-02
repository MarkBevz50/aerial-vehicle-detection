"""Validate configs/clips.yaml against the raw video folder and print clip metadata.

Fails (exit code 1) if a listed file is missing, an unlisted video is present,
or the config has duplicate files / Pexels IDs / unknown roles.

Usage:
    python scripts/check_clips.py [--config configs/clips.yaml]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import yaml

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
ROLES = {"train", "val", "eval"}


def probe(path: Path) -> dict:
    """Return width, height, fps, duration (s) and exact frame count via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_packets,codec_name"
        ":format=duration",
        "-of", "json", str(path),
    ]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    s = out["streams"][0]
    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "fps": float(Fraction(s["avg_frame_rate"])),
        "frames": int(s["nb_read_packets"]),
        "duration": float(out["format"]["duration"]),
        "codec": s["codec_name"],
    }


def validate(cfg: dict, raw_dir: Path) -> list[str]:
    errors = []
    if not raw_dir.is_dir():
        return [f"raw_dir not found: {raw_dir}"]
    clips = cfg.get("clips") or {}
    files = [c["file"] for c in clips.values()]
    ids = [c["pexels_id"] for c in clips.values()]
    for name, c in clips.items():
        if c.get("role") not in ROLES:
            errors.append(f"{name}: unknown role {c.get('role')!r} (expected one of {sorted(ROLES)})")
        if not (raw_dir / c["file"]).is_file():
            errors.append(f"{name}: listed file missing: {raw_dir / c['file']}")
    for f in {f for f in files if files.count(f) > 1}:
        errors.append(f"file listed more than once: {f}")
    for i in {i for i in ids if ids.count(i) > 1}:
        errors.append(f"Pexels ID listed more than once: {i}")
    on_disk = {p.name for p in raw_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS}
    for f in sorted(on_disk - set(files)):
        errors.append(f"unlisted video in {raw_dir}: {f}")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs") / "clips.yaml")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if shutil.which("ffprobe") is None:
        sys.exit("ERROR: ffprobe not found in PATH")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = Path(cfg["raw_dir"])

    errors = validate(cfg, raw_dir)
    if errors:
        print(f"ERROR: {args.config} does not match {raw_dir}:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    hdr = (f"{'clip':5} {'file':9} {'pexels_id':>9} {'role':5} {'resolution':>10} {'fps':>6} {'dur_s':>6} "
           f"{'frames':>6} {'used_s':>11} codec")
    print(hdr)
    print("-" * len(hdr))
    bad_trim = []
    for name, c in cfg["clips"].items():
        m = probe(raw_dir / c["file"])
        start, end = float(c.get("start_s", 0.0)), float(c.get("end_s", m["duration"]))
        if not 0 <= start < end <= m["duration"] + 1e-3:
            bad_trim.append(f"{name}: trim {start}-{end}s outside 0-{m['duration']:.2f}s")
        used = f"{start:g}-{end:.1f}" if ("start_s" in c or "end_s" in c) else "all"
        print(f"{name:5} {c['file']:9} {c['pexels_id']:>9} {c['role']:5} "
              f"{m['width']}x{m['height']:<5}{m['fps']:>6.2f} {m['duration']:>6.1f} {m['frames']:>6} "
              f"{used:>11} {m['codec']}")
    if bad_trim:
        sys.exit("ERROR: " + "; ".join(bad_trim))
    print(f"\nOK: {len(cfg['clips'])} clips validated in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
