"""Link merged boxes into tracks (review unit = track, not box).

ByteTrack (ultralytics BYTETracker; supervision 0.32 no longer ships a tracker) runs per clip over every
accepted + queued box from scripts/merge_labels.py, frame by frame at the extracted 5 fps. Tuned loosely
because the drone moves: every box gets score 1.0 (the two labelers' scores are not comparable, and a
box's tier is already in its priority), low IoU match threshold, short track buffer.

Every box gets a track_id: the id is read from the tracker's internal track list, so the first box of a
track that is confirmed only on its second frame is not lost, and an unconfirmed box that never matched
again becomes a 1-box track (a false-positive suspect).

Track priority = max priority of its boxes (HIGH > LOW > NONE).

Inputs:  <labels-dir>/boxes/<clip>.csv, data/frames/manifest.csv (full frame sequence, incl. empty frames)
Outputs: <labels-dir>/tracks/<clip>.csv          boxes + track_id
         <labels-dir>/tracks/<clip>_tracks.csv   one row per track (length, gaps, sources, flags, priority)
         <labels-dir>/tracks/summary.csv

Usage:
    python scripts/track_labels.py
"""
import argparse
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
import cv2
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker

PRIO_RANK = {"NONE": 0, "LOW": 1, "HIGH": 2}


class Dets:
    """Minimal Results-like container accepted by BYTETracker.update()."""

    def __init__(self, xyxy: np.ndarray):
        self.xyxy = xyxy.astype(np.float32)
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.concatenate([self.xyxy[:, :2] + wh / 2, wh], axis=1)
        self.conf = np.ones(len(xyxy), np.float32)
        self.cls = np.zeros(len(xyxy), np.float32)

    def __len__(self):
        return len(self.xyxy)

    def __getitem__(self, mask):
        return Dets(self.xyxy[mask])


def track_clip(boxes: pd.DataFrame, frames: pd.DataFrame, args) -> tuple[pd.DataFrame, int]:
    cfg = SimpleNamespace(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5,
                          track_buffer=args.track_buffer, match_thresh=args.match_thresh, fuse_score=False,
                          gmc_method="sparseOptFlow", proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False)
    tracker = BOTSORT(cfg) if args.tracker == "botsort" else BYTETracker(cfg)
    by_frame = {k: g for k, g in boxes.groupby("frame_idx")}
    track_of = {}
    for fidx, path in zip(frames["frame_idx"], frames["path"]):
        g = by_frame.get(fidx)
        xyxy = g[["x1", "y1", "x2", "y2"]].to_numpy() if g is not None else np.zeros((0, 4))
        if args.box_scale != 1:  # buffered IoU: enlarge boxes for association only (fast, tiny vehicles)
            c, half = (xyxy[:, :2] + xyxy[:, 2:]) / 2, (xyxy[:, 2:] - xyxy[:, :2]) / 2 * args.box_scale
            xyxy = np.concatenate([c - half, c + half], axis=1)
        img = cv2.imread(str(Path(path))) if args.tracker == "botsort" else None  # GMC needs the frame
        tracker.update(Dets(xyxy), img)
        if g is None:
            continue
        ids = g["box_id"].to_numpy()
        for t in tracker.tracked_stracks:  # includes unconfirmed (new) tracks
            if t.frame_id == tracker.frame_id:
                track_of[int(ids[int(t.idx)])] = int(t.track_id)
    out = boxes.copy()
    out["track_id"] = out["box_id"].map(track_of)
    # Safety net (degenerate boxes are skipped by the tracker): own singleton track.
    lost = out["track_id"].isna()
    nxt = int(out["track_id"].max()) + 1 if (~lost).any() else 1
    out.loc[lost, "track_id"] = np.arange(nxt, nxt + lost.sum())
    out["track_id"] = out["track_id"].astype(int)
    # Two boxes of one frame in one track should not happen; check loudly.
    dup = out.duplicated(["track_id", "frame_idx"]).sum()
    if dup:
        raise SystemExit(f"ERROR: {dup} boxes share a (track, frame)")
    return out, int(lost.sum())


def summarize_tracks(df: pd.DataFrame, pos_of: dict[int, int]) -> pd.DataFrame:
    rows = []
    for tid, g in df.sort_values("frame_idx").groupby("track_id"):
        pos = np.array([pos_of[f] for f in g["frame_idx"]])
        gaps = np.diff(pos) - 1
        flags = sorted({r for s in g["reasons"].fillna("") for r in s.split(";") if r})
        prio = max(g["priority"], key=PRIO_RANK.get)
        rows.append({"track_id": tid, "n_boxes": len(g), "first_frame": g["frame"].iloc[0],
                     "first_idx": int(g["frame_idx"].iloc[0]), "last_idx": int(g["frame_idx"].iloc[-1]),
                     "n_gaps": int((gaps > 0).sum()), "max_gap": int(gaps.max()) if len(gaps) else 0,
                     "sources": ",".join(f"{k}:{v}" for k, v in g["source"].value_counts().items()),
                     "n_in_labels": int(g["in_labels"].sum()), "max_score": round(float(g["score"].max()), 4),
                     "median_dist_m": round(float(g["dist_m"].median()), 1), "first_band": g["band"].iloc[0],
                     "flags": ";".join(flags), "priority": prio})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["A", "B", "C", "D", "eval", "eval2"])
    ap.add_argument("--clips-cfg", type=Path, default=Path("configs") / "clips.yaml")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-dir", type=Path, default=Path("data") / "labels")
    ap.add_argument("--tracker", default="botsort", choices=["botsort", "bytetrack"],
                    help="botsort = ByteTrack + camera motion compensation (sparse optical flow), no ReID")
    ap.add_argument("--box-scale", type=float, default=3.0,
                    help="boxes are scaled by this factor for association only (buffered IoU)")
    ap.add_argument("--track-buffer", type=int, default=5, help="frames a lost track is kept alive")
    ap.add_argument("--match-thresh", type=float, default=0.9, help="max 1-IoU for a match (0.9 = IoU > 0.1)")
    ap.add_argument("--per-sheet", type=int, default=30, help="tracks per contact sheet (for the estimate)")
    ap.add_argument("--sec-per-track", type=float, default=2.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    np.random.seed(0)
    roles = {k: v["role"] for k, v in yaml.safe_load(args.clips_cfg.read_text(encoding="utf-8"))["clips"].items()}
    manifest = pd.read_csv(args.manifest, dtype={"clip": str})
    out_dir = args.labels_dir / "tracks"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for clip in args.clips:
        src = args.labels_dir / "boxes" / f"{clip}.csv"
        if not src.exists():
            raise SystemExit(f"ERROR: missing {src} (run scripts/merge_labels.py first)")
        boxes = pd.read_csv(src)
        frames = manifest[manifest["clip"] == clip].sort_values("frame_idx")
        df, n_lost = track_clip(boxes, frames, args)
        tracks = summarize_tracks(df, {f: i for i, f in enumerate(frames["frame_idx"])})
        df.to_csv(out_dir / f"{clip}.csv", index=False)
        tracks.to_csv(out_dir / f"{clip}_tracks.csv", index=False)

        n_high = int((tracks["priority"] == "HIGH").sum())
        summary.append({"clip": clip, "role": roles[clip], "boxes": len(df), "tracks": len(tracks),
                        "tracks_HIGH": n_high, "tracks_LOW": int((tracks["priority"] == "LOW").sum()),
                        "short_1_2": int((tracks["n_boxes"] <= 2).sum()),
                        "with_gaps": int((tracks["n_gaps"] > 0).sum()),
                        "boxes_in_len5+": round(float(df["track_id"].map(tracks.set_index("track_id")["n_boxes"])
                                                       .ge(5).mean()), 2), "untracked": n_lost,
                        "sheets": math.ceil(n_high / args.per_sheet) if roles[clip] != "eval" else 0,
                        "review_min": round(n_high * args.sec_per_track / 60, 1)})

    s = pd.DataFrame(summary)
    s.to_csv(out_dir / "summary.csv", index=False)
    print(s.to_string(index=False))
    tv = s[s["role"] != "eval"]
    print(f"\ntrain+val: {tv['tracks_HIGH'].sum()} HIGH tracks, {tv['sheets'].sum()} sheets, "
          f"~{tv['review_min'].sum():.0f} min at {args.sec_per_track:g} s/track "
          f"(eval: {s.loc[s['role'] == 'eval', 'tracks_HIGH'].sum()} HIGH tracks, reviewed in Label Studio later)")
    print(f"-> {out_dir} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
