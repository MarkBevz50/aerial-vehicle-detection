"""Label Studio import file for the eval clips, pre-annotated from the label policy (no detector of ours).

Per frame one task; frames are served by Label Studio's local-files storage
(scripts/start_label_studio.ps1 sets the document root to the repo). Pre-annotations ("predictions",
model_version "autolabel-policy") come from data/labels/boxes/<clip>.csv (scripts/merge_labels.py):
    AGREE / SINGLE-HIGH  -> label "vehicle"   (= the "before review" snapshot data/labels/auto/<clip>/)
    SINGLE-MID           -> label "check"     (not in the snapshot; reviewer turns it into "vehicle" or deletes it)
Region ids are "b<box_id>_t<track_id>", so exported boxes can be traced back to the auto-labels.
Hard rule 1: eval GT starts from the two auto-labelers only, never from our detector's predictions.

Outputs: <out-dir>/eval_tasks.json, and the labelling config configs/ls_vehicle.xml (written if missing).

Usage:
    python scripts/ls_make_tasks.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd

LABEL_CONFIG = """<View>
  <Header value="Box every vehicle (car, van, truck, bus, auto-rickshaw); not motorcycles, bicycles, standalone trailers, cones.
  'check' boxes are uncertain pre-annotations: relabel as vehicle or delete. No 'check' may remain.
  'ignore' marks ambiguous regions (never a miss; detections there are neither TP nor FP)."/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="1" opacity="0.15">
    <Label value="vehicle" background="#ffd400" hotkey="1"/>
    <Label value="check" background="#ff2d55" hotkey="2"/>
    <Label value="ignore" background="#9e9e9e"/>
  </RectangleLabels>
</View>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["eval", "eval2"])
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--labels-dir", type=Path, default=Path("data") / "labels")
    ap.add_argument("--out-dir", type=Path, default=Path("data") / "labels" / "ls")
    ap.add_argument("--config", type=Path, default=Path("configs") / "ls_vehicle.xml")
    args = ap.parse_args()

    man = pd.read_csv(args.manifest, dtype={"clip": str})
    tasks, counts = [], []
    for clip in args.clips:
        tracks = args.labels_dir / "tracks" / f"{clip}.csv"
        boxes = pd.read_csv(tracks if tracks.exists() else args.labels_dir / "boxes" / f"{clip}.csv")
        if "track_id" not in boxes:
            boxes["track_id"] = -1
        by_frame = {k: g for k, g in boxes.groupby("frame")}
        frames = man[man["clip"] == clip].sort_values("frame_idx")
        if frames.empty:
            raise SystemExit(f"ERROR: no frames for clip {clip!r}")
        n_v = n_c = 0
        for fr in frames.itertuples():
            name = Path(fr.path).stem
            W, H = int(fr.W), int(fr.H)
            result = []
            g = by_frame.get(name)
            for b in ([] if g is None else g.itertuples()):
                lab = "check" if b.decision == "SINGLE-MID" else "vehicle"
                n_c += lab == "check"
                n_v += lab == "vehicle"
                result.append({
                    "id": f"b{b.box_id}_t{b.track_id}", "from_name": "label", "to_name": "image",
                    "type": "rectanglelabels", "original_width": W, "original_height": H, "image_rotation": 0,
                    "score": float(b.score),
                    "value": {"x": 100 * b.x1 / W, "y": 100 * b.y1 / H, "width": 100 * (b.x2 - b.x1) / W,
                              "height": 100 * (b.y2 - b.y1) / H, "rotation": 0, "rectanglelabels": [lab]}})
            rel = Path(fr.path).as_posix()  # relative to the repo = LS local-files document root
            tasks.append({"data": {"image": f"/data/local-files/?d={rel}", "clip": clip, "frame": name,
                                   "frame_idx": int(fr.frame_idx), "W": W, "H": H},
                          "predictions": [{"model_version": "autolabel-policy", "result": result}]})
        counts.append({"clip": clip, "tasks": len(frames), "vehicle": n_v, "check": n_c})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "eval_tasks.json"
    out.write_text(json.dumps(tasks), encoding="utf-8")
    if not args.config.exists():
        args.config.write_text(LABEL_CONFIG, encoding="utf-8")
    print(pd.DataFrame(counts).to_string(index=False))
    print(f"-> {out} ({len(tasks)} tasks), config {args.config}")


if __name__ == "__main__":
    main()
