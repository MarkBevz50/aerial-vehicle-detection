"""Auto-labelling: raw vehicle candidates from two independent labelers.

Backends (same tiling, merging and thresholds for every clip, eval included):
    yolo   COCO yolo11x; classes car/bus/truck -> vehicle (motorcycle/bicycle dropped)
    owlv2  google/owlv2-base-patch16-ensemble (open vocabulary, fp16);
           queries "car", "van", "truck", "bus", "auto rickshaw"

Shared path (SAHI-style, implemented here so both backends run exactly the same code):
    1. tiles of --slice px with --overlap ratio (edge tiles shifted inward) + one full-frame pass;
    2. backend predicts boxes per tile, keeps score >= --min-score, maps them back to frame coords;
    3. class-agnostic greedy NMS with IoS (intersection over the smaller box) > --merge-ios
       (merges duplicates from overlapping tiles and objects cut at tile borders).
Raw candidates only: review thresholds are chosen later on train/val frames.

Output: <out-dir>/<backend>/<clip>.jsonl, one line per frame:
    {"frame": "A_00012", "frame_idx": 12, "W": 1920, "H": 1080,
     "boxes": [{"xyxy": [x1, y1, x2, y2], "score": 0.83, "src_label": "car"}, ...]}
plus <out-dir>/<backend>/run_meta.json (settings, timings).

Usage:
    python scripts/autolabel.py --clips A C D B --n-frames 8 --out-dir data/labels/raw_pilot   # pilot
    python scripts/autolabel.py                                                                # all clips
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

YOLO_KEEP = {"car", "bus", "truck"}
OWL_QUERIES = ["car", "van", "truck", "bus", "auto rickshaw"]
OWL_MODEL = "google/owlv2-base-patch16-ensemble"


# ---------------------------------------------------------------- shared tiling / merging
def tile_grid(w: int, h: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Tiles (x1, y1, x2, y2) covering the frame; last tile in each row/column is shifted inward."""
    def starts(n: int) -> list[int]:
        if n <= size:
            return [0]
        step = int(size * (1 - overlap))
        s = list(range(0, n - size, step))
        return s + [n - size]

    return [(x, y, min(x + size, w), min(y + size, h)) for y in starts(h) for x in starts(w)]


def nms_ios(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    """Greedy class-agnostic NMS; suppress when intersection / smaller-box area > thr."""
    order = np.argsort(-scores)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        ix1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        ios = inter / np.maximum(np.minimum(area[i], area[rest]), 1e-6)
        order = rest[ios <= thr]
    return np.array(keep, dtype=int)


def label_frame(backend, img_rgb: np.ndarray, args) -> tuple[list[dict], int]:
    """Full frame + tiles -> merged boxes. Returns (boxes, number of forward passes)."""
    h, w = img_rgb.shape[:2]
    regions = [(0, 0, w, h)] + tile_grid(w, h, args.slice, args.overlap)
    crops = [img_rgb[y1:y2, x1:x2] for x1, y1, x2, y2 in regions]
    preds = backend.predict(crops, args.min_score)  # per crop: (N,4) xyxy, (N,) score, [labels]
    all_b, all_s, all_l = [], [], []
    for (ox, oy, _, _), (b, s, lab) in zip(regions, preds):
        if len(s):
            all_b.append(b + np.array([ox, oy, ox, oy], dtype=np.float32))
            all_s.append(s)
            all_l += lab
    if not all_s:
        return [], len(regions)
    b, s = np.concatenate(all_b), np.concatenate(all_s)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    ok = (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)
    idx = np.flatnonzero(ok)
    keep = idx[nms_ios(b[idx], s[idx], args.merge_ios)]
    keep = keep[np.argsort(-s[keep])]
    return [{"xyxy": [round(float(v), 1) for v in b[k]], "score": round(float(s[k]), 4),
             "src_label": all_l[k]} for k in keep], len(regions)


# ---------------------------------------------------------------- backends
class YoloBackend:
    name = "yolo"

    def __init__(self, weights: Path, imgsz: int, device: str, batch: int):
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        weights.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(str(weights))
        self.model = YOLO(str(weights))
        self.imgsz, self.device, self.batch = imgsz, device, batch
        self.keep_ids = [i for i, n in self.model.names.items() if n in YOLO_KEEP]
        self.settings = {"weights": weights.as_posix(), "imgsz": imgsz, "dtype": "float32",
                         "classes": sorted(YOLO_KEEP)}

    def predict(self, crops_rgb, min_score):
        # Ultralytics expects BGR numpy arrays; imgsz = slice size, so tiles run at full resolution.
        res = []
        for i in range(0, len(crops_rgb), self.batch):
            res += self.model.predict([c[:, :, ::-1] for c in crops_rgb[i:i + self.batch]], imgsz=self.imgsz,
                                      conf=min_score, classes=self.keep_ids, device=self.device,
                                      max_det=1000, verbose=False)
        out = []
        for r in res:
            bx = r.boxes
            out.append((bx.xyxy.cpu().numpy().astype(np.float32), bx.conf.cpu().numpy().astype(np.float32),
                        [r.names[int(c)] for c in bx.cls.tolist()]))
        return out


class Owlv2Backend:
    name = "owlv2"

    def __init__(self, model_id: str, queries: list[str], device: str, batch: int):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.proc = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
        self.queries, self.device, self.batch = queries, device, batch
        self.settings = {"model": model_id, "queries": queries, "dtype": "float16",
                         "input_px": [self.proc.image_processor.size.height, self.proc.image_processor.size.width]}

    @torch.inference_mode()
    def predict(self, crops_rgb, min_score):
        out = []
        for i in range(0, len(crops_rgb), self.batch):
            chunk = crops_rgb[i:i + self.batch]
            inp = self.proc(text=[self.queries] * len(chunk), images=list(chunk), return_tensors="pt").to(self.device)
            inp["pixel_values"] = inp["pixel_values"].half()
            res = self.model(**inp)
            # OWLv2 pads each image to a square (bottom/right) before resizing: boxes come back
            # relative to the padded square, so the target size is (side, side).
            sizes = torch.tensor([[max(c.shape[:2])] * 2 for c in chunk], device=self.device)
            dets = self.proc.post_process_grounded_object_detection(
                res, threshold=min_score, target_sizes=sizes, text_labels=[self.queries] * len(chunk))
            for d in dets:
                out.append((d["boxes"].float().cpu().numpy().astype(np.float32),
                            d["scores"].float().cpu().numpy().astype(np.float32), list(d["text_labels"])))
        return out


# ---------------------------------------------------------------- main
def select_frames(manifest: pd.DataFrame, clips: list[str], n_frames: int) -> pd.DataFrame:
    parts = []
    for c in clips:
        m = manifest[manifest["clip"] == c].sort_values("frame_idx")
        if m.empty:
            raise SystemExit(f"ERROR: clip {c!r} has no frames in the manifest")
        if 0 < n_frames < len(m):
            m = m.iloc[np.linspace(0, len(m) - 1, n_frames).round().astype(int)]
        parts.append(m)
    return pd.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["A", "B", "C", "D", "eval", "eval2"])
    ap.add_argument("--backends", nargs="+", default=["yolo", "owlv2"], choices=["yolo", "owlv2"])
    ap.add_argument("--n-frames", type=int, default=0, help="evenly spaced frames per clip (0 = all)")
    ap.add_argument("--manifest", type=Path, default=Path("data") / "frames" / "manifest.csv")
    ap.add_argument("--out-dir", type=Path, default=Path("data") / "labels" / "raw")
    ap.add_argument("--slice", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--merge-ios", type=float, default=0.5)
    ap.add_argument("--yolo-weights", type=Path, default=Path("weights") / "pretrained" / "yolo11x.pt")
    ap.add_argument("--yolo-batch", type=int, default=3)
    ap.add_argument("--owl-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    frames = select_frames(pd.read_csv(args.manifest, dtype={"clip": str}), args.clips, args.n_frames)
    print(f"{len(frames)} frames from {args.clips}")

    for bname in args.backends:
        t0 = time.perf_counter()
        backend = (YoloBackend(args.yolo_weights, args.slice, args.device, args.yolo_batch) if bname == "yolo"
                   else Owlv2Backend(OWL_MODEL, OWL_QUERIES, args.device, args.owl_batch))
        load_s = time.perf_counter() - t0
        out_dir = args.out_dir / bname
        out_dir.mkdir(parents=True, exist_ok=True)

        # Warm-up (CUDA init / cudnn autotune) so the timing reflects steady state.
        first = cv2.cvtColor(cv2.imread(str(Path(frames.iloc[0].path))), cv2.COLOR_BGR2RGB)
        label_frame(backend, first, args)

        per_clip = {}
        for clip, m in frames.groupby("clip", sort=False):
            t1, n_box, n_fwd = time.perf_counter(), 0, 0
            with (out_dir / f"{clip}.jsonl").open("w", encoding="utf-8") as f:
                for row in m.itertuples():
                    img = cv2.imread(str(Path(row.path)))
                    if img is None:
                        raise SystemExit(f"ERROR: cannot read {row.path}")
                    boxes, fwd = label_frame(backend, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), args)
                    n_box, n_fwd = n_box + len(boxes), n_fwd + fwd
                    f.write(json.dumps({"frame": Path(row.path).stem, "frame_idx": int(row.frame_idx),
                                        "W": int(row.W), "H": int(row.H), "boxes": boxes}) + "\n")
            dt = time.perf_counter() - t1
            per_clip[clip] = {"frames": len(m), "boxes": n_box, "forward_passes": n_fwd,
                              "time_s": round(dt, 2), "s_per_frame": round(dt / len(m), 3),
                              "s_per_forward": round(dt / n_fwd, 4)}
            print(f"  [{bname}] {clip}: {len(m)} frames, {n_box} boxes, {dt / len(m):.2f} s/frame "
                  f"({n_fwd // len(m)} passes/frame)")

        tot_t = sum(v["time_s"] for v in per_clip.values())
        tot_n = sum(v["frames"] for v in per_clip.values())
        meta = {"backend": bname, **backend.settings, "slice": args.slice, "overlap": args.overlap,
                "full_frame_pass": True, "min_score": args.min_score, "merge": f"NMS IoS>{args.merge_ios}",
                "load_s": round(load_s, 1), "s_per_frame": round(tot_t / tot_n, 3), "clips": per_clip}
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[{bname}] load {load_s:.1f}s, {tot_n} frames in {tot_t:.1f}s "
              f"({tot_t / tot_n:.2f} s/frame) -> {out_dir}")
        del backend
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
