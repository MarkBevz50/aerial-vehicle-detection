"""Tile grid + tile-merge NMS shared by auto-labelling, dataset building and detector inference
(one implementation, same tiles and merge everywhere)."""
import numpy as np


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
