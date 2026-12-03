"""Tile grid shared by auto-labelling and dataset building (one implementation, same tiles everywhere)."""


def tile_grid(w: int, h: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Tiles (x1, y1, x2, y2) covering the frame; last tile in each row/column is shifted inward."""
    def starts(n: int) -> list[int]:
        if n <= size:
            return [0]
        step = int(size * (1 - overlap))
        s = list(range(0, n - size, step))
        return s + [n - size]

    return [(x, y, min(x + size, w), min(y + size, h)) for y in starts(h) for x in starts(w)]
