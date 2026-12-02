"""Camera geometry: focal length in pixels, distance from box size, range bands.

Single implementation used by every script (see docs/decisions.md, "Distance formula").
    d = L_car * f_px / L_px
    f_px = (max(W, H) / 2) / tan(FOV_long / 2)
"""
import math

FOV_LONG_DEG = 72.0  # FOV along the sensor's long side (DJI 84 deg diagonal, 4:3 -> ~72 deg)
L_CAR_M = 4.5        # assumed vehicle length, metres
BANDS = ((0.0, 200.0, "0-200"), (200.0, 400.0, "200-400"), (400.0, math.inf, ">400"))


def focal_px(img_w: int, img_h: int, fov_long_deg: float = FOV_LONG_DEG) -> float:
    """Focal length in pixels, from the frame's long side and the long-side FOV."""
    return (max(img_w, img_h) / 2.0) / math.tan(math.radians(fov_long_deg) / 2.0)


def distance_m(box_w: float, box_h: float, img_w: int, img_h: int,
               fov_long_deg: float = FOV_LONG_DEG, l_car_m: float = L_CAR_M) -> float:
    """Distance to a vehicle from its box size (longer box side = vehicle length)."""
    l_px = max(box_w, box_h)
    if l_px <= 0:
        return math.inf
    return l_car_m * focal_px(img_w, img_h, fov_long_deg) / l_px


def range_band(d_m: float) -> str:
    """Band label for a distance: '0-200', '200-400' or '>400'."""
    for lo, hi, name in BANDS:
        if lo <= d_m < hi:
            return name
    raise ValueError(f"invalid distance: {d_m}")
