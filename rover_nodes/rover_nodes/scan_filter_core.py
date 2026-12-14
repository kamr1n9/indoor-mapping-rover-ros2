"""LiDAR scan clean-up, free of ROS so it can be unit-tested.

Follows REP 117 for invalid readings:
  NaN   erroneous reading (here: beams that hit the rover itself)
  -inf  object closer than range_min
  +inf  nothing within range_max
"""

import math
from statistics import median


def in_mask(angle: float, start: float, end: float) -> bool:
    """True if angle lies in [start, end] (radians, wrapping through +-pi if start > end)."""
    a = _wrap(angle)
    s, e = _wrap(start), _wrap(end)
    if s <= e:
        return s <= a <= e
    return a >= s or a <= e


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def median_smooth(ranges, window: int):
    """Median over a sliding window, using only the finite readings in it.

    A reading is replaced only if it is finite itself and at least half of the
    window is finite, so single spikes vanish but edges of real gaps stay.
    """
    if window < 3:
        return list(ranges)
    if window % 2 == 0:
        raise ValueError('median window must be odd')
    half = window // 2
    n = len(ranges)
    out = list(ranges)
    for i, r in enumerate(ranges):
        if not math.isfinite(r):
            continue
        neighbours = [ranges[j] for j in range(max(0, i - half), min(n, i + half + 1))
                      if math.isfinite(ranges[j])]
        if len(neighbours) * 2 >= window:
            out[i] = median(neighbours)
    return out


def filter_ranges(ranges, angle_min: float, angle_increment: float,
                  range_min: float, range_max: float, masks=(), median_window: int = 0):
    """Return the cleaned range list.

    masks: iterable of (start, end) angle pairs in radians whose beams are set to NaN.
    """
    out = median_smooth(ranges, median_window)
    for i, r in enumerate(out):
        angle = angle_min + i * angle_increment
        if any(in_mask(angle, s, e) for s, e in masks):
            out[i] = math.nan
        elif math.isnan(r):
            continue
        elif r < range_min:
            out[i] = -math.inf
        elif r > range_max:
            out[i] = math.inf
    return out


def masks_from_degrees(flat):
    """[s1, e1, s2, e2, ...] in degrees -> [(s1, e1), ...] in radians."""
    flat = list(flat or [])
    if len(flat) % 2:
        raise ValueError('angle masks need pairs of start/end angles')
    return [(math.radians(flat[i]), math.radians(flat[i + 1])) for i in range(0, len(flat), 2)]
