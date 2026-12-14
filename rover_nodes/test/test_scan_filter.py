import math

import pytest

from rover_nodes.scan_filter_core import (
    filter_ranges, in_mask, masks_from_degrees, median_smooth,
)


def test_in_mask_simple_and_wrapping():
    assert in_mask(0.5, 0.0, 1.0)
    assert not in_mask(1.5, 0.0, 1.0)
    # 170 deg .. -170 deg wraps through the back of the rover
    s, e = math.radians(170), math.radians(-170)
    assert in_mask(math.pi, s, e)
    assert in_mask(math.radians(-175), s, e)
    assert not in_mask(0.0, s, e)


def test_masks_from_degrees():
    assert masks_from_degrees([]) == []
    (s, e), = masks_from_degrees([-10, 10])
    assert (s, e) == pytest.approx((math.radians(-10), math.radians(10)))
    with pytest.raises(ValueError):
        masks_from_degrees([1.0])


def test_range_limits_follow_rep117():
    out = filter_ranges([0.05, 1.0, 20.0, math.nan], 0.0, 0.1, 0.12, 8.0)
    assert out[0] == -math.inf
    assert out[1] == 1.0
    assert out[2] == math.inf
    assert math.isnan(out[3])


def test_masked_beams_become_nan():
    n = 360
    ranges = [2.0] * n
    angle_min, inc = -math.pi, 2 * math.pi / n
    out = filter_ranges(ranges, angle_min, inc, 0.1, 10.0,
                        masks_from_degrees([170, -170]))
    masked = [i for i, r in enumerate(out) if math.isnan(r)]
    angles = [math.degrees(angle_min + i * inc) for i in masked]
    assert masked and all(abs(a) >= 170 - 1e-9 for a in angles)
    assert sum(1 for r in out if r == 2.0) == n - len(masked)


def test_median_removes_single_spike_but_keeps_gap_edges():
    ranges = [1.0, 1.0, 5.0, 1.0, 1.0, math.inf, math.inf, math.inf, 2.0, 2.0]
    out = median_smooth(ranges, 3)
    assert out[2] == 1.0          # spike removed
    assert out[5:8] == [math.inf] * 3
    assert out[8] == 2.0          # edge next to the gap kept


def test_median_window_validation():
    assert median_smooth([1.0, 2.0], 1) == [1.0, 2.0]
    with pytest.raises(ValueError):
        median_smooth([1.0, 2.0, 3.0, 4.0], 4)
