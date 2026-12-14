import math

import pytest

from rover_nodes.mecanum_kinematics import (
    MecanumGeometry, Pose2D, body_to_wheels, integrate_pose, limit_wheel_speeds,
    normalize_angle, wheels_to_body, yaw_to_quaternion,
)

GEOM = MecanumGeometry(wheel_radius=0.04, half_wheelbase=0.08, half_track=0.095)


@pytest.mark.parametrize('twist', [
    (0.3, 0.0, 0.0), (0.0, 0.2, 0.0), (0.0, 0.0, 1.0),
    (0.25, -0.15, 0.6), (-0.1, 0.05, -2.0),
])
def test_round_trip(twist):
    wheels = body_to_wheels(GEOM, *twist)
    assert wheels_to_body(GEOM, wheels) == pytest.approx(twist, abs=1e-12)


def test_forward_drives_all_wheels_forward():
    w = body_to_wheels(GEOM, 0.4, 0.0, 0.0)
    assert all(v == pytest.approx(0.4 / 0.04) for v in w)


def test_strafe_left_pattern():
    fl, fr, rl, rr = body_to_wheels(GEOM, 0.0, 0.2, 0.0)
    assert fl < 0 < fr and rl > 0 > rr
    assert len({round(abs(v), 9) for v in (fl, fr, rl, rr)}) == 1


def test_turn_left_pattern():
    fl, fr, rl, rr = body_to_wheels(GEOM, 0.0, 0.0, 1.0)
    assert fl < 0 and rl < 0 and fr > 0 and rr > 0


def test_forward_kinematics_averages_slip():
    wheels = list(body_to_wheels(GEOM, 0.3, 0.0, 0.0))
    wheels[0] *= 0.9  # front-left slips
    vx, vy, wz = wheels_to_body(GEOM, wheels)
    assert 0.29 < vx < 0.3
    assert abs(vy) < 0.01 and abs(wz) < 0.05


def test_limit_keeps_direction():
    wheels = body_to_wheels(GEOM, 1.0, 0.5, 0.0)
    limited = limit_wheel_speeds(wheels, 10.0)
    assert max(abs(w) for w in limited) == pytest.approx(10.0)
    vx, vy, _ = wheels_to_body(GEOM, limited)
    assert vy / vx == pytest.approx(0.5)


def test_limit_leaves_small_speeds_alone():
    wheels = (1.0, -2.0, 3.0, -4.0)
    assert limit_wheel_speeds(wheels, 10.0) == wheels


def test_invalid_geometry_and_limit():
    with pytest.raises(ValueError):
        MecanumGeometry(0.0, 0.1, 0.1)
    with pytest.raises(ValueError):
        limit_wheel_speeds((1.0, 1.0, 1.0, 1.0), 0.0)


def test_integrate_straight_and_sideways():
    p = Pose2D(yaw=math.pi / 2)
    p = integrate_pose(p, 1.0, 0.0, 0.0, 2.0)
    assert (p.x, p.y) == pytest.approx((0.0, 2.0), abs=1e-12)
    p = integrate_pose(Pose2D(), 0.0, 0.5, 0.0, 2.0)
    assert (p.x, p.y) == pytest.approx((0.0, 1.0), abs=1e-12)


def test_integrate_full_circle_returns_home():
    p = Pose2D()
    steps, radius, speed = 2000, 0.5, 0.2
    period = 2 * math.pi * radius / speed
    for _ in range(steps):
        p = integrate_pose(p, speed, 0.0, speed / radius, period / steps)
    assert (p.x, p.y) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert abs(normalize_angle(p.yaw)) < 1e-9


def test_integrate_ignores_non_positive_dt():
    p = Pose2D(1.0, 2.0, 0.3)
    assert integrate_pose(p, 1.0, 1.0, 1.0, 0.0) == p


@pytest.mark.parametrize('a,expected', [
    (0.0, 0.0), (math.pi, math.pi), (-math.pi, math.pi), (3 * math.pi, math.pi),
    (2 * math.pi + 0.1, 0.1), (-0.1, -0.1),
])
def test_normalize_angle(a, expected):
    assert normalize_angle(a) == pytest.approx(expected)


def test_yaw_to_quaternion():
    assert yaw_to_quaternion(0.0) == pytest.approx((0, 0, 0, 1))
    qz, qw = yaw_to_quaternion(math.pi)[2:]
    assert (qz, qw) == pytest.approx((1.0, 0.0), abs=1e-12)
