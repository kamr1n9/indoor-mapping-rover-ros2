"""Mecanum-wheel kinematics and odometry, free of ROS so it can be unit-tested.

Wheel order everywhere in this package: front_left, front_right, rear_left, rear_right.
Rollers are in the usual "X" arrangement (seen from above, the rollers of the
front-left and rear-right wheels point the same way). A positive wheel speed
drives the rover forward.

Body frame: x forward, y left, z up (REP 103).
"""

from dataclasses import dataclass
import math

WHEEL_NAMES = ('front_left', 'front_right', 'rear_left', 'rear_right')


@dataclass(frozen=True)
class MecanumGeometry:
    wheel_radius: float      # m
    half_wheelbase: float    # lx: centre to front/rear axle, m
    half_track: float        # ly: centre to left/right wheel, m

    def __post_init__(self):
        for name in ('wheel_radius', 'half_wheelbase', 'half_track'):
            if getattr(self, name) <= 0.0:
                raise ValueError(f'{name} must be positive')

    @property
    def k(self) -> float:
        """Lever arm lx + ly that turns body yaw rate into wheel speed."""
        return self.half_wheelbase + self.half_track


def body_to_wheels(geom: MecanumGeometry, vx: float, vy: float, wz: float):
    """Inverse kinematics: body twist (m/s, m/s, rad/s) -> wheel speeds (rad/s)."""
    r, k = geom.wheel_radius, geom.k
    return (
        (vx - vy - k * wz) / r,  # front_left
        (vx + vy + k * wz) / r,  # front_right
        (vx + vy - k * wz) / r,  # rear_left
        (vx - vy + k * wz) / r,  # rear_right
    )


def wheels_to_body(geom: MecanumGeometry, wheels):
    """Forward kinematics: wheel speeds (rad/s) -> body twist (vx, vy, wz).

    Least-squares solution of the four wheel equations, so a slightly
    inconsistent set of measured speeds (wheel slip) still gives a sensible twist.
    """
    fl, fr, rl, rr = wheels
    r, k = geom.wheel_radius, geom.k
    vx = r * (fl + fr + rl + rr) / 4.0
    vy = r * (-fl + fr + rl - rr) / 4.0
    wz = r * (-fl + fr - rl + rr) / (4.0 * k)
    return vx, vy, wz


def limit_wheel_speeds(wheels, max_speed: float):
    """Scale all four speeds by the same factor so none exceeds max_speed.

    Scaling them together keeps the direction of motion; clipping each wheel
    on its own would make the rover drift sideways or turn.
    """
    if max_speed <= 0.0:
        raise ValueError('max_speed must be positive')
    peak = max(abs(w) for w in wheels)
    if peak <= max_speed:
        return tuple(wheels)
    scale = max_speed / peak
    return tuple(w * scale for w in wheels)


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


def integrate_pose(pose: Pose2D, vx: float, vy: float, wz: float, dt: float) -> Pose2D:
    """Advance a planar pose by a body twist over dt (midpoint heading)."""
    if dt <= 0.0:
        return Pose2D(pose.x, pose.y, pose.yaw)
    mid_yaw = pose.yaw + 0.5 * wz * dt
    c, s = math.cos(mid_yaw), math.sin(mid_yaw)
    return Pose2D(
        x=pose.x + (vx * c - vy * s) * dt,
        y=pose.y + (vx * s + vy * c) * dt,
        yaw=normalize_angle(pose.yaw + wz * dt),
    )


def normalize_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def yaw_to_quaternion(yaw: float):
    """Planar yaw -> quaternion (x, y, z, w)."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
