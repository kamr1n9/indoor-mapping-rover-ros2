"""Waypoint missions, free of ROS so they can be unit-tested.

Mission file format (YAML):

    frame_id: map            # optional, default "map"
    waypoints:
      - name: near_box
        x: 0.9
        y: 0.4
        yaw_deg: 90          # optional, default 0
"""

from dataclasses import dataclass
import math

import yaml


@dataclass(frozen=True)
class Waypoint:
    name: str
    x: float
    y: float
    yaw: float  # radians


@dataclass(frozen=True)
class Mission:
    frame_id: str
    waypoints: tuple


def parse_mission(text: str) -> Mission:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError('mission file must be a mapping with a "waypoints" list')
    frame_id = str(data.get('frame_id', 'map'))
    raw = data.get('waypoints')
    if not isinstance(raw, list) or not raw:
        raise ValueError('mission needs a non-empty "waypoints" list')

    waypoints, seen = [], set()
    for i, wp in enumerate(raw):
        if not isinstance(wp, dict):
            raise ValueError(f'waypoint {i} must be a mapping')
        name = str(wp.get('name', f'wp{i}'))
        if name in seen:
            raise ValueError(f'duplicate waypoint name "{name}"')
        seen.add(name)
        try:
            x, y = float(wp['x']), float(wp['y'])
            yaw = math.radians(float(wp.get('yaw_deg', 0.0)))
        except KeyError as exc:
            raise ValueError(f'waypoint "{name}" is missing {exc.args[0]}') from None
        except (TypeError, ValueError):
            raise ValueError(f'waypoint "{name}" has a non-numeric coordinate') from None
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError(f'waypoint "{name}" has a non-finite coordinate')
        waypoints.append(Waypoint(name, x, y, yaw))
    return Mission(frame_id, tuple(waypoints))


def load_mission(path: str) -> Mission:
    with open(path, encoding='utf-8') as f:
        return parse_mission(f.read())


@dataclass
class MissionReport:
    """Collects one result per waypoint and summarises the run."""
    results: list = None

    def __post_init__(self):
        self.results = []

    def add(self, name: str, outcome: str, seconds: float):
        self.results.append({'waypoint': name, 'outcome': outcome,
                             'seconds': round(seconds, 1)})

    @property
    def reached(self) -> int:
        return sum(1 for r in self.results if r['outcome'] == 'succeeded')

    def summary(self) -> str:
        total = sum(r['seconds'] for r in self.results)
        return f'{self.reached}/{len(self.results)} waypoints reached in {total:.1f} s'
