import math

import pytest

from rover_nodes.mission_core import MissionReport, parse_mission

GOOD = """
frame_id: map
waypoints:
  - {name: start, x: 0.0, y: 0.0}
  - {name: near_box, x: 0.9, y: -0.4, yaw_deg: 90}
"""


def test_parse_good_mission():
    m = parse_mission(GOOD)
    assert m.frame_id == 'map'
    assert [w.name for w in m.waypoints] == ['start', 'near_box']
    assert m.waypoints[1].yaw == pytest.approx(math.pi / 2)
    assert m.waypoints[0].yaw == 0.0


def test_default_names_and_frame():
    m = parse_mission('waypoints: [{x: 1, y: 2}, {x: 3, y: 4}]')
    assert m.frame_id == 'map'
    assert [w.name for w in m.waypoints] == ['wp0', 'wp1']


@pytest.mark.parametrize('text,message', [
    ('', 'non-empty'),
    ('waypoints: []', 'non-empty'),
    ('- 1\n- 2', 'mapping'),
    ('waypoints: [{name: a, x: 1}]', 'missing y'),
    ('waypoints: [{name: a, x: one, y: 2}]', 'non-numeric'),
    ('waypoints: [{name: a, x: .nan, y: 2}]', 'non-finite'),
    ('waypoints: [{name: a, x: 1, y: 2}, {name: a, x: 3, y: 4}]', 'duplicate'),
])
def test_invalid_missions(text, message):
    with pytest.raises(ValueError, match=message):
        parse_mission(text)


def test_report_summary():
    r = MissionReport()
    r.add('a', 'succeeded', 12.34)
    r.add('b', 'aborted', 3.0)
    assert r.reached == 1
    assert r.summary() == '1/2 waypoints reached in 15.3 s'
