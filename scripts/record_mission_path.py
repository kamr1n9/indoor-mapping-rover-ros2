#!/usr/bin/env python3
"""Record the rover pose during a simulated Nav2 mission and draw it on the map.

Start it before navigation.launch.py mission:=true. It samples TF map->base_link
(where Nav2 thinks the rover is) and /ground_truth/odom (where Gazebo says it is)
until mission_runner reports mission_done, then writes a CSV and docs/mission_path.png.

    python3 scripts/record_mission_path.py rover_bringup/maps/arena.yaml \
        rover_bringup/config/mission_arena.yaml docs/mission_path.png /tmp/mission_path.csv
"""
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import yaml
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

map_yaml, mission_yaml, out_png, out_csv = sys.argv[1:5]
# Spawn pose in sim.launch.py: (-0.6, -1.2) facing +y. SLAM started the map there,
# so map x = world y + 1.2 and map y = -(world x) - 0.6.
START = (-0.6, -1.2)


class Rec(Node):
    def __init__(self):
        super().__init__('path_recorder', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.buf = Buffer(); TransformListener(self.buf, self)
        self.est, self.truth, self.done, self.status = [], [], False, []
        self.gt = None
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 10)
        self.create_subscription(String, '/mission/status', self.on_status, 10)
        self.create_timer(0.2, self.sample)

    def on_gt(self, m):
        p = m.pose.pose.position
        self.gt = (p.x, p.y)

    def on_status(self, m):
        d = json.loads(m.data); self.status.append(d)
        print('status', d.get('event'), d.get('waypoint', ''), d.get('outcome', ''), d.get('summary', ''), flush=True)
        if d['event'] == 'mission_done':
            self.done = True

    def sample(self):
        try:
            t = self.buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except Exception:
            return
        tr = t.transform.translation
        now = self.get_clock().now().nanoseconds * 1e-9
        self.est.append((now, tr.x, tr.y))
        if self.gt is not None:
            wx, wy = self.gt
            self.truth.append((now, wy - START[1], -(wx - START[0])))


rclpy.init()
n = Rec()
t0 = time.time()
while rclpy.ok() and not n.done and time.time() - t0 < 600:
    rclpy.spin_once(n, timeout_sec=0.1)
for _ in range(10):
    rclpy.spin_once(n, timeout_sec=0.1)
print('samples est', len(n.est), 'truth', len(n.truth))

with open(out_csv, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['source', 't', 'x', 'y'])
    for r in n.est: w.writerow(['nav2'] + [f'{v:.3f}' for v in r])
    for r in n.truth: w.writerow(['truth'] + [f'{v:.3f}' for v in r])

# --- draw -------------------------------------------------------------------
m = yaml.safe_load(open(map_yaml))
img = cv2.imread(os.path.join(os.path.dirname(map_yaml), m['image']), cv2.IMREAD_GRAYSCALE)
res, (ox, oy, _) = m['resolution'], m['origin']
H, W = img.shape
S = 12
big = cv2.resize(img, (W * S, H * S), interpolation=cv2.INTER_NEAREST)
big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
big[np.all(big == (205, 205, 205), axis=2)] = (235, 235, 235)

def px(x, y):
    return (int(round((x - ox) / res * S)), int(round((H - (y - oy) / res) * S)))

if n.truth:
    pts = np.array([px(x, y) for _, x, y in n.truth], np.int32)
    cv2.polylines(big, [pts], False, (60, 170, 60), 3, cv2.LINE_AA)
pts = np.array([px(x, y) for _, x, y in n.est], np.int32)
cv2.polylines(big, [pts], False, (211, 91, 47), 3, cv2.LINE_AA)
wps = yaml.safe_load(open(mission_yaml))['waypoints']
for i, wp in enumerate(wps, 1):
    c = px(wp['x'], wp['y'])
    yaw = math.radians(wp.get('yaw_deg', 0))
    tip = px(wp['x'] + 0.22 * math.cos(yaw), wp['y'] + 0.22 * math.sin(yaw))
    cv2.arrowedLine(big, c, tip, (30, 30, 200), 3, cv2.LINE_AA, tipLength=0.35)
    cv2.circle(big, c, 13, (30, 30, 200), -1, cv2.LINE_AA)
    cv2.putText(big, str(i), (c[0] - 7, c[1] + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(out_png, big)
print('wrote', out_png, big.shape)
if n.truth:
    _, ex, ey = n.est[-1]; _, tx, ty = n.truth[-1]
    print(f'final: nav2 ({ex:.3f}, {ey:.3f})  truth ({tx:.3f}, {ty:.3f})  diff {math.hypot(ex-tx, ey-ty)*100:.1f} cm')
    for wp in wps[:-1]:
        d = min(math.hypot(x - wp['x'], y - wp['y']) for _, x, y in n.truth)
        print(f"  closest true approach to {wp['name']}: {d*100:.1f} cm")
    print(f"  final true distance to {wps[-1]['name']}: "
          f"{math.hypot(tx - wps[-1]['x'], ty - wps[-1]['y'])*100:.1f} cm")
n.destroy_node(); rclpy.shutdown()
