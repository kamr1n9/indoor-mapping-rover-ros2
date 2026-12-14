# Indoor Mapping Rover: ROS 2 nodes

Custom ROS 2 nodes for the Indoor Mapping Rover, a small mecanum-wheel rover that maps a
room with LiDAR SLAM, drives itself to goals on that map with Nav2 and runs YOLOv5 object
detection on its camera. Written in Python for ROS 2 Jazzy, with unit tests and a Gazebo
simulation of the rover that runs the whole pipeline without the hardware.

> **About this project.** The rover is a two-person project in the Robotics Club at
> UMass Boston, built outside of coursework. This repository holds my part, the custom
> ROS 2 nodes. The results below come from the simulation, which models a generic
> 4-wheel mecanum rover rather than the exact chassis; the next step is testing the
> nodes on the rover hardware (see [Running on the robot](#running-on-the-robot)).
>
> Project page: <https://kamranaghayev.co/autonomous-indoor-mapping-rover/>

![Node graph](docs/node_graph.svg)

*Node graph of the simulation run (navigation stage plus detector), simplified from
the live ROS graph. Blue: the nodes in this repository.*

## Nodes

All four are in the `rover_nodes` package. Each keeps its maths in a plain Python
module (`*_core.py`, `mecanum_kinematics.py`) that the unit tests cover without ROS.

| Node | In | Out | What it does |
|---|---|---|---|
| `mecanum_drive` | `cmd_vel`, `joint_states` | `wheel/<wheel>/cmd_vel` (rad/s), `odom`, TF `odom → base_link` | Mecanum inverse kinematics with common scaling when a wheel would exceed `max_wheel_speed`; wheel odometry from the measured wheel speeds (least-squares forward kinematics, midpoint integration); stops the wheels when `cmd_vel` goes quiet for `cmd_vel_timeout`. |
| `scan_filter` | `scan` | `scan_filtered` | Drops beams that hit the rover's own frame (`angle_masks_deg`), marks too-close and too-far readings per REP 117, optional median filter against single-beam spikes. |
| `mission_runner` | Nav2 `navigate_to_pose` action | `mission/status` (JSON events) | Reads named waypoints from a YAML file, waits until Nav2 is active, sends them one by one, cancels goals that take longer than `goal_timeout` and prints a summary. Can loop. |
| `yolo_detector` | `image` | `detections` (`vision_msgs/Detection2DArray`), `detections/image` | YOLOv5 ONNX model through OpenCV DNN, so no PyTorch is needed on the Raspberry Pi. Letterboxing, decoding and per-class NMS in `yolo_core.py`; class filter, rate limit, custom class lists. |

Parameters are documented at the top of each node file. The rover's dimensions live in
one place, [`rover_description/config/rover.yaml`](rover_description/config/rover.yaml),
which feeds the URDF, the Gazebo model and the `mecanum_drive` parameters.

## Results in simulation

Measured on a laptop (AMD Ryzen 3 7330U, WSL2 Ubuntu 24.04, ROS 2 Jazzy, Gazebo
Harmonic with software rendering).

| Check | Result |
|---|---|
| Unit tests (`pytest`, kinematics, scan filter, mission file, YOLO decoding) | 47 passed |
| Wheel odometry vs. Gazebo ground truth | forward 0.6 m: 0.599 / 0.599 m; sideways 0.45 m: 0.449 / 0.449 m; diagonal (−0.30, 0.30) m: both (−0.302, 0.302) m; arc ending at 86.4°: within 1 mm and 0.0°; pure rotation 137.3° true vs. 138.6° odometry |
| SLAM (`slam_toolbox`, scripted loop around the arena) | 70 × 50 cell map at 5 cm, all walls, the box and both panels |
| Nav2 mission (4 waypoints, MPPI with the omni motion model) | 4/4 reached in both runs (33.8 s and 34.1 s simulated time), 0 recoveries; 7.4 m driven; true position 4.6–7.3 cm from each goal (tolerance 15 cm) |
| Localization (AMCL on the saved map) vs. ground truth during the mission | 4.7 cm mean, 10.2 cm max |
| YOLOv5n, 640 × 640, OpenCV 4.6 DNN on the CPU | 86 ms per frame alone; 325–380 ms while Gazebo and Nav2 share the CPU |

![Map with mission](docs/mission_path.png)

*The map SLAM built, the four mission waypoints (red, arrow = goal heading) and the
path the rover drove: where Nav2 thought it was (blue) and where it really was in
Gazebo (green).*

## Packages

```
rover_nodes/         the four nodes, their core modules and unit tests
rover_description/   rover.yaml (dimensions), URDF for TF, SDF model for Gazebo, test arena
rover_bringup/       launch files, Nav2 / SLAM / bridge configs, the saved arena map, mission file
scripts/             YOLOv5 model download + conversion, scripted mapping drive, mission path recorder
docs/                node graph (Graphviz source + render), mission plot
```

## Running it

Ubuntu 24.04 with ROS 2 Jazzy. Clone into a workspace and install the dependencies:

```bash
mkdir -p ~/rover_ws/src && cd ~/rover_ws/src
git clone https://github.com/kamr1n9/indoor-mapping-rover-ros2.git
cd ~/rover_ws
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

Unit tests:

```bash
cd ~/rover_ws/src/indoor-mapping-rover-ros2/rover_nodes
python3 -m pytest test
```

**Simulation only** (rover in the arena, drive it with teleop):

```bash
ros2 launch rover_bringup sim.launch.py
ros2 run teleop_twist_keyboard teleop_twist_keyboard   # second terminal
```

**Mapping stage.** SLAM on the filtered scan; drive around by hand or with the scripted
loop, then save the map:

```bash
ros2 launch rover_bringup mapping.launch.py rviz:=true
python3 ~/rover_ws/src/indoor-mapping-rover-ros2/scripts/mapping_tour.py
ros2 run nav2_map_server map_saver_cli -f arena --ros-args -p use_sim_time:=true
```

**Navigation stage.** Nav2 on the saved map; `mission:=true` runs the waypoints in
[`mission_arena.yaml`](rover_bringup/config/mission_arena.yaml):

```bash
ros2 launch rover_bringup navigation.launch.py rviz:=true mission:=true
ros2 topic echo /mission/status
```

**Object detection.** The YOLOv5 weights are not in this repository (Ultralytics
publishes them under AGPL-3.0). The script downloads the official v7.0 `yolov5n.onnx`
and converts it so OpenCV 4.5/4.6 can load it (FP16 → FP32, `Split` → `Slice`;
needs `python3-onnx`):

```bash
cd ~/rover_ws/src/indoor-mapping-rover-ros2
scripts/download_yolov5n.sh
ros2 launch rover_bringup detector.launch.py use_sim_time:=true \
    model_path:=$PWD/models/yolov5n.onnx classes:="[person, chair]"
```

`headless:=true` runs any of the launch files without the Gazebo window.

## Simulation notes

- Gazebo has no mecanum wheel. Each wheel is a sphere collision with anisotropic
  friction (`mu = 1` along the roller direction, `mu2 = 0` across it, `fdir1` set in the
  chassis frame at ±45°), driven by a velocity joint controller, the same way a
  motor controller would take `wheel/<wheel>/cmd_vel`.
- AMCL uses `OmniMotionModel` and the MPPI controller the `Omni` motion model, so
  Nav2 plans sideways moves instead of turning on the spot.
- SLAM starts the map at the rover's start pose, so AMCL starts at (0, 0, 0) on it.

## Running on the robot

The nodes only talk to topics, so moving to the real rover means replacing
`ros_gz_bridge` with drivers:

1. LiDAR driver publishing `/scan` with frame `laser_link`.
2. Camera driver publishing `/camera/image_raw`.
3. A small motor-controller bridge that takes `wheel/<wheel>/cmd_vel` in rad/s and
   publishes the encoder speeds on `/joint_states`.
4. Measure the rover and update `rover.yaml`; set `angle_masks_deg` in
   [`scan_filter.yaml`](rover_bringup/config/scan_filter.yaml) for the beams the
   chassis blocks.
5. Map the room, then retune the Nav2 speed limits and run YOLO at a lower
   `max_rate` on the Raspberry Pi 5.

## License

MIT, see [LICENSE](LICENSE). The YOLOv5 model files that `download_yolov5n.sh`
fetches are © Ultralytics under AGPL-3.0 and are not part of this repository.
