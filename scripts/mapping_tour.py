#!/usr/bin/env python3
"""Drive a fixed loop around the simulated arena so SLAM can build the map.

Stands in for driving the rover by hand with teleop during the mapping stage.
Uses simulation time, so it also works when Gazebo runs slower than real time.

    ros2 run teleop_twist_keyboard teleop_twist_keyboard   # by hand, or
    python3 scripts/mapping_tour.py                        # scripted loop
"""

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.parameter import Parameter

SPEED = 0.2   # m/s
# (label, vx, vy, wz, seconds) in the rover frame; the rover starts facing +y of the arena
TOUR = [
    ('forward along the west side', SPEED, 0.0, 0.0, 9.0),
    ('strafe right past the box', 0.0, -SPEED, 0.0, 5.5),
    ('back along the east side', -SPEED, 0.0, 0.0, 8.0),
    ('strafe left to the start line', 0.0, SPEED, 0.0, 5.5),
    ('turn once on the spot', 0.0, 0.0, 0.8, 7.9),
]


class Tour(Node):
    def __init__(self):
        super().__init__('mapping_tour', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)

    def run(self):
        while rclpy.ok() and self.get_clock().now().nanoseconds == 0:
            rclpy.spin_once(self, timeout_sec=0.1)  # wait for /clock
        for label, vx, vy, wz, seconds in TOUR:
            self.get_logger().info(label)
            twist = Twist()
            twist.linear.x, twist.linear.y, twist.angular.z = vx, vy, wz
            self.drive(twist, seconds)
            self.drive(Twist(), 1.0)
        self.get_logger().info('tour finished')

    def drive(self, twist, seconds):
        end = self.get_clock().now().nanoseconds + int(seconds * 1e9)
        while rclpy.ok() and self.get_clock().now().nanoseconds < end:
            self.pub.publish(twist)
            rclpy.spin_once(self, timeout_sec=0.05)


def main():
    rclpy.init()
    node = Tour()
    try:
        node.run()
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
