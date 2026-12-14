"""mecanum_drive: velocity commands in, wheel speeds out, wheel odometry back.

Subscribes
  cmd_vel        geometry_msgs/Twist (or TwistStamped)  body velocity request
  joint_states   sensor_msgs/JointState                  measured wheel speeds
Publishes
  wheel_command_topics[i]  std_msgs/Float64  wheel speed set-points in rad/s
  odom                     nav_msgs/Odometry  wheel odometry
  TF odom -> base_link (optional)

The node only does kinematics. Whatever spins the wheels (the Gazebo joint
controllers in simulation, a motor-controller bridge on the robot) listens to
the wheel command topics and reports the wheel joints on joint_states.
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from tf2_ros import TransformBroadcaster

from rover_nodes.mecanum_kinematics import (
    MecanumGeometry, Pose2D, body_to_wheels, integrate_pose, limit_wheel_speeds,
    wheels_to_body, yaw_to_quaternion,
)

DEFAULT_JOINTS = ['front_left_wheel_joint', 'front_right_wheel_joint',
                  'rear_left_wheel_joint', 'rear_right_wheel_joint']
DEFAULT_TOPICS = ['wheel/front_left/cmd_vel', 'wheel/front_right/cmd_vel',
                  'wheel/rear_left/cmd_vel', 'wheel/rear_right/cmd_vel']


class MecanumDrive(Node):

    def __init__(self):
        super().__init__('mecanum_drive')
        p = self.declare_parameter
        self.geom = MecanumGeometry(
            wheel_radius=p('wheel_radius', 0.04).value,
            half_wheelbase=p('half_wheelbase', 0.08).value,
            half_track=p('half_track', 0.095).value,
        )
        self.max_wheel_speed = p('max_wheel_speed', 15.0).value
        self.cmd_timeout = Duration(seconds=p('cmd_vel_timeout', 0.5).value)
        self.joint_names = list(p('wheel_joint_names', DEFAULT_JOINTS).value)
        topics = list(p('wheel_command_topics', DEFAULT_TOPICS).value)
        self.odom_frame = p('odom_frame', 'odom').value
        self.base_frame = p('base_frame', 'base_link').value
        self.publish_tf = p('publish_tf', True).value
        rate = p('control_rate', 50.0).value
        stamped = p('use_stamped_cmd_vel', False).value

        if len(self.joint_names) != 4 or len(topics) != 4:
            raise ValueError('wheel_joint_names and wheel_command_topics need 4 entries '
                             '(front_left, front_right, rear_left, rear_right)')

        self.wheel_pubs = [self.create_publisher(Float64, t, 10) for t in topics]
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None

        if stamped:
            self.create_subscription(TwistStamped, 'cmd_vel',
                                     lambda m: self.on_cmd(m.twist), 10)
        else:
            self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)
        self.create_subscription(JointState, 'joint_states', self.on_joint_states,
                                 qos_profile_sensor_data)
        self.create_timer(1.0 / rate, self.on_control_tick)

        self.target = (0.0, 0.0, 0.0)
        self.last_cmd_time = None
        self.timed_out = True
        self.pose = Pose2D()
        self.last_js_time = None
        self.last_positions = None

        self.get_logger().info(
            f'mecanum_drive ready: r={self.geom.wheel_radius} m, '
            f'lx={self.geom.half_wheelbase} m, ly={self.geom.half_track} m')

    # --- commands -----------------------------------------------------------
    def on_cmd(self, msg: Twist):
        self.target = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.last_cmd_time = self.get_clock().now()

    def on_control_tick(self):
        now = self.get_clock().now()
        stale = self.last_cmd_time is None or now - self.last_cmd_time > self.cmd_timeout
        if stale and not self.timed_out:
            self.get_logger().warn('cmd_vel timed out, stopping wheels')
        self.timed_out = stale
        vx, vy, wz = (0.0, 0.0, 0.0) if stale else self.target
        wheels = limit_wheel_speeds(body_to_wheels(self.geom, vx, vy, wz),
                                    self.max_wheel_speed)
        for pub, w in zip(self.wheel_pubs, wheels):
            pub.publish(Float64(data=float(w)))

    # --- odometry -----------------------------------------------------------
    def on_joint_states(self, msg: JointState):
        index = {name: i for i, name in enumerate(msg.name)}
        if not all(j in index for j in self.joint_names):
            return  # message from another publisher without our wheels
        idx = [index[j] for j in self.joint_names]
        stamp = Time.from_msg(msg.header.stamp)
        positions = [msg.position[i] for i in idx] if len(msg.position) == len(msg.name) else None

        if self.last_js_time is None:
            self.last_js_time, self.last_positions = stamp, positions
            return
        dt = (stamp - self.last_js_time).nanoseconds * 1e-9
        if dt <= 0.0:
            return

        if len(msg.velocity) == len(msg.name):
            wheels = [msg.velocity[i] for i in idx]
        elif positions is not None and self.last_positions is not None:
            wheels = [(a - b) / dt for a, b in zip(positions, self.last_positions)]
        else:
            return
        self.last_js_time, self.last_positions = stamp, positions

        vx, vy, wz = wheels_to_body(self.geom, wheels)
        self.pose = integrate_pose(self.pose, vx, vy, wz, dt)
        self.publish_odometry(msg.header.stamp, vx, vy, wz)

    def publish_odometry(self, stamp, vx, vy, wz):
        qx, qy, qz, qw = yaw_to_quaternion(self.pose.yaw)
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.pose.x
        odom.pose.pose.position.y = self.pose.y
        odom.pose.pose.orientation.x, odom.pose.pose.orientation.y = qx, qy
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = qz, qw
        odom.twist.twist.linear.x, odom.twist.twist.linear.y = vx, vy
        odom.twist.twist.angular.z = wz
        # x, y, yaw are estimated; z, roll, pitch are fixed for a ground robot.
        for cov in (odom.pose.covariance, odom.twist.covariance):
            for i, value in enumerate((0.01, 0.01, 1e6, 1e6, 1e6, 0.03)):
                cov[i * 7] = value
        self.odom_pub.publish(odom)

        if self.tf_broadcaster is not None:
            t = TransformStamped()
            t.header = odom.header
            t.child_frame_id = self.base_frame
            t.transform.translation.x = self.pose.x
            t.transform.translation.y = self.pose.y
            t.transform.rotation = odom.pose.pose.orientation
            self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = MecanumDrive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Leave the wheels stopped when the node goes down.
        for pub in node.wheel_pubs:
            pub.publish(Float64(data=0.0))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
