"""mission_runner: drives the rover through named waypoints with Nav2.

Reads a waypoint file (see mission_core), sends each waypoint to Nav2's
NavigateToPose action one after the other and reports how each one ended.

Publishes  mission/status  std_msgs/String  JSON line per event
Action     navigate_to_pose (nav2_msgs/action/NavigateToPose), client
Service    <lifecycle_manager>/is_active (std_srvs/Trigger), client: the first
           goal goes out only once Nav2 reports that its nodes are active
"""

import json

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from rover_nodes.mecanum_kinematics import yaw_to_quaternion
from rover_nodes.mission_core import MissionReport, load_mission

OUTCOMES = {
    GoalStatus.STATUS_SUCCEEDED: 'succeeded',
    GoalStatus.STATUS_ABORTED: 'aborted',
    GoalStatus.STATUS_CANCELED: 'canceled',
}


class MissionRunner(Node):

    def __init__(self):
        super().__init__('mission_runner')
        path = self.declare_parameter('waypoints_file', '').value
        self.loop = self.declare_parameter('loop', False).value
        self.stop_on_failure = self.declare_parameter('stop_on_failure', False).value
        self.goal_timeout = Duration(seconds=self.declare_parameter('goal_timeout', 120.0).value)
        self.exit_when_done = self.declare_parameter('exit_when_done', False).value
        action_name = self.declare_parameter('action_name', 'navigate_to_pose').value
        manager = self.declare_parameter('lifecycle_manager', 'lifecycle_manager_navigation').value
        if not path:
            raise ValueError('parameter "waypoints_file" is required')

        self.mission = load_mission(path)
        self.client = ActionClient(self, NavigateToPose, action_name)
        # The action server exists before Nav2 is activated and rejects goals until
        # then, so ask the lifecycle manager. An empty name skips this check.
        self.active_client = self.create_client(Trigger, f'{manager}/is_active') if manager else None
        self.active_request = None
        self.status_pub = self.create_publisher(String, 'mission/status', 10)
        self.report = MissionReport()
        self.index = 0
        self.goal_handle = None
        self.goal_start = None
        self.finished = False
        self.last_feedback_log = None

        self.get_logger().info(
            f'Loaded {len(self.mission.waypoints)} waypoints from {path}; '
            f'waiting for Nav2 action "{action_name}"')
        self.wait_timer = self.create_timer(1.0, self.wait_for_nav2)
        self.create_timer(1.0, self.check_timeout)

    # --- flow ---------------------------------------------------------------
    def wait_for_nav2(self):
        if not self.client.server_is_ready() or not self.nav2_active():
            return
        self.wait_timer.cancel()
        self.get_logger().info('Nav2 is active, starting the mission')
        self.emit('mission_started', waypoints=[w.name for w in self.mission.waypoints])
        self.send_current()

    def nav2_active(self):
        """Poll the lifecycle manager without blocking; True once it says active."""
        if self.active_client is None:
            return True
        if self.active_request is not None and self.active_request.done():
            response = self.active_request.result()
            self.active_request = None
            if response is not None and response.success:
                return True
        if self.active_request is None and self.active_client.service_is_ready():
            self.active_request = self.active_client.call_async(Trigger.Request())
        return False

    def send_current(self):
        wp = self.mission.waypoints[self.index]
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.mission.frame_id
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = wp.x, wp.y
        q = yaw_to_quaternion(wp.yaw)
        o = goal.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        self.get_logger().info(f'-> {wp.name} ({wp.x:.2f}, {wp.y:.2f})')
        self.goal_start = self.get_clock().now()
        self.client.send_goal_async(goal, feedback_callback=self.on_feedback) \
            .add_done_callback(self.on_goal_response)

    def on_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.finish_waypoint('rejected')
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self.on_result)

    def on_feedback(self, msg):
        now = self.get_clock().now()
        if self.last_feedback_log is None or now - self.last_feedback_log > Duration(seconds=2.0):
            self.last_feedback_log = now
            self.get_logger().info(
                f'   {msg.feedback.distance_remaining:.2f} m to go, '
                f'{msg.feedback.number_of_recoveries} recoveries')

    def on_result(self, future):
        self.goal_handle = None
        self.finish_waypoint(OUTCOMES.get(future.result().status, 'unknown'))

    def check_timeout(self):
        if self.goal_handle is None or self.goal_start is None:
            return
        if self.get_clock().now() - self.goal_start > self.goal_timeout:
            self.get_logger().warn('Goal timed out, cancelling')
            self.goal_handle.cancel_goal_async()

    def finish_waypoint(self, outcome):
        wp = self.mission.waypoints[self.index]
        seconds = (self.get_clock().now() - self.goal_start).nanoseconds * 1e-9
        self.report.add(wp.name, outcome, seconds)
        self.emit('waypoint_done', waypoint=wp.name, outcome=outcome, seconds=round(seconds, 1))
        log = self.get_logger().info if outcome == 'succeeded' else self.get_logger().warn
        log(f'<- {wp.name}: {outcome} after {seconds:.1f} s')

        if outcome != 'succeeded' and self.stop_on_failure:
            return self.finish()
        self.index += 1
        if self.index >= len(self.mission.waypoints):
            if not self.loop:
                return self.finish()
            self.index = 0
        self.send_current()

    def finish(self):
        self.finished = True
        self.emit('mission_done', summary=self.report.summary(), results=self.report.results)
        self.get_logger().info(f'Mission done: {self.report.summary()}')

    def emit(self, event, **data):
        self.status_pub.publish(String(data=json.dumps({'event': event, **data})))


def main(args=None):
    rclpy.init(args=args)
    node = MissionRunner()
    try:
        while rclpy.ok() and not (node.finished and node.exit_when_done):
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        if node.goal_handle is not None:
            node.goal_handle.cancel_goal_async()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
