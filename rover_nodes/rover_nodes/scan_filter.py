"""scan_filter: cleans the LiDAR scan before SLAM and Nav2 use it.

Subscribes  scan           sensor_msgs/LaserScan
Publishes   scan_filtered  sensor_msgs/LaserScan

Removes beams that hit the rover's own frame (angle masks), marks readings
outside the usable range per REP 117 and can median-filter single spikes.
"""

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from rover_nodes.scan_filter_core import filter_ranges, masks_from_degrees


class ScanFilter(Node):

    def __init__(self):
        super().__init__('scan_filter')
        self.declare_parameter('angle_masks_deg', Parameter.Type.DOUBLE_ARRAY)
        self.min_range = self.declare_parameter('range_min', 0.0).value
        self.max_range = self.declare_parameter('range_max', 0.0).value
        self.median_window = self.declare_parameter('median_window', 0).value
        try:
            flat = self.get_parameter('angle_masks_deg').value
        except rclpy.exceptions.ParameterUninitializedException:
            flat = []
        self.masks = masks_from_degrees(flat)

        self.pub = self.create_publisher(LaserScan, 'scan_filtered', qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.get_logger().info(
            f'scan_filter ready: {len(self.masks)} angle mask(s), '
            f'median window {self.median_window}')

    def on_scan(self, msg: LaserScan):
        # 0 means "use the limits the sensor reports".
        rmin = self.min_range if self.min_range > 0.0 else msg.range_min
        rmax = self.max_range if self.max_range > 0.0 else msg.range_max
        msg.ranges = filter_ranges(msg.ranges, msg.angle_min, msg.angle_increment,
                                   rmin, rmax, self.masks, self.median_window)
        msg.range_min, msg.range_max = float(rmin), float(rmax)
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ScanFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
