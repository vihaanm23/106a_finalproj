"""Colored-tape detector (tower base marker), adapted from lab5 process_pointcloud.

Publishes
  /tape_pose    geometry_msgs/PointStamped (base_link): median of tape points
  /tape_points  sensor_msgs/PointCloud2 of the tape points (rviz)
Tape color: TAPE_COLOR (default purple), thresholds <TAPE_COLOR>_HSV from config.py.
Tune with: ros2 run perception hsv_tuner --ros-args -p color:=purple   (press p)
"""

import time

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2

from perception import cloud_utils as cu
from perception.block_geometry import estimate_table_z
from skyscraper_common import config
from skyscraper_common.ros_params import declare_config_params, read_config

HSV_PARAMS = [n for n in dir(config) if n.endswith('_HSV')]    # RED_HSV, PURPLE_HSV, ...
PARAMS = [
    'BASE_FRAME', 'POINTCLOUD_TOPIC', 'TABLE_Z', 'WORKSPACE_X', 'WORKSPACE_Y',
    'TAPE_COLOR', 'TAPE_MIN_POINTS', 'TAPE_MAX_Z_ABOVE_TABLE', 'PROCESS_PERIOD_SEC',
    'BLOCK_COLORS',
] + HSV_PARAMS


class TapeDetector(Node):
    def __init__(self):
        super().__init__('tape_detector')
        declare_config_params(self, PARAMS)
        c = read_config(self, PARAMS)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pose_pub = self.create_publisher(PointStamped, '/tape_pose', 1)
        self.points_pub = self.create_publisher(PointCloud2, '/tape_points', 1)
        self.create_subscription(PointCloud2, c.POINTCLOUD_TOPIC, self.cloud_cb, 1)
        self.last_t = 0.0
        self.get_logger().info(f'tape_detector: {c.TAPE_COLOR} tape, HSV {self.ranges(c)}')
        if c.TAPE_COLOR in c.BLOCK_COLORS:
            self.get_logger().warn(f'TAPE_COLOR {c.TAPE_COLOR} is also a block color: '
                                   'blocks will be mistaken for tape')

    def ranges(self, c):
        name = f'{c.TAPE_COLOR.upper()}_HSV'
        if not hasattr(c, name):
            raise ValueError(f'No {name} in config.py for TAPE_COLOR={c.TAPE_COLOR}')
        return getattr(c, name)

    def cloud_cb(self, msg):
        c = read_config(self, PARAMS)
        if time.time() - self.last_t < c.PROCESS_PERIOD_SEC:
            return
        self.last_t = time.time()
        T = cu.lookup_matrix(self.tf_buffer, c.BASE_FRAME, msg.header.frame_id,
                             msg.header.stamp, self.get_logger())
        if T is None:
            return
        xyz, rgb = cu.read_cloud(msg, with_rgb=True)
        p = cu.transform(xyz, T)
        ws = cu.workspace_mask(p, c.WORKSPACE_X, c.WORKSPACE_Y)
        p, rgb = p[ws], rgb[ws]
        if len(p) == 0:
            return
        table_z = c.TABLE_Z if c.TABLE_Z is not None else estimate_table_z(p[:, 2])
        hsv = cu.rgb_to_hsv(rgb)
        mask = cu.hsv_mask_ranges(hsv, [int(v) for v in self.ranges(c)])
        mask &= p[:, 2] <= table_z + c.TAPE_MAX_Z_ABOVE_TABLE
        tape = p[mask]
        if len(tape) < c.TAPE_MIN_POINTS:
            self.get_logger().info(f'Tape not in view ({len(tape)} pts). Normal while the arm is '
                                   'away from the observe pose', throttle_duration_sec=5.0)
            return
        out = PointStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = c.BASE_FRAME
        out.point.x = float(np.median(tape[:, 0]))
        out.point.y = float(np.median(tape[:, 1]))
        out.point.z = float(np.median(tape[:, 2]))
        self.pose_pub.publish(out)
        self.points_pub.publish(pc2.create_cloud_xyz32(out.header, tape.tolist()))
        self.get_logger().info(
            f'Tape at ({out.point.x:.3f}, {out.point.y:.3f}, {out.point.z:.3f}), {len(tape)} pts',
            throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = TapeDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
