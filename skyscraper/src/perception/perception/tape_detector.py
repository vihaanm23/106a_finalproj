"""Colored-tape detector (tower base marker), adapted from lab5 process_pointcloud.

Publishes
  /tape_pose    geometry_msgs/PointStamped (base_link): median of tape points
  /tape_points  sensor_msgs/PointCloud2 of the tape points (rviz)
Tune with: ros2 run perception hsv_tuner, then `ros2 param set /tape_detector tape_h_min ...`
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
from skyscraper_common.ros_params import declare_config_params, read_config

PARAMS = [
    'BASE_FRAME', 'POINTCLOUD_TOPIC', 'TABLE_Z', 'WORKSPACE_X', 'WORKSPACE_Y',
    'TAPE_COLOR_NAME', 'TAPE_H_MIN', 'TAPE_H_MAX', 'TAPE_S_MIN', 'TAPE_V_MIN',
    'TAPE_MIN_POINTS', 'TAPE_MAX_Z_ABOVE_TABLE', 'PROCESS_PERIOD_SEC',
]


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
        self.get_logger().info(
            f'tape_detector: {c.TAPE_COLOR_NAME} tape, H[{c.TAPE_H_MIN},{c.TAPE_H_MAX}] '
            f'S>={c.TAPE_S_MIN} V>={c.TAPE_V_MIN}')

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
        mask = cu.hsv_mask(hsv, c.TAPE_H_MIN, c.TAPE_H_MAX, c.TAPE_S_MIN, c.TAPE_V_MIN)
        mask &= p[:, 2] <= table_z + c.TAPE_MAX_Z_ABOVE_TABLE
        tape = p[mask]
        if len(tape) < c.TAPE_MIN_POINTS:
            self.get_logger().info(f'Tape not found ({len(tape)} pts)', throttle_duration_sec=2.0)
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
