"""Block detector: depth z-band segmentation -> top-down image -> minAreaRect.

Publishes
  /block_poses        geometry_msgs/PoseArray (base_link): center at block-top height,
                      orientation = yaw of the block LONG axis, in [-90, 90) deg
  /table_z            geometry_msgs/PointStamped: z = table height used for this frame
  /block_debug_image  sensor_msgs/Image (bgr8) annotated top-down view
  /block_markers      visualization_msgs/MarkerArray boxes for rviz
"""

import math
import time

import numpy as np
import rclpy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, PointStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from visualization_msgs.msg import Marker, MarkerArray

from perception import block_geometry as bg
from perception import cloud_utils as cu
from skyscraper_common.geometry import yaw_to_quat
from skyscraper_common.ros_params import declare_config_params, read_config

PARAMS = [
    'BASE_FRAME', 'POINTCLOUD_TOPIC', 'TABLE_Z', 'WORKSPACE_X', 'WORKSPACE_Y',
    'BLOCK_Z_MIN_ABOVE_TABLE', 'BLOCK_Z_MAX_ABOVE_TABLE', 'BLOCK_LENGTH', 'BLOCK_WIDTH',
    'BLOCK_HEIGHT', 'BLOCK_AREA_TOL', 'TOPDOWN_PX_PER_M', 'MORPH_KERNEL_PX',
    'USE_BLOCK_COLOR_FILTER', 'BLOCK_H_MIN', 'BLOCK_H_MAX', 'BLOCK_S_MIN', 'BLOCK_V_MIN',
    'PROCESS_PERIOD_SEC',
]


class BlockDetector(Node):
    def __init__(self):
        super().__init__('block_detector')
        declare_config_params(self, PARAMS)
        self.cfg = read_config(self, PARAMS)
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pose_pub = self.create_publisher(PoseArray, '/block_poses', 1)
        self.table_pub = self.create_publisher(PointStamped, '/table_z', 1)
        self.img_pub = self.create_publisher(Image, '/block_debug_image', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/block_markers', 1)
        self.create_subscription(PointCloud2, self.cfg.POINTCLOUD_TOPIC, self.cloud_cb, 1)
        self.last_t = 0.0
        self.get_logger().info(f'block_detector listening on {self.cfg.POINTCLOUD_TOPIC}')

    def cloud_cb(self, msg):
        c = self.cfg = read_config(self, PARAMS)    # live params
        if time.time() - self.last_t < c.PROCESS_PERIOD_SEC:
            return
        self.last_t = time.time()
        T = cu.lookup_matrix(self.tf_buffer, c.BASE_FRAME, msg.header.frame_id,
                             msg.header.stamp, self.get_logger())
        if T is None:
            return
        xyz, rgb = cu.read_cloud(msg, with_rgb=c.USE_BLOCK_COLOR_FILTER)
        p = cu.transform(xyz, T)
        ws = cu.workspace_mask(p, c.WORKSPACE_X, c.WORKSPACE_Y)
        p = p[ws]
        if rgb is not None:
            rgb = rgb[ws]
        if len(p) == 0:
            self.get_logger().warn('No points in workspace', throttle_duration_sec=2.0)
            return

        table_z = c.TABLE_Z if c.TABLE_Z is not None else bg.estimate_table_z(p[:, 2])
        z = p[:, 2]
        band = (z > table_z + c.BLOCK_Z_MIN_ABOVE_TABLE) & (z < table_z + c.BLOCK_Z_MAX_ABOVE_TABLE)
        if rgb is not None:
            hsv = cu.rgb_to_hsv(rgb)
            band &= cu.hsv_mask(hsv, c.BLOCK_H_MIN, c.BLOCK_H_MAX, c.BLOCK_S_MIN, c.BLOCK_V_MIN)
        pts = p[band]

        ppm = float(c.TOPDOWN_PX_PER_M)
        occ = bg.make_topdown(pts[:, :2], c.WORKSPACE_X, c.WORKSPACE_Y, ppm, int(c.MORPH_KERNEL_PX))
        blocks, rejected = bg.find_blocks(occ, c.WORKSPACE_X, c.WORKSPACE_Y, ppm,
                                          c.BLOCK_LENGTH, c.BLOCK_WIDTH, c.BLOCK_AREA_TOL)

        # block top height: high percentile of band points near each center
        for b in blocks:
            near = np.hypot(pts[:, 0] - b['x'], pts[:, 1] - b['y']) < c.BLOCK_WIDTH / 2
            b['z'] = float(np.percentile(pts[near, 2], 90)) if near.any() \
                else table_z + c.BLOCK_HEIGHT

        self.publish(msg.header.stamp, blocks, table_z, c)
        img = bg.draw_debug(occ, blocks, rejected, c.WORKSPACE_X, c.WORKSPACE_Y, ppm)
        out = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
        out.header.stamp = msg.header.stamp
        out.header.frame_id = c.BASE_FRAME
        self.img_pub.publish(out)

    def publish(self, stamp, blocks, table_z, c):
        pa = PoseArray()
        pa.header.stamp = stamp
        pa.header.frame_id = c.BASE_FRAME
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for i, b in enumerate(blocks):
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = b['x'], b['y'], b['z']
            qx, qy, qz, qw = yaw_to_quat(b['yaw'])
            pose.orientation.x, pose.orientation.y = qx, qy
            pose.orientation.z, pose.orientation.w = qz, qw
            pa.poses.append(pose)
            m = Marker()
            m.header = pa.header
            m.ns, m.id, m.type, m.action = 'blocks', i, Marker.CUBE, Marker.ADD
            m.pose = Pose()
            m.pose.position.x, m.pose.position.y = b['x'], b['y']
            m.pose.position.z = b['z'] - c.BLOCK_HEIGHT / 2
            m.pose.orientation = pose.orientation
            m.scale.x, m.scale.y, m.scale.z = c.BLOCK_LENGTH, c.BLOCK_WIDTH, c.BLOCK_HEIGHT
            m.color.r, m.color.g, m.color.b, m.color.a = 0.9, 0.7, 0.3, 0.8
            markers.markers.append(m)
        self.pose_pub.publish(pa)
        tz = PointStamped()
        tz.header = pa.header
        tz.point.z = float(table_z)
        self.table_pub.publish(tz)
        self.marker_pub.publish(markers)
        self.get_logger().info(
            f'{len(blocks)} blocks, table_z={table_z:.3f}: ' + ', '.join(
                f"({b['x']:.3f},{b['y']:.3f},{math.degrees(b['yaw']):.0f}deg)" for b in blocks),
            throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = BlockDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
