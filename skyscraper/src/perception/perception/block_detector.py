"""Color block detector: top-down RGB image -> per-color HSV masks -> contours -> minAreaRect.

The colored RealSense cloud is transformed to base_link (camera TF) and drawn from
above as an RGB image. For each block color (BLOCK_COLORS, ranges <COLOR>_HSV) we
threshold HSV, clean with morphology, keep the largest contours whose area and
sides match a BLOCK_LENGTH x BLOCK_WIDTH footprint, and take centroid + long-axis
yaw from cv2.minAreaRect. The z of each block comes from the depth points at the
centroid (block top); table z is the median of the workspace points.

Publishes
  /block_poses/<color> geometry_msgs/PoseArray (base_link), one topic per color label
                       (published every frame, empty if none): center at block-top
                       height, orientation = yaw of the LONG axis in [-90, 90) deg
  /table_z             geometry_msgs/PointStamped: z = table height used for this frame
  /block_debug_image   sensor_msgs/Image (bgr8) top-down view, color-coded boxes
  /block_markers       visualization_msgs/MarkerArray colored boxes for rviz
"""

import math
import time

import cv2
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
from skyscraper_common import config
from skyscraper_common.geometry import yaw_to_quat
from skyscraper_common.ros_params import declare_config_params, read_config

COLOR_PARAMS = [f'{c.upper()}_HSV' for c in config.BLOCK_COLORS]
PARAMS = [
    'BASE_FRAME', 'POINTCLOUD_TOPIC', 'TABLE_Z', 'WORKSPACE_X', 'WORKSPACE_Y',
    'BLOCK_LENGTH', 'BLOCK_WIDTH', 'BLOCK_HEIGHT', 'BLOCK_AREA_TOL', 'MIN_BLOB_AREA',
    'MAX_BLOBS_PER_COLOR', 'TOPDOWN_PX_PER_M', 'MORPH_KERNEL_PX', 'PROCESS_PERIOD_SEC',
    'DEPTH_REFINE',
] + COLOR_PARAMS
MARKER_RGB = {'red': (0.9, 0.1, 0.1), 'green': (0.1, 0.8, 0.1), 'blue': (0.1, 0.2, 0.9)}


class BlockDetector(Node):
    def __init__(self):
        super().__init__('block_detector')
        declare_config_params(self, PARAMS)
        self.cfg = read_config(self, PARAMS)
        self.colors = list(config.BLOCK_COLORS)
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pose_pubs = {c: self.create_publisher(PoseArray, f'/block_poses/{c}', 1)
                          for c in self.colors}
        self.table_pub = self.create_publisher(PointStamped, '/table_z', 1)
        self.img_pub = self.create_publisher(Image, '/block_debug_image', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/block_markers', 1)
        self.create_subscription(PointCloud2, self.cfg.POINTCLOUD_TOPIC, self.cloud_cb, 1)
        self.last_t = 0.0
        self.get_logger().info(f'block_detector: colors {self.colors} on {self.cfg.POINTCLOUD_TOPIC}')

    def cloud_cb(self, msg):
        c = self.cfg = read_config(self, PARAMS)    # live params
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
            self.get_logger().warn('No points in workspace', throttle_duration_sec=2.0)
            return
        table_z = c.TABLE_Z if c.TABLE_Z is not None else bg.estimate_table_z(p[:, 2])

        ppm = float(c.TOPDOWN_PX_PER_M)
        top_rgb = bg.make_topdown_rgb(p, rgb, c.WORKSPACE_X, c.WORKSPACE_Y, ppm)
        hsv = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2HSV)
        detections = {}
        for color in self.colors:
            mask = bg.color_mask(hsv, getattr(c, f'{color.upper()}_HSV'), int(c.MORPH_KERNEL_PX))
            blocks, rejected = bg.find_blobs(mask, c.WORKSPACE_X, c.WORKSPACE_Y, ppm,
                                             c.BLOCK_LENGTH, c.BLOCK_WIDTH, c.BLOCK_AREA_TOL,
                                             c.MIN_BLOB_AREA, int(c.MAX_BLOBS_PER_COLOR))
            if c.DEPTH_REFINE:   # position + yaw from the block's depth shape, not its color
                for i, b in enumerate(blocks):
                    r = bg.refine_with_depth(b, p, table_z, c.WORKSPACE_X, c.WORKSPACE_Y, ppm,
                                             c.BLOCK_LENGTH, c.BLOCK_WIDTH, c.BLOCK_HEIGHT,
                                             c.BLOCK_AREA_TOL, int(c.MORPH_KERNEL_PX))
                    if r is not None:
                        blocks[i] = r
            for b in blocks:     # block top z from the depth points at the centroid
                near = np.hypot(p[:, 0] - b['x'], p[:, 1] - b['y']) < c.BLOCK_WIDTH / 4
                b['z'] = float(np.median(p[near, 2])) if near.any() \
                    else table_z + c.BLOCK_HEIGHT
            detections[color] = (blocks, rejected)

        self.publish(msg.header.stamp, detections, table_z, c)
        img = bg.draw_debug(top_rgb, detections, c.WORKSPACE_X, c.WORKSPACE_Y, ppm)
        out = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
        out.header.stamp = msg.header.stamp
        out.header.frame_id = c.BASE_FRAME
        self.img_pub.publish(out)

    def publish(self, stamp, detections, table_z, c):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        summary = []
        for color, (blocks, _rej) in detections.items():
            pa = PoseArray()
            pa.header.stamp = stamp
            pa.header.frame_id = c.BASE_FRAME
            for b in blocks:
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = b['x'], b['y'], b['z']
                qx, qy, qz, qw = yaw_to_quat(b['yaw'])
                pose.orientation.x, pose.orientation.y = qx, qy
                pose.orientation.z, pose.orientation.w = qz, qw
                pa.poses.append(pose)
                m = Marker()
                m.header = pa.header
                m.ns, m.id = color, len(markers.markers)
                m.type, m.action = Marker.CUBE, Marker.ADD
                m.pose.position.x, m.pose.position.y = b['x'], b['y']
                m.pose.position.z = b['z'] - c.BLOCK_HEIGHT / 2
                m.pose.orientation = pose.orientation
                m.scale.x, m.scale.y, m.scale.z = c.BLOCK_LENGTH, c.BLOCK_WIDTH, c.BLOCK_HEIGHT
                m.color.r, m.color.g, m.color.b = MARKER_RGB.get(color, (0.8, 0.8, 0.8))
                m.color.a = 0.8
                markers.markers.append(m)
                shift = b.get('color_shift')
                tag = (f" depth-fix {shift[0] * 1000:+.0f},{shift[1] * 1000:+.0f}mm" if shift
                       else ' color-only')
                summary.append(f"{color}({b['x']:.3f},{b['y']:.3f},{math.degrees(b['yaw']):.0f}deg"
                               f"{tag})")
            self.pose_pubs[color].publish(pa)
        tz = PointStamped()
        tz.header.stamp = stamp
        tz.header.frame_id = c.BASE_FRAME
        tz.point.z = float(table_z)
        self.table_pub.publish(tz)
        self.marker_pub.publish(markers)
        self.get_logger().info(f'{len(summary)} blocks, table_z={table_z:.3f}: ' + ', '.join(summary),
                               throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = BlockDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
