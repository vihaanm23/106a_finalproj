"""Color block detector: block poses from the RealSense cloud (and color image for SAM2).

The colored RealSense cloud is transformed to base_link (camera TF); points above the
table are candidates. z = block top (95th percentile); table z is the median of the
workspace points. Two ways to decide which points belong to which block (SEGMENTER,
chosen at startup, launch arg segmenter:=sam2|hsv):

  'sam2' (perception/sam2_segmenter.py): HSV only places a prompt point on each colored
         blob of the color image; SAM2 segments the whole block there, and the cloud
         points that project into that mask are the block. Glare, shadows and tape edges
         no longer cut the mask short and shift the center.
  'hsv'  (lab5 style, no ML): every point's color is converted to HSV; for each block
         color (BLOCK_COLORS, ranges <COLOR>_HSV) the points in range are split into
         separate blocks (block_geometry.blocks_from_points).

Either way each block's center is the MEAN of its top-face points and its yaw is the
principal axis of those points.

Publishes
  /block_poses/<color>   geometry_msgs/PoseArray (base_link), one topic per color label
                         (published every frame, empty if none): center at block-top
                         height, orientation = yaw of the LONG axis in [-90, 90) deg
  /table_z               geometry_msgs/PointStamped: z = table height used for this frame
  /block_debug_image     sensor_msgs/Image (bgr8) top-down view, color-coded boxes
  /block_markers         visualization_msgs/MarkerArray colored boxes for rviz
  /block_sam_debug_image sensor_msgs/Image (bgr8), sam2 only: color image with each
                         block's SAM2 outline and the prompt points
"""

import math
import time

import numpy as np
import rclpy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from visualization_msgs.msg import Marker, MarkerArray

from perception import block_geometry as bg
from perception import cloud_utils as cu
from perception import sam2_segmenter as sam
from skyscraper_common import config
from skyscraper_common.geometry import yaw_to_quat
from skyscraper_common.ros_params import declare_config_params, read_config

COLOR_PARAMS = [f'{c.upper()}_HSV' for c in config.BLOCK_COLORS]
SAM2_PARAMS = [
    'SEGMENTER', 'COLOR_IMAGE_TOPIC', 'COLOR_INFO_TOPIC', 'DEPTH_BODY_FRAME',
    'SAM2_CHECKPOINT', 'SAM2_MODEL_CFG', 'SAM2_DEVICE', 'SAM2_IMAGE_WIDTH',
    'SAM2_MIN_SEED_PX', 'SAM2_SYNC_SLOP_SEC',
]
PARAMS = [
    'BASE_FRAME', 'POINTCLOUD_TOPIC', 'TABLE_Z', 'WORKSPACE_X', 'WORKSPACE_Y',
    'BLOCK_LENGTH', 'BLOCK_WIDTH', 'BLOCK_HEIGHT', 'BLOCK_AREA_TOL', 'MIN_BLOB_AREA',
    'MAX_BLOBS_PER_COLOR', 'TOPDOWN_PX_PER_M', 'MORPH_KERNEL_PX', 'PROCESS_PERIOD_SEC',
    'TOP_FACE_BAND',
] + COLOR_PARAMS + SAM2_PARAMS
MARKER_RGB = {'red': (0.9, 0.1, 0.1), 'green': (0.1, 0.8, 0.1), 'blue': (0.1, 0.2, 0.9)}


class BlockDetector(Node):
    def __init__(self):
        super().__init__('block_detector')
        declare_config_params(self, PARAMS)
        self.cfg = c = read_config(self, PARAMS)
        self.colors = list(config.BLOCK_COLORS)
        self.segmenter = str(c.SEGMENTER).lower()
        if self.segmenter not in ('sam2', 'hsv'):
            raise ValueError(f"SEGMENTER must be 'sam2' or 'hsv', got {c.SEGMENTER!r}")
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pose_pubs = {c: self.create_publisher(PoseArray, f'/block_poses/{c}', 1)
                          for c in self.colors}
        self.table_pub = self.create_publisher(PointStamped, '/table_z', 1)
        self.img_pub = self.create_publisher(Image, '/block_debug_image', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/block_markers', 1)
        self.last_t = 0.0
        if self.segmenter == 'sam2':
            self.setup_sam2(c)
        else:
            self.create_subscription(PointCloud2, c.POINTCLOUD_TOPIC, self.cloud_cb, 1)
        self.get_logger().info(f'block_detector ({self.segmenter}): colors {self.colors} '
                               f'on {c.POINTCLOUD_TOPIC}')

    # ---- SAM2 ------------------------------------------------------------------------
    def setup_sam2(self, c):
        self.get_logger().info(f'Loading SAM2 {c.SAM2_MODEL_CFG} from {c.SAM2_CHECKPOINT}')
        self.sam = sam.Sam2Predictor(c.SAM2_CHECKPOINT, c.SAM2_MODEL_CFG, c.SAM2_DEVICE)
        self.get_logger().info(f'SAM2 ready on {self.sam.device}')
        self.K = None
        self.T_color_cloud = None          # color optical frame <- cloud frame (static)
        self.sam_img_pub = self.create_publisher(Image, '/block_sam_debug_image', 1)
        self.create_subscription(CameraInfo, c.COLOR_INFO_TOPIC, self.info_cb, 1)
        # each cloud is paired with the color image taken at (nearly) the same time
        self.sync = ApproximateTimeSynchronizer(
            [Subscriber(self, PointCloud2, c.POINTCLOUD_TOPIC, qos_profile=2),
             Subscriber(self, Image, c.COLOR_IMAGE_TOPIC, qos_profile=2)],
            queue_size=4, slop=float(c.SAM2_SYNC_SLOP_SEC))
        self.sync.registerCallback(self.cloud_cb)

    def info_cb(self, msg):
        if self.K is None and len(msg.d) and float(np.max(np.abs(msg.d))) > 1e-3:
            self.get_logger().warn(f'Color camera_info has lens distortion {list(msg.d)}; '
                                   'the SAM2 point projection ignores it')
        self.K = np.asarray(msg.k, float).reshape(3, 3)

    def lookup_color_from_cloud(self, color_frame, cloud_frame, depth_body_frame):
        """4x4 color optical frame <- cloud frame: the RealSense depth -> color extrinsic.

        tf_node re-parents the cloud frame (camera_depth_optical_frame) under wrist_3_link,
        which cuts it off from the driver's camera_link tree, so the direct lookup usually
        fails. Then: the driver's depth BODY frame (still in that tree) and the fixed
        body <- optical rotation.
        """
        latest = Time().to_msg()
        T = cu.lookup_matrix(self.tf_buffer, color_frame, cloud_frame, latest)
        if T is None:
            T = cu.lookup_matrix(self.tf_buffer, color_frame, depth_body_frame, latest,
                                 self.get_logger())
            if T is None:
                return None
            T = T @ sam.BODY_FROM_OPTICAL
        t = T[:3, 3]
        self.get_logger().info(f'{color_frame} <- {cloud_frame}: t = '
                               f'{np.round(t, 4).tolist()} m')
        if np.linalg.norm(t) > 0.1:
            self.get_logger().warn('Depth -> color offset over 10 cm: check DEPTH_BODY_FRAME '
                                   'and the RealSense TF frames')
        return T

    def detect_sam2(self, xyz_cloud, p_base, cloud_frame, image_msg, c):
        """SAM2 detections, or None while camera_info / the depth -> color TF are missing."""
        if self.K is None:
            self.get_logger().warn(f'Waiting for {c.COLOR_INFO_TOPIC}',
                                   throttle_duration_sec=2.0)
            return None
        if self.T_color_cloud is None:
            self.T_color_cloud = self.lookup_color_from_cloud(
                image_msg.header.frame_id, cloud_frame, c.DEPTH_BODY_FRAME)
            if self.T_color_cloud is None:
                return None
        t0 = time.time()
        img = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding='rgb8')
        rgb, K = sam.scale_image(img, self.K, int(c.SAM2_IMAGE_WIDTH))
        p_cam = cu.transform(xyz_cloud, self.T_color_cloud)
        detections, prompts = sam.detect_blocks(self.sam, rgb, K, p_cam, p_base,
                                                self.colors, c)
        out = self.bridge.cv2_to_imgmsg(sam.draw_overlay(rgb, detections, prompts),
                                        encoding='bgr8')
        out.header = image_msg.header
        self.sam_img_pub.publish(out)
        n = sum(len(v) for v in prompts.values())
        self.get_logger().info(f'SAM2: {n} prompts in {time.time() - t0:.2f} s',
                               throttle_duration_sec=10.0)
        return detections

    # ---- every frame -----------------------------------------------------------------
    def cloud_cb(self, msg, image_msg=None):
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
        xyz, p, rgb = xyz[ws], p[ws], rgb[ws]
        if len(p) == 0:
            self.get_logger().warn('No points in workspace', throttle_duration_sec=2.0)
            return
        table_z = c.TABLE_Z if c.TABLE_Z is not None else bg.estimate_table_z(p[:, 2])

        ppm = float(c.TOPDOWN_PX_PER_M)
        above = p[:, 2] > table_z + 0.5 * c.BLOCK_HEIGHT  # block tops, not the table
        if image_msg is not None:                         # SEGMENTER = sam2
            detections = self.detect_sam2(xyz[above], p[above], msg.header.frame_id,
                                          image_msg, c)
            if detections is None:
                return
        else:                                             # SEGMENTER = hsv
            hsv = cu.rgb_to_hsv(rgb)                      # per-point HSV (lab5)
            detections = {}
            for color in self.colors:
                mask = cu.hsv_mask_ranges(hsv, getattr(c, f'{color.upper()}_HSV')) & above
                detections[color] = bg.blocks_from_points(
                    p[mask], c.WORKSPACE_X, c.WORKSPACE_Y, ppm, c.BLOCK_LENGTH,
                    c.BLOCK_WIDTH, c.BLOCK_AREA_TOL, c.MIN_BLOB_AREA,
                    int(c.MAX_BLOBS_PER_COLOR), int(c.MORPH_KERNEL_PX),
                    top_band=c.TOP_FACE_BAND)
        top_rgb = bg.make_topdown_rgb(p, rgb, c.WORKSPACE_X, c.WORKSPACE_Y, ppm)   # debug view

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
                summary.append(f"{color}({b['x']:.3f},{b['y']:.3f},{math.degrees(b['yaw']):.0f}deg)")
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
    # SAM2 can take a second per frame: keep TF updating in other threads meanwhile
    executor = MultiThreadedExecutor() if node.segmenter == 'sam2' else SingleThreadedExecutor()
    executor.add_node(node)
    executor.spin()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
