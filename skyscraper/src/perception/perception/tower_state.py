"""Tower state estimation from the depth cloud.

Looks at a box around the tower center (published by the orchestrator on
/skyscraper/tower_center, latched) and measures:
  height   = top z (98th percentile) - local table z (median of a ring around the tower)
  center, yaw = minAreaRect of the TOP layer's points (points within 0.6*block height of the top)
Publishes /tower_state std_msgs/Float32MultiArray:
  [height_m, center_x, center_y, yaw_rad, num_layers_estimated, top_layer_area_m2]
(yaw is of the rect's first long edge; only meaningful modulo 90 deg for a full layer.)
and /tower_debug_image (bgr8 top-down height map of the box).
"""

import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Float32MultiArray

from perception import block_geometry as bg
from perception import cloud_utils as cu
from skyscraper_common.ros_params import declare_config_params, read_config

PARAMS = [
    'BASE_FRAME', 'POINTCLOUD_TOPIC', 'TABLE_Z', 'BLOCK_HEIGHT', 'BLOCK_Z_MIN_ABOVE_TABLE',
    'TOWER_BOX_HALF', 'TOWER_TABLE_RING', 'TOWER_MIN_POINTS', 'TOPDOWN_PX_PER_M',
    'MORPH_KERNEL_PX', 'PROCESS_PERIOD_SEC', 'NUM_LAYERS',
]

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def measure_tower(p, center, c):
    """Return (state list, debug image) for base-frame points p (Nx3)."""
    cx, cy = center
    d = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
    r_in, r_out = c.TOWER_TABLE_RING
    ring = p[(d >= r_in) & (d <= r_out)]
    if c.TABLE_Z is not None:
        table_z = c.TABLE_Z
    elif len(ring) > 0:
        table_z = float(np.median(ring[:, 2]))
    else:
        return None, None
    half = c.TOWER_BOX_HALF
    box = p[(np.abs(p[:, 0] - cx) <= half) & (np.abs(p[:, 1] - cy) <= half)]
    tower = box[box[:, 2] > table_z + c.BLOCK_Z_MIN_ABOVE_TABLE]
    xr, yr = (cx - half, cx + half), (cy - half, cy + half)
    ppm = float(c.TOPDOWN_PX_PER_M)
    if len(tower) < c.TOWER_MIN_POINTS:
        empty = np.zeros(bg.image_shape(xr, yr, ppm), np.uint8)
        return [0.0, cx, cy, 0.0, 0.0, 0.0], cv2.cvtColor(empty, cv2.COLOR_GRAY2BGR)
    top_z = float(np.percentile(tower[:, 2], 98))
    height = top_z - table_z
    top = tower[tower[:, 2] > top_z - 0.6 * c.BLOCK_HEIGHT]
    occ = bg.make_topdown(top[:, :2], xr, yr, ppm, int(c.MORPH_KERNEL_PX))
    ys, xs = np.nonzero(occ)
    if len(xs) < 10:
        return [height, cx, cy, 0.0, 0.0, 0.0], cv2.cvtColor(occ, cv2.COLOR_GRAY2BGR)
    rect = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
    mx, my = bg.px_to_world(rect[0][0], rect[0][1], xr, yr, ppm)
    yaw = bg.rect_long_axis_yaw(rect)
    area = len(xs) / (ppm * ppm)
    n_layers = float(min(round(height / c.BLOCK_HEIGHT), c.NUM_LAYERS + 2))

    # debug image: all tower points colored by height, top-layer rect in green
    h_occ = np.zeros(occ.shape, np.uint8)
    col, row = bg.world_to_px(tower[:, 0], tower[:, 1], xr, yr, ppm)
    ok = (col >= 0) & (col < occ.shape[1]) & (row >= 0) & (row < occ.shape[0])
    scale = 255.0 / max(height, 1e-3)
    h_occ[row[ok].astype(int), col[ok].astype(int)] = np.clip(
        (tower[ok, 2] - table_z) * scale, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(h_occ, cv2.COLORMAP_JET)
    cv2.drawContours(img, [cv2.boxPoints(rect).astype(np.int32)], 0, (0, 255, 0), 2)
    cv2.putText(img, f'h={height * 1000:.0f}mm L={n_layers:.0f}', (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return [height, float(mx), float(my), yaw, n_layers, area], img


class TowerState(Node):
    def __init__(self):
        super().__init__('tower_state')
        declare_config_params(self, PARAMS)
        c = read_config(self, PARAMS)
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.center = None
        self.state_pub = self.create_publisher(Float32MultiArray, '/tower_state', 1)
        self.img_pub = self.create_publisher(Image, '/tower_debug_image', 1)
        self.create_subscription(PointStamped, '/skyscraper/tower_center', self.center_cb, LATCHED)
        self.create_subscription(PointCloud2, c.POINTCLOUD_TOPIC, self.cloud_cb, 1)
        self.last_t = 0.0
        self.get_logger().info('tower_state waiting for /skyscraper/tower_center')

    def center_cb(self, msg):
        self.center = (msg.point.x, msg.point.y)
        self.get_logger().info(f'Tower center set to ({msg.point.x:.3f}, {msg.point.y:.3f})')

    def cloud_cb(self, msg):
        if self.center is None:
            return
        c = read_config(self, PARAMS)
        if time.time() - self.last_t < c.PROCESS_PERIOD_SEC:
            return
        self.last_t = time.time()
        T = cu.lookup_matrix(self.tf_buffer, c.BASE_FRAME, msg.header.frame_id,
                             msg.header.stamp, self.get_logger())
        if T is None:
            return
        xyz, _ = cu.read_cloud(msg)
        state, img = measure_tower(cu.transform(xyz, T), self.center, c)
        if state is None:
            self.get_logger().info('Tower spot not in camera view. Normal while the arm is '
                                   'away from the observe pose', throttle_duration_sec=5.0)
            return
        out = Float32MultiArray()
        out.data = [float(v) for v in state]
        self.state_pub.publish(out)
        im = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
        im.header.stamp = msg.header.stamp
        im.header.frame_id = c.BASE_FRAME
        self.img_pub.publish(im)


def main(args=None):
    rclpy.init(args=args)
    node = TowerState()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
