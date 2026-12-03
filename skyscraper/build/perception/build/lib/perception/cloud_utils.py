"""PointCloud2 -> base_link numpy helpers shared by the perception nodes.

Same math as lab5's do_transform_cloud(), but done with one 4x4 matrix in numpy:
faster in Python, and the per-point RGB rows stay aligned with the xyz rows.
"""

import cv2
import numpy as np
from rclpy.duration import Duration
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from sensor_msgs_py import point_cloud2 as pc2


def lookup_matrix(tf_buffer, target, source, stamp, logger=None):
    """4x4 transform target <- source at the cloud stamp (falls back to latest)."""
    for t in (Time.from_msg(stamp), Time()):
        try:
            tf = tf_buffer.lookup_transform(target, source, t, timeout=Duration(seconds=0.2))
            q = tf.transform.rotation
            p = tf.transform.translation
            T = np.eye(4)
            T[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [p.x, p.y, p.z]
            return T
        except Exception as e:  # noqa: BLE001  (tf2 raises several exception types)
            err = e
    if logger is not None:
        logger.warn(f'TF {target} <- {source} unavailable: {err}', throttle_duration_sec=2.0)
    return None


def read_cloud(msg, with_rgb=False):
    """Return (xyz Nx3 float32 in the cloud frame, rgb Nx3 uint8 or None), NaNs dropped."""
    fields = ('x', 'y', 'z', 'rgb') if with_rgb else ('x', 'y', 'z')
    pts = pc2.read_points(msg, field_names=fields, skip_nans=False)
    valid = ~(np.isnan(pts['x']) | np.isnan(pts['y']) | np.isnan(pts['z']))
    xyz = np.column_stack((pts['x'][valid], pts['y'][valid], pts['z'][valid]))
    xyz = xyz.astype(np.float32, copy=False)
    rgb = None
    if with_rgb:
        packed = np.ascontiguousarray(pts['rgb'][valid], dtype=np.float32).view(np.uint32)
        rgb = np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255],
                       axis=1).astype(np.uint8)
    return xyz, rgb


def transform(xyz, T):
    return (xyz @ T[:3, :3].T + T[:3, 3]).astype(np.float32, copy=False)


def rgb_to_hsv(rgb):
    """Per-point HSV (OpenCV ranges, H 0..179). Input is RGB order, as in lab5."""
    return cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)


def hsv_mask(hsv, h_min, h_max, s_min, v_min):
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    return (h >= h_min) & (h <= h_max) & (s >= s_min) & (v >= v_min)


def hsv_mask_ranges(hsv, flat_ranges):
    """OR of several (h_min, h_max, s_min, v_min) ranges given as a flat list of 4s."""
    mask = np.zeros(len(hsv), bool)
    for i in range(0, len(flat_ranges) - 3, 4):
        mask |= hsv_mask(hsv, *flat_ranges[i:i + 4])
    return mask


def workspace_mask(p, x_range, y_range):
    return ((p[:, 0] >= x_range[0]) & (p[:, 0] <= x_range[1])
            & (p[:, 1] >= y_range[0]) & (p[:, 1] <= y_range[1]))
