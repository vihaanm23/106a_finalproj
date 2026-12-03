"""Small geometry helpers (no ROS). Yaw conventions, quaternions, clustering."""

import math

import numpy as np
from scipy.spatial.transform import Rotation as R


def wrap_to_pi(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def normalize_block_yaw(a):
    """Blocks are 180-deg symmetric: reduce yaw to [-pi/2, pi/2)."""
    return (a + math.pi / 2.0) % math.pi - math.pi / 2.0


def yaw_diff(a, b, period=2.0 * math.pi):
    """Smallest absolute difference between two angles modulo `period`."""
    d = (a - b) % period
    return min(d, period - d)


def axial_mean(yaws, period=math.pi):
    """Mean of angles that are only defined modulo `period` (e.g. block yaw)."""
    k = 2.0 * math.pi / period
    s = np.mean(np.sin(k * np.asarray(yaws)))
    c = np.mean(np.cos(k * np.asarray(yaws)))
    return math.atan2(s, c) / k


def yaw_to_quat(yaw):
    """Pure rotation about z as (x, y, z, w)."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def quat_to_yaw(q):
    """Yaw (rotation about z) of an (x, y, z, w) quaternion."""
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def tool_quat(tool_yaw, down_quat=(0.0, 1.0, 0.0, 0.0)):
    """Down-pointing tool orientation rotated about base z by tool_yaw. (x, y, z, w)."""
    rot = R.from_euler('z', tool_yaw) * R.from_quat(down_quat)
    return tuple(float(v) for v in rot.as_quat())


def grasp_yaw_candidates(block_yaw, offset=math.pi / 2):
    """The two equivalent tool yaws for a 180-deg symmetric block.

    First candidate is in [-pi/2, pi/2) (small wrist rotation from a yaw-0 pose),
    second is the same grasp flipped by 180 deg.
    """
    first = normalize_block_yaw(block_yaw + offset)
    return [first, wrap_to_pi(first + math.pi)]


def cluster_detections(frames, radius, min_fraction=0.5):
    """Consolidate per-frame detections into stable blocks (lab8 snapshot idea).

    frames: list (one per frame) of lists of (x, y, z, yaw).
    Returns list of (x, y, z, yaw, count) using the median position and the axial
    mean of yaw, keeping clusters seen in >= min_fraction of the frames.
    """
    clusters = []   # each: list of detections
    for dets in frames:
        for d in dets:
            best, best_dist = None, radius
            for c in clusters:
                cx = np.median([p[0] for p in c])
                cy = np.median([p[1] for p in c])
                dist = math.hypot(d[0] - cx, d[1] - cy)
                if dist < best_dist:
                    best, best_dist = c, dist
            if best is None:
                clusters.append([d])
            else:
                best.append(d)
    n_frames = max(len(frames), 1)
    out = []
    for c in clusters:
        if len(c) < min_fraction * n_frames:
            continue
        arr = np.asarray(c, dtype=float)
        out.append((float(np.median(arr[:, 0])), float(np.median(arr[:, 1])),
                    float(np.median(arr[:, 2])),
                    normalize_block_yaw(axial_mean(arr[:, 3])), len(c)))
    return out
