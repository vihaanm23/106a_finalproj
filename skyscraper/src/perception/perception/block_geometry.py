"""Pure numpy/OpenCV geometry for top-down block finding (no ROS, unit-tested).

Top-down image convention: column grows with +x, row grows with -y (so +y is up
in the image), origin at (x_range[0], y_range[1]); `ppm` pixels per meter.
"""

import math

import cv2
import numpy as np

from skyscraper_common.geometry import normalize_block_yaw


def image_shape(x_range, y_range, ppm):
    w = int(math.ceil((x_range[1] - x_range[0]) * ppm))
    h = int(math.ceil((y_range[1] - y_range[0]) * ppm))
    return h, w


def world_to_px(x, y, x_range, y_range, ppm):
    col = (np.asarray(x) - x_range[0]) * ppm
    row = (y_range[1] - np.asarray(y)) * ppm
    return col, row


def px_to_world(col, row, x_range, y_range, ppm):
    return x_range[0] + col / ppm, y_range[1] - row / ppm


def make_topdown(points_xy, x_range, y_range, ppm, kernel_px=7):
    """Occupancy image (uint8 0/255) of xy points, holes closed by morphology."""
    h, w = image_shape(x_range, y_range, ppm)
    img = np.zeros((h, w), np.uint8)
    if len(points_xy) == 0:
        return img
    col, row = world_to_px(points_xy[:, 0], points_xy[:, 1], x_range, y_range, ppm)
    col = col.astype(np.int32)
    row = row.astype(np.int32)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    img[row[ok], col[ok]] = 255
    if kernel_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_px, kernel_px))
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return img


def rect_long_axis_yaw(rect):
    """Yaw (base frame, [-pi/2, pi/2)) of the long side of a cv2.minAreaRect in image px."""
    pts = cv2.boxPoints(rect)
    e1 = pts[1] - pts[0]
    e2 = pts[2] - pts[1]
    e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    # image col -> +x, image row -> -y
    return normalize_block_yaw(math.atan2(-float(e[1]), float(e[0])))


def find_blocks(occ, x_range, y_range, ppm, block_l, block_w, tol):
    """Connected components that look like one block lying flat.

    Returns (blocks, rejected): lists of dicts with x, y, yaw, length, width, area_px, rect.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    exp_area = block_l * block_w * ppm * ppm
    blocks, rejected = [], []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 0.2 * exp_area:
            continue                       # specks: ignore silently
        ys, xs = np.nonzero(labels == i)
        rect = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
        (cx, cy), (rw, rh) = rect[0], rect[1]
        length = max(rw, rh) / ppm
        width = min(rw, rh) / ppm
        x, y = px_to_world(cx, cy, x_range, y_range, ppm)
        d = {'x': float(x), 'y': float(y), 'yaw': rect_long_axis_yaw(rect),
             'length': length, 'width': width, 'area_px': int(area), 'rect': rect}
        ok = (abs(area - exp_area) <= tol * exp_area
              and abs(length - block_l) <= tol * block_l
              and abs(width - block_w) <= tol * block_w)
        (blocks if ok else rejected).append(d)
    return blocks, rejected


def draw_debug(occ, blocks, rejected, x_range, y_range, ppm, extra_circles=()):
    """BGR image: occupancy in gray, accepted blocks green, rejected red."""
    img = cv2.cvtColor(occ // 2, cv2.COLOR_GRAY2BGR)
    for color, items in (((0, 255, 0), blocks), ((0, 0, 255), rejected)):
        for k, d in enumerate(items):
            box = cv2.boxPoints(d['rect']).astype(np.int32)
            cv2.drawContours(img, [box], 0, color, 2)
            c = (int(d['rect'][0][0]), int(d['rect'][0][1]))
            if color == (0, 255, 0):
                cv2.putText(img, f"{k}:{math.degrees(d['yaw']):.0f}", c,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    for (x, y, r, color) in extra_circles:
        col, row = world_to_px(x, y, x_range, y_range, ppm)
        cv2.circle(img, (int(col), int(row)), int(r * ppm), color, 2)
    return img


def estimate_table_z(z):
    """Table height: median z of workspace points (table dominates the view, as in lab5)."""
    if len(z) == 0:
        return None
    return float(np.median(z))
