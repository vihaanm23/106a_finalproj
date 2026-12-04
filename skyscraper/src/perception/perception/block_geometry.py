"""Pure numpy/OpenCV geometry for top-down color block finding (no ROS, unit-tested).

Top-down image convention: column grows with +x, row grows with -y (so +y is up
in the image), origin at (x_range[0], y_range[1]); `ppm` pixels per meter.
The top-down RGB image is the colored point cloud (already in base_link) drawn
from above, so blob centroids and minAreaRect angles are directly in base_link.
"""

import math

import cv2
import numpy as np

from skyscraper_common.geometry import normalize_block_yaw

# BGR drawing color per block color name (debug image)
DRAW_BGR = {'red': (0, 0, 255), 'green': (0, 255, 0), 'blue': (255, 0, 0),
            'purple': (255, 0, 160)}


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


def _pixels(points_xy, x_range, y_range, ppm, shape):
    col, row = world_to_px(points_xy[:, 0], points_xy[:, 1], x_range, y_range, ppm)
    col = col.astype(np.int32)
    row = row.astype(np.int32)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    return row, col, ok


def clean_mask(mask, kernel_px=7):
    """Close holes between cloud points, then remove specks."""
    if kernel_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_px, kernel_px))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return mask


def make_topdown(points_xy, x_range, y_range, ppm, kernel_px=7):
    """Occupancy image (uint8 0/255) of xy points, holes closed (used by tower_state)."""
    shape = image_shape(x_range, y_range, ppm)
    img = np.zeros(shape, np.uint8)
    if len(points_xy) == 0:
        return img
    row, col, ok = _pixels(points_xy, x_range, y_range, ppm, shape)
    img[row[ok], col[ok]] = 255
    return clean_mask(img, kernel_px)


def make_topdown_rgb(points, rgb, x_range, y_range, ppm):
    """Top-down RGB image (uint8 HxWx3, RGB order) of colored base_link points.

    Points are drawn lowest first, so where points overlap the highest one wins.
    Pixels with no point stay black (V = 0, so they never pass a color threshold).
    """
    shape = image_shape(x_range, y_range, ppm)
    img = np.zeros(shape + (3,), np.uint8)
    if len(points) == 0:
        return img
    order = np.argsort(points[:, 2])
    pts, cols = points[order], rgb[order]
    row, col, ok = _pixels(pts[:, :2], x_range, y_range, ppm, shape)
    img[row[ok], col[ok]] = cols[ok]
    return img


def hsv_ranges(flat):
    """[h1, H1, s1, v1, h2, H2, s2, v2, ...] -> [(h_min, h_max, s_min, v_min), ...]."""
    flat = [int(v) for v in flat]
    if len(flat) == 0 or len(flat) % 4:
        raise ValueError(f'HSV list must have 4 numbers per range, got {flat}')
    return [tuple(flat[i:i + 4]) for i in range(0, len(flat), 4)]


def color_mask(hsv_img, flat_ranges, kernel_px=7):
    """OR of all HSV ranges (handles red's hue wraparound), cleaned with morphology."""
    mask = np.zeros(hsv_img.shape[:2], np.uint8)
    for h_min, h_max, s_min, v_min in hsv_ranges(flat_ranges):
        mask |= cv2.inRange(hsv_img, np.array([h_min, s_min, v_min], np.uint8),
                            np.array([h_max, 255, 255], np.uint8))
    return clean_mask(mask, kernel_px)


def rect_long_axis_yaw(rect):
    """Yaw (base frame, [-pi/2, pi/2)) of the long side of a cv2.minAreaRect in image px."""
    pts = cv2.boxPoints(rect)
    e1 = pts[1] - pts[0]
    e2 = pts[2] - pts[1]
    e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    # image col -> +x, image row -> -y
    return normalize_block_yaw(math.atan2(-float(e[1]), float(e[0])))


def find_blobs(mask, x_range, y_range, ppm, block_l, block_w, tol,
               min_area_m2=0.0, max_blobs=10):
    """Largest contours that look like one block lying flat.

    Returns (blocks, rejected): lists of dicts with x, y, yaw, length, width,
    area_m2, rect; blocks sorted largest first, at most max_blobs.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    exp_area = block_l * block_w
    blocks, rejected = [], []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(cnt) / (ppm * ppm)
        if area < min_area_m2:
            break                          # sorted: everything after is smaller
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh) = rect[0], rect[1]
        length = max(rw, rh) / ppm
        width = min(rw, rh) / ppm
        x, y = px_to_world(cx, cy, x_range, y_range, ppm)
        d = {'x': float(x), 'y': float(y), 'yaw': rect_long_axis_yaw(rect),
             'length': length, 'width': width, 'area_m2': area, 'rect': rect}
        ok = (abs(area - exp_area) <= tol * exp_area
              and abs(length - block_l) <= tol * block_l
              and abs(width - block_w) <= tol * block_w)
        if ok and len(blocks) < max_blobs:
            blocks.append(d)
        else:
            rejected.append(d)
    return blocks, rejected


def refine_with_depth(blob, points, table_z, x_range, y_range, ppm, block_l, block_w,
                      block_h, tol, kernel_px=7):
    """Re-measure a color blob's center and yaw from the DEPTH points of the block.

    Color only says which block it is: the RealSense color image is not perfectly
    registered to depth, so a color blob is shifted a few mm (always the same way).
    Here: the points higher than half a block above the table, near the blob, drawn
    from above; the connected region under the blob center -> minAreaRect.
    Returns an updated copy of blob (with 'refined': True), or None when the shape
    does not look like one block (e.g. two blocks touching) -> keep the color result.
    """
    r = block_l / 2 + 0.03
    near = ((points[:, 2] > table_z + 0.5 * block_h)
            & (np.abs(points[:, 0] - blob['x']) < r) & (np.abs(points[:, 1] - blob['y']) < r))
    if near.sum() < 30:
        return None
    occ = make_topdown(points[near, :2], x_range, y_range, ppm, kernel_px)
    n, labels = cv2.connectedComponents(occ)
    if n < 2:
        return None
    col, row = world_to_px(blob['x'], blob['y'], x_range, y_range, ppm)
    col, row = int(col), int(row)
    lab = labels[row, col] if 0 <= row < occ.shape[0] and 0 <= col < occ.shape[1] else 0
    if lab == 0:
        return None
    ys, xs = np.nonzero(labels == lab)
    rect = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
    (cx, cy), (rw, rh) = rect[0], rect[1]
    length, width = max(rw, rh) / ppm, min(rw, rh) / ppm
    area = len(xs) / (ppm * ppm)
    exp_area = block_l * block_w
    if not (abs(area - exp_area) <= tol * exp_area
            and abs(length - block_l) <= tol * block_l
            and abs(width - block_w) <= tol * block_w):
        return None
    x, y = px_to_world(cx, cy, x_range, y_range, ppm)
    out = dict(blob)
    out.update({'x': float(x), 'y': float(y), 'yaw': rect_long_axis_yaw(rect),
                'length': length, 'width': width, 'area_m2': area, 'rect': rect,
                'refined': True, 'color_shift': (float(x) - blob['x'], float(y) - blob['y'])})
    return out


def draw_debug(rgb_img, detections, x_range, y_range, ppm, extra_circles=()):
    """BGR debug image: top-down colors, accepted blobs boxed in their color, rejected in white.

    detections: {color_name: (blocks, rejected)}.
    """
    img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    for color, (blocks, rejected) in detections.items():
        bgr = DRAW_BGR.get(color, (255, 0, 255))
        for d in rejected:
            cv2.drawContours(img, [cv2.boxPoints(d['rect']).astype(np.int32)], 0,
                             (255, 255, 255), 1)
        for k, d in enumerate(blocks):
            cv2.drawContours(img, [cv2.boxPoints(d['rect']).astype(np.int32)], 0, bgr, 3)
            c = (int(d['rect'][0][0]), int(d['rect'][0][1]))
            cv2.putText(img, f"{color[0].upper()}{k}:{math.degrees(d['yaw']):.0f}", c,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for (x, y, r, color) in extra_circles:
        col, row = world_to_px(x, y, x_range, y_range, ppm)
        cv2.circle(img, (int(col), int(row)), int(r * ppm), color, 2)
    return img


def estimate_table_z(z):
    """Table height: median z of workspace points (table dominates the view, as in lab5)."""
    if len(z) == 0:
        return None
    return float(np.median(z))
