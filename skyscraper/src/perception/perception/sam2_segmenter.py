"""SAM2 block segmentation: colored blob -> prompt point -> SAM2 mask -> depth points -> pose.

With HSV, the thresholds decide the block's outline pixel by pixel: glare on the tape,
shadows, or tape that stops short of an edge cut pieces off the mask and pull the center
sideways. Here color only says WHERE a block of that color is; SAM2 draws the outline
from the image itself, so the whole top face ends up in the mask.

Per frame (block_detector with SEGMENTER = 'sam2'):
  1. The color image is scaled to SAM2_IMAGE_WIDTH and encoded once by SAM2.
  2. Prompts: for each color, (HSV range AND "a cloud point above the table lands here")
     is split into blobs; the most interior pixel of each blob is one positive point.
  3. SAM2 returns 3 candidate masks per point (e.g. the tape / the block / the block
     plus what touches it).
  4. Every depth point is projected into the color image. The points inside a candidate
     mask are measured as before (block_geometry.measure_block: mean of the top-face
     points, PCA yaw, top-face area); the candidate closest to one BLOCK_LENGTH x
     BLOCK_WIDTH block wins. None within BLOCK_AREA_TOL = no block for that prompt.
  5. Prompts that fall inside a block already found are skipped; duplicates are dropped.

Only Sam2Predictor needs torch / sam2; the rest is numpy + OpenCV and is unit-tested
with a fake predictor (test/test_sam2_segmenter.py).
"""

import math
import os

import cv2
import numpy as np

from perception import block_geometry as bg

# camera_depth_frame (x forward, y left, z up) <- camera_depth_optical_frame (x right,
# y down, z forward): the fixed rotation the RealSense driver publishes between them.
BODY_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0, 0.0],
                              [-1.0, 0.0, 0.0, 0.0],
                              [0.0, -1.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0]])

CHECKPOINT_URL = ('https://dl.fbaipublicfiles.com/segment_anything_2/092824/'
                  'sam2.1_hiera_tiny.pt')


class Sam2Predictor:
    """SAM2 image predictor: encode an image once, then masks for single prompt points."""

    def __init__(self, checkpoint, model_cfg, device='auto'):
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:
            raise RuntimeError(
                f'SEGMENTER is sam2 but SAM2 is not importable ({e}). Install it as in the '
                'README section "SAM2 block segmentation", or launch with segmenter:=hsv'
            ) from e
        path = os.path.expanduser(checkpoint)
        if not os.path.isfile(path):
            raise RuntimeError(
                f'SAM2 checkpoint {path} not found. Download it (tiny model shown):\n'
                f'  mkdir -p ~/sam2_checkpoints && wget -P ~/sam2_checkpoints {CHECKPOINT_URL}')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.torch = torch
        self.device = device
        self.predictor = SAM2ImagePredictor(build_sam2(model_cfg, path, device=device))

    def set_image(self, rgb):
        """Run the image encoder (the slow part) on an RGB uint8 image."""
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)

    def predict_point(self, u, v):
        """(masks (3, H, W) bool, scores (3,)) for one positive point at pixel (u, v)."""
        with self.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=np.array([[u, v]], np.float32),
                point_labels=np.array([1], np.int32), multimask_output=True)
        return masks > 0.5, scores


def scale_image(rgb, K, width):
    """Resize an image to `width` px wide (0, or >= its width: unchanged) and scale its
    3x3 intrinsics K to match, keeping pixel centers aligned. Returns (image, K)."""
    K = np.asarray(K, float).reshape(3, 3)
    h, w = rgb.shape[:2]
    if not width or width >= w:
        return rgb, K
    out_w, out_h = int(width), int(round(h * width / w))
    sx, sy = out_w / w, out_h / h
    K2 = K.copy()
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA), K2


def project(p_cam, K, shape):
    """Nearest pixel (u, v) of points given in the camera's optical frame (pinhole K).

    Returns int arrays (u, v, ok); ok = in front of the camera and inside shape (h, w).
    Lens distortion is ignored.
    """
    z = p_cam[:, 2]
    ok = z > 1e-3
    zs = np.where(ok, z, 1.0)
    u = np.rint(K[0, 0] * p_cam[:, 0] / zs + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * p_cam[:, 1] / zs + K[1, 2]).astype(np.int64)
    ok &= (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return u, v, ok


def above_gate(u, v, shape, kernel_px):
    """uint8 mask (0/255): pixels where a cloud point above the table lands, gaps closed."""
    gate = np.zeros(shape[:2], np.uint8)
    gate[v, u] = 255
    k = max(int(kernel_px), 1)
    return cv2.dilate(gate, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))


def seed_points(hsv_img, flat_ranges, gate, kernel_px, min_px, max_seeds):
    """Prompt points for one color: one deep-inside pixel of each (HSV AND gate) blob.

    The point lies on the blob's ridge (distance to the edge within 90% of the maximum),
    as central as possible: for a block, the middle of its center line.
    Largest blob first; blobs smaller than min_px pixels get none.
    Returns [(u, v, area_px), ...].
    """
    mask = bg.color_mask(hsv_img, flat_ranges, kernel_px)
    if gate is not None:
        mask = cv2.bitwise_and(mask, gate)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    seeds = []
    for k in sorted(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < min_px or len(seeds) >= max_seeds:
            break
        x, y, w, h = (int(s) for s in stats[k, :4])
        blob = np.pad((labels[y:y + h, x:x + w] == k).astype(np.uint8), 1)
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        rs, cs = np.nonzero(dist >= 0.9 * dist.max())
        i = int(np.argmin((rs - rs.mean()) ** 2 + (cs - cs.mean()) ** 2))
        seeds.append((x + int(cs[i]) - 1, y + int(rs[i]) - 1, area))
    return seeds


def pick_block_mask(masks, scores, u, v, pts, c):
    """Of SAM2's candidate masks for one prompt, the one whose points look most like a block.

    masks (K, H, W) bool and scores (K,): SAM2's output. pts (N x 3, base_link, above the
    table) and their pixels u, v. Returns (block, best): block = the best-fitting candidate
    that passes block_fit (or None), best = the best-fitting candidate at all (or None),
    as measure_block dicts plus 'fit_err', 'sam_score' and 'mask_index'.
    """
    block, best = None, None
    for k, m in enumerate(masks):
        d = bg.measure_block(pts[m[v, u]], c.WORKSPACE_X, c.WORKSPACE_Y,
                             float(c.TOPDOWN_PX_PER_M), int(c.MORPH_KERNEL_PX),
                             c.TOP_FACE_BAND)
        if d is None:
            continue
        ok, err = bg.block_fit(d, c.BLOCK_LENGTH, c.BLOCK_WIDTH, c.BLOCK_AREA_TOL)
        d.update(fit_err=err, sam_score=float(scores[k]), mask_index=k)
        if best is None or err < best['fit_err']:
            best = d
        if ok and (block is None or err < block['fit_err']):
            block = d
    return block, best


def dedupe(blocks, min_dist):
    """Best fit first; drop blocks centered within min_dist of one already kept."""
    keep = []
    for b in sorted(blocks, key=lambda d: d['fit_err']):
        if all(math.hypot(b['x'] - k['x'], b['y'] - k['y']) >= min_dist for k in keep):
            keep.append(b)
    return keep


def detect_blocks(predictor, rgb, K, p_cam, p_base, colors, c):
    """SAM2 block detections of every color in one frame.

    predictor: Sam2Predictor (or anything with set_image / predict_point).
    rgb: color image (RGB uint8, already scaled); K: its 3x3 intrinsics.
    p_cam, p_base: the SAME cloud points (in the workspace, above the table) in the color
        optical frame and in base_link.
    c: config namespace (<COLOR>_HSV, BLOCK_*, SAM2_MIN_SEED_PX, ...).
    Returns (detections, prompts): detections = {color: (blocks, rejected)} like
    block_geometry.blocks_from_points (blocks also carry 'contour', their mask outline in
    image pixels); prompts = {color: [(u, v, found_a_block), ...]} for draw_overlay.
    """
    shape = rgb.shape[:2]
    u, v, ok = project(p_cam, K, shape)
    u, v, pts = u[ok], v[ok], p_base[ok]
    kernel = int(c.MORPH_KERNEL_PX)
    gate = above_gate(u, v, shape, kernel)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    seeds = {col: seed_points(hsv, getattr(c, f'{col.upper()}_HSV'), gate, kernel,
                              int(c.SAM2_MIN_SEED_PX), 2 * int(c.MAX_BLOBS_PER_COLOR))
             for col in colors}
    detections = {col: ([], []) for col in colors}
    prompts = {col: [] for col in colors}
    if not any(seeds.values()):
        return detections, prompts
    predictor.set_image(rgb)
    for col in colors:
        blocks, rejected = [], []
        claimed = np.zeros(shape, bool)
        for su, sv, _area in seeds[col]:
            if claimed[sv, su]:            # inside a block already found from a bigger blob
                continue
            masks, scores = predictor.predict_point(su, sv)
            block, best = pick_block_mask(masks, scores, u, v, pts, c)
            prompts[col].append((su, sv, block is not None))
            if block is None:
                if best is not None:
                    rejected.append(best)
                continue
            m = masks[block['mask_index']]
            claimed |= m
            block['contour'], _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                   cv2.CHAIN_APPROX_SIMPLE)
            blocks.append(block)
        blocks = dedupe(blocks, 0.5 * c.BLOCK_WIDTH)[:int(c.MAX_BLOBS_PER_COLOR)]
        detections[col] = (blocks, rejected)
    return detections, prompts


def draw_overlay(rgb, detections, prompts):
    """BGR debug image: each block's SAM2 outline in its color, labelled like the top-down
    image (G0, R1, ...); prompt points as filled dots (hollow white = no block there)."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for col, (blocks, _rejected) in detections.items():
        bgr = bg.DRAW_BGR.get(col, (255, 0, 255))
        for k, b in enumerate(blocks):
            cv2.drawContours(img, b['contour'], -1, bgr, 2)
            x, y, _w, _h = cv2.boundingRect(np.vstack(b['contour']))
            cv2.putText(img, f'{col[0].upper()}{k}', (x, max(y - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for su, sv, found in prompts.get(col, []):
            if found:
                cv2.circle(img, (su, sv), 4, bgr, -1)
            else:
                cv2.circle(img, (su, sv), 5, (255, 255, 255), 1)
    return img
