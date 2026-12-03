"""Unit tests for block geometry (no ROS needed): yaw normalisation + synthetic top-down images."""

import math

import cv2
import numpy as np
import pytest

from perception import block_geometry as bg
from skyscraper_common.geometry import (cluster_detections, grasp_yaw_candidates,
                                        normalize_block_yaw, yaw_diff)

L, W = 0.075, 0.025
XR, YR, PPM = (-0.3, 0.3), (0.2, 0.8), 1000.0


def draw_block(img, x, y, yaw):
    col, row = bg.world_to_px(x, y, XR, YR, PPM)
    # image row axis is flipped, so a +yaw in the world is -yaw in the image
    rect = ((float(col), float(row)), (L * PPM, W * PPM), -math.degrees(yaw))
    cv2.fillPoly(img, [cv2.boxPoints(rect).astype(np.int32)], 255)


@pytest.mark.parametrize('a,expected', [
    (0.0, 0.0), (math.pi, 0.0), (math.pi / 2, -math.pi / 2), (-math.pi / 2, -math.pi / 2),
    (math.radians(100), math.radians(-80)), (math.radians(-100), math.radians(80)),
    (3 * math.pi + 0.1, 0.1),
])
def test_normalize_block_yaw(a, expected):
    out = normalize_block_yaw(a)
    assert -math.pi / 2 <= out < math.pi / 2
    assert out == pytest.approx(expected, abs=1e-9)


def test_grasp_candidates_are_180_apart():
    c1, c2 = grasp_yaw_candidates(0.3, math.pi / 2)
    assert yaw_diff(c1, c2) == pytest.approx(math.pi)
    assert -math.pi / 2 <= c1 < math.pi / 2


@pytest.mark.parametrize('yaw_deg', [0, 15, 30, 45, 60, 75, -30, -60, 89])
def test_synthetic_block_center_and_yaw(yaw_deg):
    img = np.zeros(bg.image_shape(XR, YR, PPM), np.uint8)
    x, y, yaw = 0.05, 0.5, math.radians(yaw_deg)
    draw_block(img, x, y, yaw)
    blocks, rejected = bg.find_blocks(img, XR, YR, PPM, L, W, 0.4)
    assert len(blocks) == 1 and not rejected
    b = blocks[0]
    assert b['x'] == pytest.approx(x, abs=0.002)
    assert b['y'] == pytest.approx(y, abs=0.002)
    assert yaw_diff(b['yaw'], yaw, math.pi) < math.radians(2)
    assert b['length'] == pytest.approx(L, abs=0.003)
    assert b['width'] == pytest.approx(W, abs=0.003)


def test_merged_blocks_rejected_and_specks_ignored():
    img = np.zeros(bg.image_shape(XR, YR, PPM), np.uint8)
    draw_block(img, 0.0, 0.5, 0.0)
    draw_block(img, 0.0, 0.5 + W, 0.0)          # touching neighbour -> one 2x blob
    draw_block(img, -0.15, 0.35, 0.4)            # a clean block
    img[100:103, 100:103] = 255                  # speck
    blocks, rejected = bg.find_blocks(img, XR, YR, PPM, L, W, 0.4)
    assert len(blocks) == 1 and len(rejected) == 1
    assert blocks[0]['x'] == pytest.approx(-0.15, abs=0.002)


def test_make_topdown_fills_sparse_points():
    rng = np.random.default_rng(0)
    pts = np.column_stack((rng.uniform(-L / 2, L / 2, 900), rng.uniform(0.5 - W / 2, 0.5 + W / 2, 900)))
    occ = bg.make_topdown(pts, XR, YR, PPM, kernel_px=7)
    blocks, _ = bg.find_blocks(occ, XR, YR, PPM, L, W, 0.4)
    assert len(blocks) == 1
    assert yaw_diff(blocks[0]['yaw'], 0.0, math.pi) < math.radians(3)


def test_cluster_detections_median_and_dropout():
    frames = [[(0.10, 0.50, 0.0, 0.02), (0.30, 0.40, 0.0, 1.5)] for _ in range(5)]
    frames += [[(0.101, 0.499, 0.0, -0.02)] for _ in range(5)]    # 2nd block missing
    frames[0].append((0.5, 0.7, 0.0, 0.0))                         # one-frame ghost
    out = cluster_detections(frames, radius=0.02, min_fraction=0.5)
    assert len(out) == 2
    a = min(out, key=lambda c: c[0])
    assert a[0] == pytest.approx(0.1, abs=0.002) and abs(a[3]) < 0.03
    b = max(out, key=lambda c: c[0])
    assert yaw_diff(b[3], 1.5, math.pi) < 1e-6        # axial mean keeps 1.5 rad
