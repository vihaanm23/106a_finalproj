"""Unit tests for color block geometry (no ROS needed): yaw, HSV masks, synthetic blobs."""

import math

import cv2
import numpy as np
import pytest

from perception import block_geometry as bg
from skyscraper_common import config
from skyscraper_common.geometry import (cluster_detections, grasp_yaw_candidates,
                                        normalize_block_yaw, yaw_diff)

L, W = 0.15, 0.05
XR, YR, PPM = (-0.4, 0.4), (0.2, 0.8), 1000.0
TOL, MIN_AREA = 0.4, 0.002
RGB = {'red': (220, 30, 30), 'red_wrap': (220, 20, 60), 'green': (30, 180, 40),
       'blue': (30, 50, 210), 'purple': (140, 40, 200)}


def draw_block(img, x, y, yaw, value):
    """Draw a filled L x W block (world pose) into a top-down image."""
    col, row = bg.world_to_px(x, y, XR, YR, PPM)
    # image row axis is flipped, so a +yaw in the world is -yaw in the image
    rect = ((float(col), float(row)), (L * PPM, W * PPM), -math.degrees(yaw))
    cv2.fillPoly(img, [cv2.boxPoints(rect).astype(np.int32)], value)


def blank_rgb():
    return np.zeros(bg.image_shape(XR, YR, PPM) + (3,), np.uint8)


def detect(rgb_img, color):
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    mask = bg.color_mask(hsv, getattr(config, f'{color.upper()}_HSV'), 7)
    return bg.find_blobs(mask, XR, YR, PPM, L, W, TOL, MIN_AREA, 10)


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


@pytest.mark.parametrize('yaw_deg', [0, 15, 30, 45, 60, 75, -30, -60, 89, 90, 120])
def test_blob_center_and_long_axis_yaw(yaw_deg):
    img = blank_rgb()
    x, y, yaw = 0.05, 0.5, math.radians(yaw_deg)
    draw_block(img, x, y, yaw, RGB['green'])
    blocks, rejected = detect(img, 'green')
    assert len(blocks) == 1 and not rejected
    b = blocks[0]
    assert b['x'] == pytest.approx(x, abs=0.002)
    assert b['y'] == pytest.approx(y, abs=0.002)
    assert -math.pi / 2 <= b['yaw'] < math.pi / 2                 # normalized
    assert yaw_diff(b['yaw'], yaw, math.pi) < math.radians(2)     # long axis
    assert b['length'] == pytest.approx(L, abs=0.004)
    assert b['width'] == pytest.approx(W, abs=0.004)


def test_colors_are_separated():
    img = blank_rgb()
    draw_block(img, -0.2, 0.4, 0.0, RGB['red'])
    draw_block(img, 0.0, 0.4, 0.5, RGB['green'])
    draw_block(img, 0.2, 0.6, -1.0, RGB['blue'])
    draw_block(img, 0.0, 0.7, 0.0, RGB['purple'])                 # tape color: not a block
    found = {c: detect(img, c)[0] for c in ('red', 'green', 'blue')}
    assert [len(found[c]) for c in ('red', 'green', 'blue')] == [1, 1, 1]
    assert found['red'][0]['x'] == pytest.approx(-0.2, abs=0.002)
    assert found['green'][0]['x'] == pytest.approx(0.0, abs=0.002)
    assert found['blue'][0]['y'] == pytest.approx(0.6, abs=0.002)


def test_purple_tape_only_matches_purple():
    """Purple tape (H ~139) must not be picked up as a blue or red block, and vice versa."""
    img = blank_rgb()
    draw_block(img, 0.0, 0.5, 0.0, RGB['purple'])
    assert detect(img, 'blue')[0] == [] and detect(img, 'red')[0] == []
    assert len(detect(img, 'purple')[0]) == 1
    img = blank_rgb()
    draw_block(img, -0.2, 0.4, 0.0, RGB['blue'])
    draw_block(img, 0.2, 0.4, 0.0, RGB['red_wrap'])
    assert detect(img, 'purple')[0] == []


def test_red_hue_wraparound():
    """Red pixels on both sides of hue 0 are found; one range alone misses one of them."""
    img = blank_rgb()
    draw_block(img, -0.2, 0.4, 0.0, RGB['red'])        # hue ~0
    draw_block(img, 0.2, 0.4, 0.0, RGB['red_wrap'])    # hue ~175
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    assert hsv[bg.world_to_px(0.2, 0.4, XR, YR, PPM)[1].astype(int),
               bg.world_to_px(0.2, 0.4, XR, YR, PPM)[0].astype(int)][0] > 160
    blocks, _ = detect(img, 'red')
    assert sorted(round(b['x'], 2) for b in blocks) == [-0.2, 0.2]
    one_range = bg.color_mask(hsv, config.RED_HSV[:4], 7)
    assert len(bg.find_blobs(one_range, XR, YR, PPM, L, W, TOL, MIN_AREA)[0]) == 1


def test_wrong_size_rejected_and_small_ignored():
    img = blank_rgb()
    draw_block(img, -0.2, 0.4, 0.0, RGB['blue'])
    draw_block(img, -0.2, 0.4 + W, 0.0, RGB['blue'])   # touching same color -> 2x blob
    draw_block(img, 0.2, 0.6, 0.3, RGB['blue'])        # a clean block
    img[100:110, 100:110] = RGB['blue']                # 1 cm^2 speck < MIN_BLOB_AREA
    blocks, rejected = detect(img, 'blue')
    assert len(blocks) == 1 and len(rejected) == 1
    assert blocks[0]['x'] == pytest.approx(0.2, abs=0.002)


def test_topdown_rgb_from_sparse_points_highest_wins():
    rng = np.random.default_rng(0)
    n = 6000
    pts = np.column_stack((rng.uniform(-L / 2, L / 2, n), rng.uniform(0.5 - W / 2, 0.5 + W / 2, n),
                           np.full(n, 0.03)))
    table = np.column_stack((rng.uniform(-0.1, 0.1, n), rng.uniform(0.4, 0.6, n), np.zeros(n)))
    rgb = np.vstack((np.tile(RGB['red'], (n, 1)), np.tile((90, 90, 90), (n, 1)))).astype(np.uint8)
    img = bg.make_topdown_rgb(np.vstack((pts, table)), rgb, XR, YR, PPM)
    blocks, _ = detect(img, 'red')
    assert len(blocks) == 1
    assert yaw_diff(blocks[0]['yaw'], 0.0, math.pi) < math.radians(3)
    assert blocks[0]['y'] == pytest.approx(0.5, abs=0.003)


def test_hsv_ranges_validation():
    assert bg.hsv_ranges([0, 10, 1, 2, 170, 179, 3, 4]) == [(0, 10, 1, 2), (170, 179, 3, 4)]
    with pytest.raises(ValueError):
        bg.hsv_ranges([0, 10, 1])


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


def block_points(x, y, yaw, top=0.03, step=0.003, sides=True, rng=None):
    """Points of one block's top face (plus its long sides, as the camera sees them)."""
    u, v = np.meshgrid(np.arange(-L / 2, L / 2, step), np.arange(-W / 2, W / 2, step))
    uv = [np.column_stack((u.ravel(), v.ravel(), np.full(u.size, top)))]
    if sides:     # one long side visible from an angle: should not shift the center
        su, sz = np.meshgrid(np.arange(-L / 2, L / 2, step), np.arange(top / 2, top - 0.008, step))
        uv.append(np.column_stack((su.ravel(), np.full(su.size, W / 2), sz.ravel())))
    q = np.vstack(uv)
    if rng is not None:
        q = q + rng.normal(0, 0.001, q.shape)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1], q[:, 2]))


@pytest.mark.parametrize('yaw', [0.0, 0.4, -1.0, math.pi / 2])
def test_blocks_from_points_mean_center_and_yaw(yaw):
    rng = np.random.default_rng(1)
    pts = np.vstack((block_points(-0.15, 0.45, yaw, rng=rng), block_points(0.2, 0.6, 0.3, rng=rng)))
    blocks, rejected = bg.blocks_from_points(pts, XR, YR, PPM, L, W, TOL, MIN_AREA)
    assert len(blocks) == 2 and not rejected
    b = min(blocks, key=lambda d: d['x'])
    assert b['x'] == pytest.approx(-0.15, abs=0.002) and b['y'] == pytest.approx(0.45, abs=0.002)
    assert yaw_diff(b['yaw'], normalize_block_yaw(yaw)) < math.radians(2)
    assert b['z'] == pytest.approx(0.03, abs=0.003)
    assert b['length'] == pytest.approx(L, abs=0.01) and b['width'] == pytest.approx(W, abs=0.01)


def test_blocks_from_points_rejects_touching_and_too_few():
    pts = np.vstack((block_points(0.0, 0.5, 0.0, sides=False),
                     block_points(0.0, 0.5 + W, 0.0, sides=False)))
    blocks, rejected = bg.blocks_from_points(pts, XR, YR, PPM, L, W, TOL, MIN_AREA)
    assert blocks == [] and len(rejected) == 1
    assert bg.blocks_from_points(pts[:10], XR, YR, PPM, L, W, TOL, MIN_AREA) == ([], [])
