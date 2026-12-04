"""Unit tests for the SAM2 block pipeline (no ROS; a fake SAM2, so no torch needed).

Scene: a camera looking straight down at Jenga-size blocks whose colored tape covers only
part of the top, so the tape's own centroid is off the block center.

Real-model check (needs torch + sam2 + a checkpoint), e.g. after installing on the lab PC:
  SAM2_TEST_CHECKPOINT=~/sam2_checkpoints/sam2.1_hiera_tiny.pt \
    python3 -m pytest -q perception/test/test_sam2_segmenter.py -k real
"""

import math
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from perception import block_geometry as bg
from perception import sam2_segmenter as sam
from skyscraper_common.geometry import normalize_block_yaw, yaw_diff

L, W, H = 0.075, 0.025, 0.014                  # Jenga block
IMG_W, IMG_H = 640, 360
K = np.array([[460.0, 0.0, 319.5], [0.0, 460.0, 179.5], [0.0, 0.0, 1.0]])
CAM = np.array([0.0, 0.5, 0.45])               # camera in base_link, looking straight down
R_BASE_CAM = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # optical axes
RGB = {'red': (200, 30, 60), 'green': (40, 170, 60), 'wood': (205, 175, 125),
       'table': (110, 110, 115)}
CFG = SimpleNamespace(
    WORKSPACE_X=(-0.6, 0.6), WORKSPACE_Y=(0.2, 0.8), TOPDOWN_PX_PER_M=1000,
    MORPH_KERNEL_PX=7, TOP_FACE_BAND=0.005, BLOCK_LENGTH=L, BLOCK_WIDTH=W,
    BLOCK_AREA_TOL=0.4, MAX_BLOBS_PER_COLOR=10, SAM2_MIN_SEED_PX=80,
    RED_HSV=[0, 10, 100, 60, 165, 179, 100, 60], GREEN_HSV=[40, 85, 80, 50])
COLORS = ['red', 'green']
TAPE_2_3 = [(-0.5, 1 / 6)]          # tape over the first 2/3 of the length: centroid 12.5 mm off


def block(color, x, y, yaw, tape=TAPE_2_3, size=(L, W)):
    return {'color': color, 'x': x, 'y': y, 'yaw': yaw, 'tape': tape, 'size': size}


def corners(b, u0=-0.5, u1=0.5):
    """Top-face corners (base_link) of the part of block b between fractions u0..u1 of its
    length."""
    bl, bw = b['size']
    c, s = math.cos(b['yaw']), math.sin(b['yaw'])
    uv = [(u0 * bl, -bw / 2), (u1 * bl, -bw / 2), (u1 * bl, bw / 2), (u0 * bl, bw / 2)]
    return np.array([[b['x'] + c * u - s * v, b['y'] + s * u + c * v, H] for u, v in uv])


def to_cam(p):
    return (p - CAM) @ R_BASE_CAM


def to_px(p):
    q = to_cam(p)
    return np.column_stack((K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2],
                            K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]))


def fill(img, poly_world, value):
    cv2.fillPoly(img, [np.round(to_px(poly_world) * 16).astype(np.int32)], value, shift=4)


def render(blocks, seed=0):
    """Color image: gray table, wooden block tops, colored tape (with a little noise)."""
    img = np.full((IMG_H, IMG_W, 3), RGB['table'], np.uint8)
    for b in blocks:
        fill(img, corners(b), RGB['wood'])
        for u0, u1 in b['tape']:
            fill(img, corners(b, u0, u1), RGB[b['color']])
    noise = np.random.default_rng(seed).normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def cloud(blocks, step=0.0012, seed=1):
    """Above-table cloud points (base_link): every block's top plus one long side."""
    rng = np.random.default_rng(seed)
    out = []
    for b in blocks:
        bl, bw = b['size']
        u, v = np.meshgrid(np.arange(-bl / 2 + step / 2, bl / 2, step),
                           np.arange(-bw / 2 + step / 2, bw / 2, step))
        top = np.column_stack((u.ravel(), v.ravel(), np.full(u.size, H)))
        su, sz = np.meshgrid(np.arange(-bl / 2, bl / 2, step), np.arange(H / 2, H - 0.006, step))
        side = np.column_stack((su.ravel(), np.full(su.size, bw / 2), sz.ravel()))
        q = np.vstack((top, side)) + rng.normal(0, 0.0007, (len(top) + len(side), 3))
        c, s = math.cos(b['yaw']), math.sin(b['yaw'])
        out.append(np.column_stack((b['x'] + c * q[:, 0] - s * q[:, 1],
                                    b['y'] + s * q[:, 0] + c * q[:, 1], q[:, 2])))
    return np.vstack(out) if out else np.zeros((0, 3))


class FakeSam:
    """SAM2 stand-in. For a point on a block it returns, best score first: the tape only,
    the whole block top, and the block grown by ~2 cm. Picking by score would be wrong."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.calls = 0
        self.shape = None

    def set_image(self, rgb):
        self.shape = rgb.shape[:2]

    def predict_point(self, u, v):
        self.calls += 1
        out = np.zeros((3,) + self.shape, np.uint8)
        for b in self.blocks:
            full = np.zeros(self.shape, np.uint8)
            fill(full, corners(b), 1)
            if full[v, u]:
                for u0, u1 in b['tape']:
                    fill(out[0], corners(b, u0, u1), 1)
                out[1] = full
                out[2] = cv2.dilate(full, np.ones((41, 41), np.uint8))
                break
        return out.astype(bool), np.array([0.95, 0.90, 0.85])


def run(blocks, predictor=None):
    pts = cloud(blocks)
    predictor = predictor or FakeSam(blocks)
    dets, prompts = sam.detect_blocks(predictor, render(blocks), K, to_cam(pts), pts, COLORS,
                                      CFG)
    return dets, prompts, predictor


def test_body_from_optical_matches_realsense_tf():
    """The driver publishes camera_depth_frame -> camera_depth_optical_frame as this quat."""
    assert np.allclose(R.from_quat([-0.5, 0.5, -0.5, 0.5]).as_matrix(),
                       sam.BODY_FROM_OPTICAL[:3, :3])
    assert np.allclose(sam.BODY_FROM_OPTICAL[:3, 3], 0.0)


def test_scale_image_keeps_pixel_centers():
    k_full = np.array([[1380.0, 0.0, 955.3], [0.0, 1381.0, 540.2], [0.0, 0.0, 1.0]])
    img = np.zeros((1080, 1920, 3), np.uint8)
    small, k_small = sam.scale_image(img, k_full, 960)
    assert small.shape == (540, 960, 3)
    p = np.array([0.05, -0.02, 0.4])
    for i in (0, 1):
        full = k_full[i, i] * p[i] / p[2] + k_full[i, 2]
        half = k_small[i, i] * p[i] / p[2] + k_small[i, 2]
        assert half == pytest.approx((full + 0.5) * 0.5 - 0.5)
    same, k_same = sam.scale_image(img, k_full, 0)
    assert same is img and np.allclose(k_same, k_full)


def test_project_and_seed_inside_blob():
    b = block('green', 0.02, 0.48, 0.4, tape=[(-0.5, 0.5)])
    u, v, ok = sam.project(to_cam(corners(b)), K, (IMG_H, IMG_W))
    assert ok.all()
    assert np.allclose(np.column_stack((u, v)), to_px(corners(b)), atol=0.5)
    hsv = cv2.cvtColor(render([b]), cv2.COLOR_RGB2HSV)
    seeds = sam.seed_points(hsv, CFG.GREEN_HSV, None, 7, 80, 5)
    assert len(seeds) == 1
    su, sv, _ = seeds[0]
    center = to_px(np.array([[b['x'], b['y'], H]]))[0]
    px_per_m = K[0, 0] / to_cam(np.array([[b['x'], b['y'], H]]))[0, 2]
    assert math.hypot(su - center[0], sv - center[1]) < 0.003 * px_per_m   # mid-block


def beside(b, color, gap=0.01):
    """A parallel block of `color` next to b's long side, `gap` apart."""
    off = W + gap
    return block(color, b['x'] - off * math.sin(b['yaw']), b['y'] + off * math.cos(b['yaw']),
                 b['yaw'])


@pytest.mark.parametrize('yaw', [0.0, 0.5, -1.2, math.pi / 2])
def test_center_is_whole_block_not_tape(yaw):
    green = block('green', 0.03, 0.47, yaw)
    blocks = [green, beside(green, 'red')]       # the grown mask also takes in the neighbor
    dets, _prompts, _ = run(blocks)
    for b in blocks:
        found, rejected = dets[b['color']]
        assert len(found) == 1 and not rejected
        d = found[0]
        assert d['mask_index'] == 1              # whole block: not the tape, not the neighbor
        assert math.hypot(d['x'] - b['x'], d['y'] - b['y']) < 0.001
        assert yaw_diff(d['yaw'], normalize_block_yaw(b['yaw']), math.pi) < math.radians(1.5)
        assert d['z'] == pytest.approx(H, abs=0.002)
        assert d['length'] == pytest.approx(L, abs=0.004)
        assert d['width'] == pytest.approx(W, abs=0.004)
        assert d['area_m2'] == pytest.approx(L * W, rel=0.15)
    # what an HSV-only center would have been: the tape's centroid, ~12 mm off
    tape = corners(blocks[0], *TAPE_2_3[0])
    assert math.hypot(tape[:, 0].mean() - blocks[0]['x'],
                      tape[:, 1].mean() - blocks[0]['y']) > 0.010


def test_split_tape_is_one_block_and_one_sam_call():
    """Glare splitting the tape into two blobs: the 2nd prompt lies in the 1st block."""
    blocks = [block('green', 0.0, 0.5, 0.2, tape=[(-0.5, -0.08), (0.08, 0.5)])]
    dets, prompts, fake = run(blocks)
    assert len(dets['green'][0]) == 1
    assert fake.calls == 1 and len(prompts['green']) == 1
    d = dets['green'][0][0]
    assert math.hypot(d['x'], d['y'] - 0.5) < 0.001


def test_wrong_size_is_rejected():
    square = block('green', 0.0, 0.5, 0.0, tape=[(-0.5, 0.5)], size=(0.04, 0.04))
    dets, prompts, _ = run([square])
    found, rejected = dets['green']
    assert found == [] and len(rejected) == 1
    assert prompts['green'] == [(prompts['green'][0][0], prompts['green'][0][1], False)]


def test_nothing_colored_skips_sam():
    plain = block('green', 0.0, 0.5, 0.0, tape=[])            # bare wood: no prompt
    dets, prompts, fake = run([plain])
    assert fake.shape is None                                  # image never encoded
    assert dets == {'red': ([], []), 'green': ([], [])}


def test_overlay_draws():
    blocks = [block('green', 0.03, 0.47, 0.5)]
    dets, prompts, _ = run(blocks)
    img = sam.draw_overlay(render(blocks), dets, prompts)
    assert img.shape == (IMG_H, IMG_W, 3)


@pytest.mark.skipif(not os.environ.get('SAM2_TEST_CHECKPOINT'),
                    reason='set SAM2_TEST_CHECKPOINT to a SAM2 checkpoint to run the real model')
def test_real_sam2_model():
    cfg = os.environ.get('SAM2_TEST_MODEL_CFG', 'configs/sam2.1/sam2.1_hiera_t.yaml')
    predictor = sam.Sam2Predictor(os.environ['SAM2_TEST_CHECKPOINT'], cfg, 'auto')
    blocks = [block('green', 0.03, 0.47, 0.5), block('red', -0.12, 0.56, -0.3),
              block('green', 0.15, 0.55, 1.3, tape=[(-0.5, -0.08), (0.08, 0.5)])]
    dets, _prompts, _ = run(blocks, predictor)
    for b in blocks:
        found = [d for d in dets[b['color']][0]
                 if math.hypot(d['x'] - b['x'], d['y'] - b['y']) < 0.01]
        assert len(found) == 1, f"{b['color']} block at ({b['x']}, {b['y']}) not found"
        d = found[0]
        assert math.hypot(d['x'] - b['x'], d['y'] - b['y']) < 0.0025
        assert yaw_diff(d['yaw'], normalize_block_yaw(b['yaw']), math.pi) < math.radians(3)
    assert sum(len(v[0]) for v in dets.values()) == len(blocks)


def test_measure_block_matches_blocks_from_points():
    """The SAM2 path and the HSV path measure the same block the same way."""
    b = block('green', 0.05, 0.45, 0.7)
    pts = cloud([b])
    one = bg.measure_block(pts, CFG.WORKSPACE_X, CFG.WORKSPACE_Y, 1000.0)
    (hsv_found,), _ = bg.blocks_from_points(pts, CFG.WORKSPACE_X, CFG.WORKSPACE_Y, 1000.0,
                                            L, W, 0.4)
    for k in ('x', 'y', 'z', 'length', 'width'):         # HSV drops a few speck points
        assert one[k] == pytest.approx(hsv_found[k], abs=0.0005)
    assert bg.block_fit(one, L, W, 0.4)[0]
    assert bg.measure_block(pts[:10], CFG.WORKSPACE_X, CFG.WORKSPACE_Y, 1000.0) is None
