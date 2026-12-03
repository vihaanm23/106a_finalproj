"""Unit tests for the pure-python tower planner (no ROS needed)."""

import math

import pytest

from planning import tower_planner as tp

L, W, H, GAP = 0.075, 0.025, 0.015, 0.002
C = (0.1, 0.5)
TZ = -0.18


def build(tower_yaw=0.0, layers=3, n=3, order=(1, 0, 2)):
    return tp.build_sequence(C, tower_yaw, TZ, layers, n, list(order), W, H, GAP)


def test_slot_count_and_order():
    seq = build()
    assert len(seq) == 9
    assert [s.layer for s in seq] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert [s.index for s in seq[:3]] == [1, 0, 2]      # middle first


def test_layer0_along_x_offsets_in_y():
    seq = build()
    mid, left, right = seq[0], seq[1], seq[2]
    assert mid.yaw == pytest.approx(0.0)
    assert (mid.x, mid.y) == pytest.approx(C)
    for s, sign in ((left, -1), (right, +1)):
        assert s.x == pytest.approx(C[0])
        assert s.y == pytest.approx(C[1] + sign * (W + GAP))


def test_odd_layer_rotated_offsets_in_x():
    seq = build()
    l1 = [s for s in seq if s.layer == 1]
    for s in l1:
        assert s.yaw == pytest.approx(math.pi / 2)
        assert s.y == pytest.approx(C[1])
    xs = sorted(s.x for s in l1)
    assert xs == pytest.approx([C[0] - (W + GAP), C[0], C[0] + (W + GAP)])


def test_slot_heights():
    for s in build():
        assert s.z == pytest.approx(TZ + (s.layer + 0.5) * H)
        assert s.bottom_z == pytest.approx(TZ + s.layer * H)


def test_tower_yaw_rotates_everything():
    yaw = math.radians(30)
    seq = build(tower_yaw=yaw)
    assert seq[0].yaw == pytest.approx(yaw)
    side = seq[1]
    # side block sits perpendicular to the long axis
    dx, dy = side.x - C[0], side.y - C[1]
    assert dx * math.cos(yaw) + dy * math.sin(yaw) == pytest.approx(0.0, abs=1e-12)
    assert math.hypot(dx, dy) == pytest.approx(W + GAP)


def test_demolition_order_top_first_sides_before_middle():
    seq = tp.demolition_sequence(C, 0.0, TZ, 3, 3, [1, 0, 2], W, H, GAP)
    assert [s.layer for s in seq] == [2, 2, 2, 1, 1, 1, 0, 0, 0]
    assert seq[2].index == 1 and seq[0].index != 1 and seq[1].index != 1


def test_bad_place_order_rejected():
    with pytest.raises(AssertionError):
        build(order=(0, 0, 2))


def test_drop_cells_avoid_tower_and_sorted():
    cells = tp.drop_cells((0.3, 0.55), 3, 4, 0.09, avoid_xy=(0.3, 0.55), avoid_radius=0.04)
    assert len(cells) == 12            # nearest cells are 45 mm away
    cells = tp.drop_cells((0.3, 0.55), 3, 4, 0.09, avoid_xy=(0.3, 0.55), avoid_radius=0.05)
    assert len(cells) == 10
    cells = tp.drop_cells((0.3, 0.55), 3, 3, 0.09, avoid_xy=(0.3, 0.55), avoid_radius=0.05)
    assert len(cells) == 8
    d = [math.hypot(x - 0.3, y - 0.55) for x, y in cells]
    assert d == sorted(d)


def test_choose_block_skips_tower_and_picks_closest():
    blocks = [(0.1, 0.5, 0, 0), (0.0, 0.3, 0, 0), (0.0, 0.25, 0, 0)]
    assert tp.choose_block(blocks, (0.0, 0.25), 0.10) == 0
    assert tp.choose_block(blocks, None, 0.10) == 2
    assert tp.choose_block([(0.0, 0.25)], (0.0, 0.25), 0.1) is None


def test_heights():
    assert tp.grasp_fingertip_z(TZ, TZ, H, 0.5, 0.003) == pytest.approx(TZ + 0.0075)
    assert tp.grasp_fingertip_z(TZ, TZ, H, 0.0, 0.003) == pytest.approx(TZ + 0.003)
    surface = TZ + H
    assert tp.place_fingertip_z(surface, H, 0.5, 0.004) == pytest.approx(surface + 0.004 + 0.0075)
    assert tp.travel_fingertip_z(TZ, 3, H, 0.05) == pytest.approx(TZ + 0.11)


def test_expected_top_layer():
    seq = build()
    h, cx, cy, yaw = tp.expected_top_layer(seq[:4], TZ, H)
    assert h == pytest.approx(2 * H)
    assert (cx, cy) == pytest.approx(C)
    assert yaw == pytest.approx(math.pi / 2)
    h, cx, cy, _ = tp.expected_top_layer(seq[:2], TZ, H)       # middle + one side
    assert cy == pytest.approx(C[1] - (W + GAP) / 2)


def test_finger_clearance_math():
    assert tp.required_gap(0.05, 0.025, 0.008) == pytest.approx(0.0225)
    assert tp.layer_supported(3, L, W, 0.002)
    assert not tp.layer_supported(3, L, W, 0.03)
    assert tp.layer_supported(2, L, W, 0.04)
