"""Unit tests for the pure-python tower planner (no ROS needed)."""

import math

import pytest

from planning import tower_planner as tp

L, W, H, GAP = 0.15, 0.05, 0.03, 0.02
PLAN = ['red', 'green', 'blue']
C = (0.1, 0.5)
TZ = -0.18


def build(tower_yaw=0.0, layers=3, n=3, order=(1, 0, 2)):
    return tp.build_sequence(C, tower_yaw, TZ, layers, n, list(order), W, H, GAP, PLAN)


def test_slot_count_and_order():
    seq = build()
    assert len(seq) == 9
    assert [s.layer for s in seq] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert [s.index for s in seq[:3]] == [1, 0, 2]      # middle first


def test_color_order_rgb_every_layer():
    seq = build()
    for k in range(3):
        layer = sorted([s for s in seq if s.layer == k], key=lambda s: s.index)
        assert [s.color for s in layer] == PLAN                    # R G B across the layer
    assert [s.color for s in seq[:3]] == ['green', 'red', 'blue']  # placed middle first
    # spatially: red at -y, green center, blue at +y on even layers
    l0 = {s.color: s for s in seq if s.layer == 0}
    assert l0['red'].y < l0['green'].y < l0['blue'].y
    assert l0['green'].y - l0['red'].y == pytest.approx(W + GAP)    # pitch 0.07 m


def test_block_plan_length_checked():
    with pytest.raises(AssertionError):
        tp.build_sequence(C, 0.0, TZ, 3, 3, [1, 0, 2], W, H, GAP, ['red', 'green'])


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
    seq = tp.demolition_sequence(C, 0.0, TZ, 3, 3, [1, 0, 2], W, H, GAP, PLAN)
    assert [s.layer for s in seq] == [2, 2, 2, 1, 1, 1, 0, 0, 0]
    assert seq[2].color == 'green'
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
    assert tp.grasp_fingertip_z(TZ, TZ, H, 0.5, 0.003) == pytest.approx(TZ + 0.015)
    assert tp.grasp_fingertip_z(TZ, TZ, H, 0.0, 0.003) == pytest.approx(TZ + 0.003)
    surface = TZ + H
    assert tp.place_fingertip_z(surface, H, 0.5, 0.004) == pytest.approx(surface + 0.004 + 0.015)
    assert tp.travel_fingertip_z(TZ, 3, H, 0.05) == pytest.approx(TZ + 0.17)


def test_expected_top_layer():
    seq = build()
    h, cx, cy, yaw = tp.expected_top_layer(seq[:4], TZ, H)
    assert h == pytest.approx(2 * H)
    assert (cx, cy) == pytest.approx(C)
    assert yaw == pytest.approx(math.pi / 2)
    h, cx, cy, _ = tp.expected_top_layer(seq[:2], TZ, H)       # middle + one side
    assert cy == pytest.approx(C[1] - (W + GAP) / 2)


def test_finger_clearance_math():
    # (0.07 - 0.05)/2 + 0.008 + 0.002 = 0.020: exactly the default BLOCK_GAP
    assert tp.required_gap(0.07, W, 0.008) == pytest.approx(0.020)


def test_support_check_outer_center_within_layer_below():
    assert tp.outer_offset(3, W, GAP) == pytest.approx(0.07)
    assert tp.layer_supported(3, L, W, GAP)             # 0.070 <= 0.075
    assert tp.layer_supported(3, L, W, 0.025)           # 0.075 <= 0.075 (edge case)
    assert not tp.layer_supported(3, L, W, 0.03)        # 0.080 >  0.075
    assert not tp.layer_supported(3, L, W, GAP, margin=0.01)
    assert tp.layer_supported(1, L, W, 1.0)


def test_layer_colors_one_color_per_layer():
    seq = tp.build_sequence(C, 0.0, TZ, 3, 2, [0, 1], W, H, GAP, ['red', 'blue'],
                            ['red', 'blue', 'green'])
    assert [s.color for s in seq] == ['red', 'red', 'blue', 'blue', 'green', 'green']
    seq = tp.build_sequence(C, 0.0, TZ, 2, 2, [0, 1], W, H, GAP, ['red', 'blue'], [])
    assert [s.color for s in seq] == ['red', 'blue', 'red', 'blue']


def test_reference_slots_layer_below_and_same_layer():
    seq = tp.build_sequence(C, 0.0, TZ, 3, 2, [0, 1], W, H, GAP, None, ['red', 'blue', 'green'])
    placed = seq[:5]                                    # layers 0, 1 and one block of layer 2
    assert [(s.layer, s.index) for s in tp.reference_slots(placed, 2)] == [(1, 0), (1, 1), (2, 0)]


@pytest.mark.parametrize('dx,dy,dyaw_deg', [(0.0, 0.0, 0.0), (0.012, -0.007, 0.0),
                                            (-0.005, 0.01, 6.0)])
def test_relocate_tower_recovers_shift_and_yaw(dx, dy, dyaw_deg):
    seq = tp.build_sequence(C, 0.0, TZ, 2, 2, [0, 1], W, H, GAP, None, ['red', 'blue'])
    refs = seq[:2]                                      # layer 0, both red
    true_c, true_yaw = (C[0] + dx, C[1] + dy), math.radians(dyaw_deg)
    actual = [tp.slot_pose(s.layer, s.index, true_c, true_yaw, TZ, 2, W, H, GAP, s.color)
              for s in refs]
    dets = {'red': [(a.x, a.y, a.z + H / 2, a.yaw, 6) for a in actual],
            'blue': [(C[0], C[1] + 0.2, TZ + H, 0.0, 6)]}   # an unrelated loose block
    center, yaw, n = tp.relocate_tower(refs, dets, C, 0.0, H, H / 2, 0.03, math.radians(15))
    assert n == 2
    assert center[0] == pytest.approx(true_c[0], abs=1e-6)
    assert center[1] == pytest.approx(true_c[1], abs=1e-6)
    assert yaw == pytest.approx(true_yaw, abs=1e-6)


def test_relocate_tower_ignores_wrong_height_and_far_blocks():
    seq = tp.build_sequence(C, 0.0, TZ, 2, 2, [0, 1], W, H, GAP, None, ['red', 'blue'])
    refs = seq[:2]
    dets = {'red': [(refs[0].x, refs[0].y, refs[0].z + H / 2 + 3 * H, 0.0, 6),   # held / too high
                    (refs[1].x + 0.1, refs[1].y, refs[1].z + H / 2, 0.0, 6)]}    # too far
    assert tp.relocate_tower(refs, dets, C, 0.0, H, H / 2, 0.03, math.radians(15)) == \
        (tuple(C), 0.0, 0)
