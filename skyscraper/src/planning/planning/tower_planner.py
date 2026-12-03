"""Tower planner: pure Python, no ROS (unit-tested, lab8 trajectory.py style).

Geometry only: slot poses and colors, build/demolition order, drop grid, block choice and
the fingertip heights used for pick / place. All z values are in base_link.
Wrist (IK) heights are fingertip heights + GRIPPER_LENGTH, added in motion.py.
"""

import math
from dataclasses import dataclass


@dataclass
class Slot:
    layer: int
    index: int        # position across the layer, 0 .. blocks_per_layer-1
    x: float
    y: float
    z: float          # slot (block) center height
    yaw: float        # block long-axis yaw in base_link
    block_h: float = 0.03
    color: str = ''   # required block color for this slot (from BLOCK_PLAN)

    @property
    def bottom_z(self):
        return self.z - self.block_h / 2


def slot_offsets(n, pitch):
    """Offsets across a layer, centered on 0: n=3 -> [-p, 0, +p]."""
    return [(i - (n - 1) / 2.0) * pitch for i in range(n)]


def layer_yaw(layer, tower_yaw):
    """Even layers: long axis along tower x. Odd layers: rotated 90 deg."""
    return tower_yaw + (math.pi / 2 if layer % 2 else 0.0)


def slot_pose(layer, index, center_xy, tower_yaw, table_z, blocks_per_layer,
              block_w, block_h, gap, color=''):
    yaw = layer_yaw(layer, tower_yaw)
    off = slot_offsets(blocks_per_layer, block_w + gap)[index]
    # offset is perpendicular to the block long axis
    ox, oy = -math.sin(yaw) * off, math.cos(yaw) * off
    return Slot(layer, index, center_xy[0] + ox, center_xy[1] + oy,
                table_z + (layer + 0.5) * block_h, yaw, block_h, color)


def build_sequence(center_xy, tower_yaw, table_z, num_layers, blocks_per_layer,
                   place_order, block_w, block_h, gap, block_plan=None):
    """All slots in placement order: layer by layer, `place_order` inside a layer.

    block_plan: one color per slot across a layer (slot 0..n-1), same for every layer.
    """
    order = list(place_order) if place_order else list(range(blocks_per_layer))
    assert sorted(order) == list(range(blocks_per_layer)), 'PLACE_ORDER must be a permutation'
    plan = list(block_plan) if block_plan else [''] * blocks_per_layer
    assert len(plan) == blocks_per_layer, 'BLOCK_PLAN needs one color per slot in a layer'
    return [slot_pose(k, i, center_xy, tower_yaw, table_z, blocks_per_layer, block_w, block_h,
                      gap, plan[i])
            for k in range(num_layers) for i in order]


def demolition_sequence(center_xy, tower_yaw, table_z, num_layers, blocks_per_layer,
                        place_order, block_w, block_h, gap, block_plan=None):
    """Top layer first; inside a layer the reverse of the place order (sides before middle)."""
    seq = build_sequence(center_xy, tower_yaw, table_z, num_layers, blocks_per_layer,
                         place_order, block_w, block_h, gap, block_plan)
    return list(reversed(seq))


def drop_cells(center_xy, rows, cols, spacing, avoid_xy=None, avoid_radius=0.0):
    """Grid of drop positions centered on center_xy, nearest-to-center first.

    Cells within avoid_radius of avoid_xy (the tower) are skipped.
    """
    cells = []
    for r in range(rows):
        for c in range(cols):
            x = center_xy[0] + (c - (cols - 1) / 2.0) * spacing
            y = center_xy[1] + (r - (rows - 1) / 2.0) * spacing
            if avoid_xy is not None and math.hypot(x - avoid_xy[0], y - avoid_xy[1]) < avoid_radius:
                continue
            cells.append((x, y))
    cells.sort(key=lambda p: math.hypot(p[0] - center_xy[0], p[1] - center_xy[1]))
    return cells


def choose_block(blocks, tower_xy, exclusion_radius, robot_xy=(0.0, 0.0)):
    """Index of the loose block closest to the robot base, ignoring the tower area.

    blocks: list of (x, y, ...) tuples. Returns None if nothing is pickable.
    """
    best, best_d = None, float('inf')
    for i, b in enumerate(blocks):
        if tower_xy is not None and math.hypot(b[0] - tower_xy[0], b[1] - tower_xy[1]) < exclusion_radius:
            continue
        d = math.hypot(b[0] - robot_xy[0], b[1] - robot_xy[1])
        if d < best_d:
            best, best_d = i, d
    return best


# ---- heights (fingertip z) -------------------------------------------------

def grasp_fingertip_z(block_bottom_z, table_z, block_h, grasp_frac, table_clearance):
    return max(block_bottom_z + grasp_frac * block_h, table_z + table_clearance)


def place_fingertip_z(surface_z, block_h, grasp_frac, release_height):
    """Fingertips when the held block's bottom is release_height above the surface."""
    return surface_z + release_height + grasp_frac * block_h


def travel_fingertip_z(table_z, num_layers, block_h, travel_clearance):
    """Safe height for lateral moves: clears a full tower plus a hanging block."""
    return table_z + (num_layers + 1) * block_h + travel_clearance


# ---- verification ------------------------------------------------------------

def expected_top_layer(placed_slots, table_z, block_h):
    """Expected (height above table, center x, center y, yaw) of the current top layer."""
    if not placed_slots:
        return 0.0, None, None, None
    top = max(s.layer for s in placed_slots)
    layer = [s for s in placed_slots if s.layer == top]
    cx = sum(s.x for s in layer) / len(layer)
    cy = sum(s.y for s in layer) / len(layer)
    return (top + 1) * block_h, cx, cy, layer[0].yaw


def required_gap(gripper_open_width, block_w, finger_thickness, margin=0.002):
    """Gap needed between neighbouring blocks so a finger fits and can open there."""
    return (gripper_open_width - block_w) / 2.0 + finger_thickness + margin


def outer_offset(blocks_per_layer, block_w, gap):
    """Distance from the tower center to the center of an outer block in a layer."""
    return slot_offsets(blocks_per_layer, block_w + gap)[-1]


def layer_supported(blocks_per_layer, block_l, block_w, gap, margin=0.0):
    """True if each outer block center lies within the support of the layer below.

    The layer below is perpendicular, so along this layer's offset direction it spans
    +-block_l/2 around the tower center. The outer block center must stay inside that.
    """
    return outer_offset(blocks_per_layer, block_w, gap) + margin <= block_l / 2 + 1e-9
