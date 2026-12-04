"""Skyscraper orchestrator: the build / verify / demolish state machine.

States: INIT -> GO_OBSERVE -> DETECT_TAPE -> (DETECT_BLOCK -> PICK -> PLACE -> VERIFY)* ->
        BUILD_DONE -> DEMOLISH -> DONE      (FAILED / ABORTED on errors)

Services (std_srvs/Trigger):
  /skyscraper/start     run according to param `mode` (build | demolish | both)
  /skyscraper/demolish  run demolition only
  /skyscraper/abort     stop the sequence before the next motion
Params: mode, dry_run, auto_start, plus every config.py constant in lowercase
(re-read at the start of each run).
Topics: publishes /skyscraper/state (String), /skyscraper/tower_center (latched PointStamped).
"""

import math
import queue
import threading
import time
import traceback
from collections import deque

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseArray
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger

from planning import tower_planner as tp
from planning.motion import AbortError, MotionError, MotionExecutor
from skyscraper_common.geometry import (axial_mean, cluster_detections, quat_to_yaw,
                                        yaw_diff)
from skyscraper_common.metrics import RunLogger, load_last_tower, save_last_tower
from skyscraper_common.ros_params import declare_config_params, read_config

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Failed(Exception):
    """Unrecoverable for this run: go to FAILED."""


class NoBlock(Exception):
    """No block of the required color is visible: stop cleanly (arm at observe, gripper open)."""


class Orchestrator(Node):
    def __init__(self):
        super().__init__('orchestrator')
        declare_config_params(self)
        self.declare_parameter('mode', 'both')
        self.declare_parameter('dry_run', False)
        self.declare_parameter('auto_start', False)
        self.cfg = read_config(self)
        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.bridge = CvBridge()
        cb = ReentrantCallbackGroup()

        # perception buffers: (time_sec, msg); time = header stamp, or receive time if none
        self.lock = threading.Lock()
        self.colors = list(self.cfg.BLOCK_COLORS)
        self.buf = {k: deque(maxlen=60) for k in ['table', 'tape', 'tower'] +
                    [f'blocks_{c}' for c in self.colors]}
        self.images = {'block': None, 'tower': None}
        for color in self.colors:      # one PoseArray topic per color label
            self.create_subscription(PoseArray, f'/block_poses/{color}',
                                     lambda m, k=f'blocks_{color}': self._push(k, m), 5,
                                     callback_group=cb)
        self.create_subscription(PointStamped, '/table_z', lambda m: self._push('table', m), 5,
                                 callback_group=cb)
        self.create_subscription(PointStamped, '/tape_pose', lambda m: self._push('tape', m), 5,
                                 callback_group=cb)
        self.create_subscription(Float32MultiArray, '/tower_state',
                                 lambda m: self._push('tower', m), 5, callback_group=cb)
        self.create_subscription(Image, '/block_debug_image',
                                 lambda m: self.images.__setitem__('block', m), 1, callback_group=cb)
        self.create_subscription(Image, '/tower_debug_image',
                                 lambda m: self.images.__setitem__('tower', m), 1, callback_group=cb)
        self.center_pub = self.create_publisher(PointStamped, '/skyscraper/tower_center', LATCHED)
        self.state_pub = self.create_publisher(String, '/skyscraper/state', LATCHED)
        self.create_service(Trigger, '/skyscraper/start', self.start_cb, callback_group=cb)
        self.create_service(Trigger, '/skyscraper/demolish', self.demolish_cb, callback_group=cb)
        self.create_service(Trigger, '/skyscraper/abort', self.abort_cb, callback_group=cb)

        self.abort = threading.Event()
        self.busy = False
        self.cmds = queue.Queue()
        self.tower = None          # {'center': (x, y), 'table_z': z, 'yaw': yaw}
        self.log = None
        self.motion = MotionExecutor(self, self.cfg, self.dry_run, self.abort.is_set)
        self.state = 'INIT'
        self.set_state('INIT')
        threading.Thread(target=self.worker, daemon=True).start()
        if self.get_parameter('auto_start').value:
            self.cmds.put('start')
        self.get_logger().info(f'orchestrator ready (dry_run={self.dry_run}). '
                               'Call: ros2 service call /skyscraper/start std_srvs/srv/Trigger')

    # ---- plumbing -----------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _push(self, key, msg):
        hdr = getattr(msg, 'header', None)
        t = hdr.stamp.sec + hdr.stamp.nanosec * 1e-9 if hdr is not None else self.now()
        with self.lock:
            self.buf[key].append((t, msg))

    def collect(self, key, n, since, timeout):
        """Wait for up to n messages newer than `since` (lab5 tape_wait_until idea)."""
        t_end = time.time() + timeout
        while True:
            self.motion.check_abort()
            with self.lock:
                fresh = [m for (t, m) in self.buf[key] if t >= since]
            if len(fresh) >= n or time.time() > t_end:
                return fresh[:n]
            time.sleep(0.05)

    def set_state(self, s):
        if s != self.state:
            self.get_logger().info(f'[STATE] {self.state} -> {s}')
        self.state = s
        self.state_pub.publish(String(data=s))

    def save_image(self, key, name):
        msg = self.images.get(key)
        if self.log is None or msg is None:
            return
        try:
            self.log.save_image(name, self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'Could not save {name}: {e}')

    # ---- services ------------------------------------------------------------------
    def _enqueue(self, cmd, resp):
        if self.busy or not self.cmds.empty():
            resp.success, resp.message = False, f'busy ({self.state})'
        else:
            self.abort.clear()
            self.cmds.put(cmd)
            resp.success, resp.message = True, f'{cmd} queued'
        return resp

    def start_cb(self, _req, resp):
        return self._enqueue('start', resp)

    def demolish_cb(self, _req, resp):
        return self._enqueue('demolish', resp)

    def abort_cb(self, _req, resp):
        self.abort.set()
        self.get_logger().warn('ABORT requested: stopping before the next motion')
        resp.success, resp.message = True, 'abort flag set'
        return resp

    # ---- worker thread ---------------------------------------------------------------
    def worker(self):
        while rclpy.ok():
            cmd = self.cmds.get()
            self.busy = True
            self.abort.clear()
            self.cfg = read_config(self)
            self.motion.cfg = self.cfg
            try:
                if not self.motion.connected and not self.motion.connect():
                    raise Failed('Could not connect to the arm / MoveIt')
                mode = self.get_parameter('mode').value if cmd == 'start' else 'demolish'
                if mode in ('build', 'both'):
                    self.run_build()
                if mode in ('demolish', 'both'):
                    self.run_demolish()
                self.set_state('DONE')
            except AbortError:
                self.set_state('ABORTED')
            except NoBlock as e:
                self.get_logger().warn(f'STOPPED: {e}')
                if self.log is not None:
                    self.log.set(stop_reason=str(e))
                self.set_state('STOPPED')
            except (Failed, MotionError) as e:
                self.get_logger().error(f'FAILED: {e}')
                self.set_state('FAILED')
                self._safe_recover()
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f'Unexpected error: {e}\n{traceback.format_exc()}')
                self.set_state('FAILED')
            finally:
                if self.log is not None:
                    self.log.set(final_state=self.state)
                self.busy = False

    def _safe_recover(self):
        if self.abort.is_set():
            return
        try:
            tz = self.tower['table_z'] if self.tower else -0.18
            self.motion.recover(tz)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'Recovery failed, arm left where it is: {e}')

    # ---- perception queries ----------------------------------------------------------
    def go_observe(self):
        self.set_state('GO_OBSERVE')
        self.motion.go_observe()
        return self.now() + self.cfg.SETTLE_SEC     # trust only data stamped after this

    def snapshot_blocks(self, color, since, tag):
        """Stable detections of one color: list of (x, y, z, yaw, count), or None if no data."""
        c = self.cfg
        msgs = self.collect(f'blocks_{color}', c.SNAPSHOT_FRAMES, since, c.DETECT_TIMEOUT_SEC)
        if len(msgs) < max(2, c.SNAPSHOT_FRAMES // 2):
            self.get_logger().warn(f'Only {len(msgs)} fresh /block_poses/{color} frames')
            return None
        frames = [[(p.position.x, p.position.y, p.position.z,
                    quat_to_yaw((p.orientation.x, p.orientation.y, p.orientation.z,
                                 p.orientation.w))) for p in m.poses] for m in msgs]
        self.save_image('block', f'{tag}.png')
        return cluster_detections(frames, c.CLUSTER_RADIUS, c.MIN_CLUSTER_FRACTION)

    def detect_block(self, color, since, tag, tries=None):
        """Nearest stable loose block of `color`, outside the tower exclusion zone."""
        self.set_state('DETECT_BLOCK')
        c = self.cfg
        center = self.tower['center'] if self.tower else None
        tries = tries or c.MAX_DETECT_RETRIES
        for attempt in range(tries):
            blocks = self.snapshot_blocks(color, since if attempt == 0 else self.now(),
                                          f'{tag}_a{attempt}')
            if blocks:
                i = tp.choose_block(blocks, center, c.TOWER_EXCLUSION_RADIUS)
                if i is not None:
                    b = blocks[i]
                    self.get_logger().info(f'Chose {color} block at ({b[0]:.3f},{b[1]:.3f}) '
                                           f'yaw {math.degrees(b[3]):.0f}deg ({len(blocks)} seen)')
                    return b
            self.get_logger().warn(f'No pickable {color} block '
                                   f'(attempt {attempt + 1}/{tries})')
            time.sleep(0.5)
        return None

    def find_block(self, color, since, tag):
        """detect_block() from the observe pose; if nothing, search:

        1. climb: raise the camera SEARCH_RAISE_STEP at a time, up to SEARCH_MAX_RAISE above
           the observe pose, looking after each step (higher = more of the table in view),
        2. from the top of the climb, slide SEARCH_SWEEP along the table (direction
           SEARCH_SWEEP_DIR_DEG in base_link) and look,
        3. slide 2 * SEARCH_SWEEP the other way (SEARCH_SWEEP on the other side of the start)
           and look.
        Stops at the first block found. A raise that is out of reach ends the climb there;
        a blocked slide (no IK) skips that step. Each climb look is ONE snapshot
        (SNAPSHOT_FRAMES frames) to keep the climb quick when SAM2 runs on a CPU.
        """
        c = self.cfg
        blk = self.detect_block(color, since, tag)
        if blk is not None:
            return blk
        offset = [0.0, 0.0, 0.0]        # where the camera is now, relative to the start

        def move_and_look(dx, dy, dz, name, tries):
            """(moved, block or None): shift the camera by (dx, dy, dz) and look again."""
            self.set_state('SEARCH')
            try:
                self.motion.shift_camera(dx, dy, dz, f'search {name}')
            except MotionError as e:
                self.get_logger().warn(f'Search step {name} skipped: {e}')
                return False, None
            offset[0] += dx
            offset[1] += dy
            offset[2] += dz
            self.get_logger().info(
                f'No {color} block seen: camera moved to ({offset[0] * 100:+.0f}, '
                f'{offset[1] * 100:+.0f}, {offset[2] * 100:+.0f}) cm from observe, looking again')
            return True, self.detect_block(color, self.now() + c.SETTLE_SEC, f'{tag}_{name}',
                                           tries=tries)

        # 1. climb
        step, top = c.SEARCH_RAISE_STEP, c.SEARCH_MAX_RAISE
        while step > 0 and offset[2] + 1e-6 < top:
            dz = min(step, top - offset[2])
            moved, blk = move_and_look(0.0, 0.0, dz, f'up{round((offset[2] + dz) * 100)}', 1)
            if blk is not None:
                return blk
            if not moved:
                self.get_logger().warn(f'Camera cannot go higher than '
                                       f'{offset[2] * 100:+.0f} cm: sweeping from here')
                break
        # 2. + 3. sweep at the top of the climb
        s = c.SEARCH_SWEEP
        if s > 0:
            a = math.radians(c.SEARCH_SWEEP_DIR_DEG)
            ux, uy = math.cos(a), math.sin(a)
            moved, blk = move_and_look(s * ux, s * uy, 0.0, 'side_a', 2)
            if blk is not None:
                return blk
            k = 2 if moved else 1        # side_a out of reach: only go SEARCH_SWEEP
            _moved, blk = move_and_look(-k * s * ux, -k * s * uy, 0.0, 'side_b', 2)
            if blk is not None:
                return blk
        return None

    def closeup(self, color, blk, table_z, tag):
        """Move the camera low, straight over the chosen block, and re-measure it there.

        From close up the block covers many more pixels and camera-angle errors shrink,
        so x, y and yaw are more accurate. Returns the re-measured block, or the
        original one if the close-up fails (no IK, block not seen).
        """
        c = self.cfg
        if not c.CLOSEUP_LOOK or self.dry_run:
            return blk
        self.set_state('CLOSEUP')
        try:
            self.motion.look_over(blk[0], blk[1], c.CLOSEUP_CAMERA_HEIGHT, blk[3], table_z)
        except MotionError as e:
            self.get_logger().warn(f'Close-up look skipped: {e}')
            return blk
        blocks = self.snapshot_blocks(color, self.now() + c.SETTLE_SEC, tag)
        if blocks:
            near = min(blocks, key=lambda b: math.hypot(b[0] - blk[0], b[1] - blk[1]))
            d = math.hypot(near[0] - blk[0], near[1] - blk[1])
            if d <= c.CLOSEUP_MAX_SHIFT:
                self.get_logger().info(
                    f'Close-up: {color} block at ({near[0]:.3f},{near[1]:.3f}) yaw '
                    f'{math.degrees(near[3]):.1f}deg, moved {d * 1000:.1f} mm and '
                    f'{math.degrees(yaw_diff(near[3], blk[3])):.1f}deg from the far look')
                return near
        self.get_logger().warn('Close-up: block not seen, using the far-look position')
        return blk

    def grasp_missed(self, color, blk, table_z, tag):
        """After a pick: back to observe; the block still lying at the pick spot = missed grasp."""
        c = self.cfg
        if not c.GRASP_CHECK or self.dry_run:
            return False
        self.set_state('CHECK_GRASP')
        since = self.go_observe()
        blocks = self.snapshot_blocks(color, since, tag)
        if blocks is None:
            self.get_logger().warn('Grasp check: no perception data, assuming the grasp worked')
            return False
        for b in blocks:
            on_table = b[2] < table_z + c.BLOCK_HEIGHT + 0.02     # ignore the block in the gripper
            if on_table and math.hypot(b[0] - blk[0], b[1] - blk[1]) < c.GRASP_CHECK_RADIUS:
                return True
        return False

    def measure_table_z(self, since):
        if self.cfg.TABLE_Z is not None:
            return float(self.cfg.TABLE_Z)
        msgs = self.collect('table', 5, since, self.cfg.DETECT_TIMEOUT_SEC)
        if not msgs:
            raise Failed('No /table_z from block_detector')
        return float(np.median([m.point.z for m in msgs]))

    def find_tape(self, since):
        for attempt in range(self.cfg.MAX_DETECT_RETRIES):
            msgs = self.collect('tape', 5, since if attempt == 0 else self.now(),
                                self.cfg.DETECT_TIMEOUT_SEC)
            if msgs:
                return (float(np.median([m.point.x for m in msgs])),
                        float(np.median([m.point.y for m in msgs])))
            self.get_logger().warn(f'Tape not seen (attempt {attempt + 1})')
        return None

    def find_tower_center(self, since, allow_saved=False):
        self.set_state('DETECT_TAPE')
        c = self.cfg
        if c.TOWER_BASE_XY is not None:
            return tuple(float(v) for v in c.TOWER_BASE_XY)
        xy = self.find_tape(since)
        if xy is None and allow_saved:
            saved = load_last_tower(c.RUNS_DIR)
            if saved:
                self.get_logger().warn('Tape hidden; using saved tower center from last build')
                return tuple(saved['center_xy'])
        if xy is None:
            raise Failed('Tower base tape not found (check hsv params / set tower_base_xy)')
        return xy

    def publish_center(self, center, table_z):
        msg = PointStamped()
        msg.header.frame_id = self.cfg.BASE_FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.point.x, msg.point.y, msg.point.z = center[0], center[1], table_z
        self.center_pub.publish(msg)

    def measure_tower(self, since):
        """Median /tower_state over VERIFY_FRAMES -> (h, x, y, yaw, layers, area) or None."""
        msgs = self.collect('tower', self.cfg.VERIFY_FRAMES, since, self.cfg.DETECT_TIMEOUT_SEC)
        if not msgs:
            return None
        arr = np.array([list(m.data) + [0.0] * (6 - len(m.data)) for m in msgs])
        med = np.median(arr, axis=0)
        med[3] = axial_mean(arr[:, 3], math.pi / 2)
        return med

    def verify(self, placed, since, tag):
        """Compare tower_state with the expected top layer. Returns dict with status."""
        self.set_state('VERIFY')
        c = self.cfg
        exp_h, ex, ey, eyaw = tp.expected_top_layer(placed, self.tower['table_z'], c.BLOCK_HEIGHT)
        m = self.measure_tower(since)
        self.save_image('tower', f'{tag}.png')
        if m is None:
            self.get_logger().warn(
                'NOT VERIFIED: no /tower_state from the observe pose (tower spot not in camera '
                'view?). A block that never reached the tower will not be retried.')
            return {'status': 'no_data'}
        h, mx, my, myaw, _nl, area = m
        top_layer = max(s.layer for s in placed)
        n_expected = sum(1 for s in placed if s.layer == top_layer)
        n_est = int(round(area / (c.BLOCK_LENGTH * c.BLOCK_WIDTH)))
        v = {'xy_err_mm': 1000 * math.hypot(mx - ex, my - ey),
             'height_err_mm': 1000 * (h - exp_h),
             'yaw_err_deg': math.degrees(yaw_diff(myaw, eyaw, math.pi / 2))}
        if h - exp_h < -c.HEIGHT_TOL or n_est < n_expected:
            v['status'] = 'missing'
        elif (abs(h - exp_h) > c.HEIGHT_TOL or v['xy_err_mm'] > 1000 * c.XY_TOL
              or v['yaw_err_deg'] > c.YAW_TOL_DEG):
            v['status'] = 'misaligned'
        else:
            v['status'] = 'ok'
        self.get_logger().info(
            f"VERIFY {v['status']}: xy err {v['xy_err_mm']:.1f} mm, height err "
            f"{v['height_err_mm']:.1f} mm, yaw err {v['yaw_err_deg']:.1f} deg, "
            f'top layer blocks {n_est}/{n_expected}')
        return v

    def check_feasibility(self):
        c = self.cfg
        need = tp.required_gap(c.GRIPPER_OPEN_WIDTH, c.BLOCK_WIDTH, c.FINGER_THICKNESS)
        outer = tp.outer_offset(c.BLOCKS_PER_LAYER, c.BLOCK_WIDTH, c.BLOCK_GAP)
        self.get_logger().info(
            f'Finger clearance: (GRIPPER_OPEN_WIDTH {c.GRIPPER_OPEN_WIDTH * 1000:.0f} - '
            f'BLOCK_WIDTH {c.BLOCK_WIDTH * 1000:.0f})/2 + FINGER_THICKNESS '
            f'{c.FINGER_THICKNESS * 1000:.0f} + 2 margin = {need * 1000:.1f} mm needed, '
            f'BLOCK_GAP = {c.BLOCK_GAP * 1000:.1f} mm. Support: outer block center at '
            f'{outer * 1000:.1f} mm, layer below spans +-{c.BLOCK_LENGTH * 500:.1f} mm.')
        if c.BLOCKS_PER_LAYER > 1 and c.BLOCK_GAP < need:
            self.get_logger().warn(
                f'BLOCK_GAP {c.BLOCK_GAP * 1000:.1f} mm < {need * 1000:.1f} mm needed for a '
                'finger to fit and open between neighbouring blocks: side placements may bump '
                'the middle block. See README "finger clearance".')
        if not tp.layer_supported(c.BLOCKS_PER_LAYER, c.BLOCK_LENGTH, c.BLOCK_WIDTH, c.BLOCK_GAP):
            self.get_logger().warn(
                f'Outer block center ({outer * 1000:.1f} mm) is outside the support of the '
                f'layer below (+-{c.BLOCK_LENGTH * 500:.1f} mm): reduce BLOCK_GAP.')
        if c.GRIPPER_OPEN_WIDTH < c.BLOCK_WIDTH + 0.01:
            self.get_logger().warn('GRIPPER_OPEN_WIDTH leaves < 5 mm per side around a block.')
        used = ([c.LAYER_COLORS[k % len(c.LAYER_COLORS)] for k in range(c.NUM_LAYERS)]
                if c.LAYER_COLORS else list(c.BLOCK_PLAN))
        missing = [col for col in used if col not in self.colors]
        if missing:
            raise Failed(f'Tower colors {missing} (LAYER_COLORS / BLOCK_PLAN) are not in '
                         f'BLOCK_COLORS {self.colors}')

    # ---- build ----------------------------------------------------------------------
    def run_build(self):
        c = self.cfg
        self.log = RunLogger(c.RUNS_DIR, 'build' + ('_dry' if self.dry_run else ''))
        self.check_feasibility()
        t_build = time.time()
        since = self.go_observe()
        center = self.find_tower_center(since)
        table_z = self.measure_table_z(since)
        self.tower = {'center': center, 'table_z': table_z, 'yaw': c.TOWER_YAW_RAD}
        self.publish_center(center, table_z)
        save_last_tower(c.RUNS_DIR, center, table_z, c.TOWER_YAW_RAD)
        self.get_logger().info(f'Tower center ({center[0]:.3f},{center[1]:.3f}), '
                               f'table z {table_z:.3f}')
        if not self.dry_run and self.measure_tower(self.now()) is None:
            self.get_logger().warn(
                'tower_state cannot see the tower spot from the observe pose: placements will '
                'not be verified. Free-drive to an observe pose that sees the tape and ~30 cm '
                'around it.')
        slots = tp.build_sequence(center, c.TOWER_YAW_RAD, table_z, c.NUM_LAYERS,
                                  c.BLOCKS_PER_LAYER, c.PLACE_ORDER, c.BLOCK_WIDTH,
                                  c.BLOCK_HEIGHT, c.BLOCK_GAP, c.BLOCK_PLAN, c.LAYER_COLORS)
        self.get_logger().info('Build plan: ' + ' | '.join(
            ' '.join(s.color[:1].upper() for s in sorted(
                [s for s in slots if s.layer == k], key=lambda s: s.index))
            for k in range(c.NUM_LAYERS)))
        self.log.set(mode='build', dry_run=self.dry_run, tower_center=list(center),
                     table_z=table_z, blocks_target=len(slots))
        placed, all_ok = [], True
        self.grasp_misses = 0
        for i, slot in enumerate(slots):
            t0 = time.time()
            attempts, v, blk = 0, None, None
            while attempts <= c.MAX_PICK_RETRIES:
                attempts += 1
                since = self.go_observe()
                blk = self.find_block(slot.color, since, f'detect_{i:02d}_{attempts}')
                if blk is None:
                    self.log.set(layers_completed=len(placed) // c.BLOCKS_PER_LAYER,
                                 tower_success=False)
                    raise NoBlock(f'No {slot.color} block visible for slot {i} '
                                  f'(layer {slot.layer}, position {slot.index})')
                try:
                    blk = self.closeup(slot.color, blk, table_z, f'closeup_{i:02d}_{attempts}')
                    self.set_state('PICK')
                    self.motion.pick(blk[0], blk[1], table_z, blk[3], table_z)
                    if self.grasp_missed(slot.color, blk, table_z, f'grasp_{i:02d}_{attempts}'):
                        self.grasp_misses += 1
                        self.log.set(grasp_misses=self.grasp_misses)
                        self.get_logger().warn(
                            f'Grasp missed: {slot.color} block still at ({blk[0]:.3f},{blk[1]:.3f}). '
                            f'Retrying (attempt {attempts}/{c.MAX_PICK_RETRIES + 1})')
                        self.motion.gripper(False)
                        continue
                    slot = self.relocated_slot(slot, placed, table_z, f'tower_{i:02d}_{attempts}')
                    self.set_state('PLACE')
                    self.motion.place(slot.x, slot.y, slot.bottom_z, slot.yaw, table_z)
                except MotionError as e:
                    self.get_logger().error(f'Pick/place failed (attempt {attempts}): {e}')
                    self.recover_block(blk, table_z)
                    continue
                since = self.go_observe()
                v = self.verify(placed + [slot], since, f'verify_{i:02d}_{attempts}')
                if v['status'] == 'missing' and not self.dry_run:
                    # Verification is unreliable: log it, assume the place worked, no retry.
                    self.get_logger().warn('Verify says the placed block is missing; '
                                           'assuming it was placed and continuing')
                break
            row = dict(phase='build', block_idx=i, layer=slot.layer, slot=slot.index,
                       color=slot.color,
                       pick_attempts=attempts, pick_success=v is not None,
                       target_x=slot.x, target_y=slot.y, target_z=slot.z,
                       verify_status=v['status'] if v else 'failed',
                       xy_err_mm=(v or {}).get('xy_err_mm', ''),
                       height_err_mm=(v or {}).get('height_err_mm', ''),
                       yaw_err_deg=(v or {}).get('yaw_err_deg', ''),
                       time_sec=time.time() - t0)
            self.log.log_block(**row)
            if v is None:
                self.log.set(layers_completed=len(placed) // c.BLOCKS_PER_LAYER,
                             tower_success=False)
                raise Failed(f'Slot {i} failed after {attempts} attempts; '
                             'not stacking on an incomplete layer')
            placed.append(slot)
            if v['status'] != 'ok':
                all_ok = False
                if c.ON_FAIL == 'stop':
                    raise Failed(f'Verification {v["status"]} at slot {i} (ON_FAIL=stop)')
            self.log.set(layers_completed=len(placed) // c.BLOCKS_PER_LAYER)
        self.log.set(layers_completed=len(placed) // c.BLOCKS_PER_LAYER,
                     tower_success=all_ok and len(placed) == len(slots),
                     build_time_sec=round(time.time() - t_build, 1))
        self.set_state('BUILD_DONE')
        self.get_logger().info(f'BUILD DONE: {len(placed)} blocks, all within tolerance: {all_ok}, '
                               f'{time.time() - t_build:.0f} s. Metrics: {self.log.dir}')

    def relocated_slot(self, slot, placed, table_z, tag):
        """With the block in hand: look at the tower again and re-aim this slot.

        The camera goes straight over the tower center; the blocks of the layer below and
        of this layer that are already placed are found by color and height, and the tower
        center / yaw are corrected so the new block lands on what is really there
        (placement errors no longer add up). Returns the slot recomputed from the
        (possibly corrected) tower estimate.
        """
        c = self.cfg
        t = self.tower

        def at_current(s):      # a slot's planned pose under the current tower estimate
            return tp.slot_pose(s.layer, s.index, t['center'], t['yaw'], table_z,
                                c.BLOCKS_PER_LAYER, c.BLOCK_WIDTH, c.BLOCK_HEIGHT,
                                c.BLOCK_GAP, s.color)

        refs = [at_current(s) for s in tp.reference_slots(placed, slot.layer)]
        if c.TOWER_RELOCATE and refs and not self.dry_run:
            self.set_state('RELOCATE_TOWER')
            try:
                self.motion.look_over(t['center'][0], t['center'][1], c.CLOSEUP_CAMERA_HEIGHT,
                                      slot.yaw, table_z)
                since = self.now() + c.SETTLE_SEC
                dets = {col: self.snapshot_blocks(col, since, f'{tag}_{col}') or []
                        for col in sorted({s.color for s in refs})}
                center, yaw, n = tp.relocate_tower(
                    refs, dets, t['center'], t['yaw'], c.BLOCK_HEIGHT, 0.5 * c.BLOCK_HEIGHT,
                    c.TOWER_RELOCATE_XY_TOL, math.radians(c.TOWER_RELOCATE_MAX_YAW_DEG))
                shift = math.hypot(center[0] - t['center'][0], center[1] - t['center'][1])
                dyaw = math.degrees(yaw - t['yaw'])
                if n == 0:
                    self.get_logger().warn('Tower re-detect: placed blocks not seen, '
                                           'keeping the current tower estimate')
                elif shift > c.TOWER_RELOCATE_MAX_SHIFT:
                    self.get_logger().warn(
                        f'Tower re-detect: {shift * 1000:.0f} mm correction is more than '
                        f'TOWER_RELOCATE_MAX_SHIFT, ignored (misdetection?)')
                else:
                    self.get_logger().info(
                        f'Tower re-detect ({n}/{len(refs)} blocks seen): center moved '
                        f'{shift * 1000:.1f} mm to ({center[0]:.3f},{center[1]:.3f}), '
                        f'yaw {dyaw:+.1f}deg')
                    t['center'], t['yaw'] = center, yaw
                    self.publish_center(center, table_z)
            except MotionError as e:
                self.get_logger().warn(f'Tower re-detect skipped: {e}')
        return at_current(slot)

    def recover_block(self, blk, table_z, surface_z=None):
        """After a failed pick/place: put a held block back where it came from, go observe."""
        if self.motion.gripper_closed:
            surface = table_z if surface_z is None else surface_z
            try:
                self.motion.place(blk[0], blk[1], surface, blk[3], table_z, use_offset=False)
            except MotionError as e:
                self.get_logger().error(f'Could not put the block back: {e}')
        try:
            self.motion.recover(table_z)
        except MotionError as e:
            raise Failed(f'Could not move back to observe after the failure ({e}). If the '
                         'pendant shows a PROTECTIVE STOP, clear it, open the gripper '
                         '(/toggle_gripper) if needed, then call /skyscraper/start again.')
        if self.motion.gripper_closed:
            raise Failed('Gripper still holding a block after recovery: operator needed')

    # ---- demolition -----------------------------------------------------------------
    def run_demolish(self):
        c = self.cfg
        self.cfg = c = read_config(self)
        self.motion.cfg = c
        if self.log is None or self.state not in ('BUILD_DONE',):
            self.log = RunLogger(c.RUNS_DIR, 'demolish' + ('_dry' if self.dry_run else ''))
        self.set_state('DEMOLISH')
        t0 = time.time()
        since = self.go_observe()
        if self.tower is None:
            center = self.find_tower_center(since, allow_saved=True)
            table_z = self.measure_table_z(since)
            self.tower = {'center': center, 'table_z': table_z, 'yaw': c.TOWER_YAW_RAD}
        center, table_z = self.tower['center'], self.tower['table_z']
        self.publish_center(center, table_z)
        m = self.measure_tower(since)
        n_layers = c.NUM_LAYERS
        if m is not None:
            n_layers = int(min(max(round(m[0] / c.BLOCK_HEIGHT), 0), c.NUM_LAYERS))
        n_blocks = n_layers * c.BLOCKS_PER_LAYER
        self.get_logger().info(f'Demolishing {n_layers} layers ({c.DEMOLITION_MODE})')
        self.log.set(demolition_mode=c.DEMOLITION_MODE, demolition_layers=n_layers)

        if c.DEMOLITION_MODE == 'push':
            self.motion.push(center, table_z)
        else:
            self.unstack(center, table_z, n_layers)

        # final pass: where did the blocks end up?
        since = self.go_observe()
        blocks = []
        for color in self.colors:
            blocks += self.snapshot_blocks(color, since, f'demolish_final_{color}') or []
        inside = [b for b in blocks
                  if math.hypot(b[0] - center[0], b[1] - center[1]) <= c.DEMOLITION_RADIUS]
        if c.DEMOLITION_MODE == 'push':
            success = len(inside) == len(blocks) and len(blocks) >= n_blocks
        else:
            success = len(blocks) >= n_blocks
        self.log.set(demolition_blocks_expected=n_blocks, demolition_blocks_found=len(blocks),
                     demolition_blocks_inside_radius=len(inside), demolition_success=success,
                     demolition_time_sec=round(time.time() - t0, 1))
        self.get_logger().info(f'DEMOLITION DONE: found {len(blocks)}/{n_blocks} blocks, '
                               f'{len(inside)} within {c.DEMOLITION_RADIUS} m. success={success}')
        self.tower = None

    def unstack(self, center, table_z, n_layers):
        c = self.cfg
        slots = [s for s in tp.demolition_sequence(
            center, c.TOWER_YAW_RAD, table_z, c.NUM_LAYERS, c.BLOCKS_PER_LAYER, c.PLACE_ORDER,
            c.BLOCK_WIDTH, c.BLOCK_HEIGHT, c.BLOCK_GAP, c.BLOCK_PLAN, c.LAYER_COLORS)
            if s.layer < n_layers]
        drop_center = tuple(c.DROP_ZONE_XY)
        if c.DROP_ON_TAPE:
            if c.TOWER_BASE_XY is None:
                self.get_logger().warn('DROP_ON_TAPE needs TOWER_BASE_XY set; using DROP_ZONE_XY')
            else:
                tape = self.find_tape(self.now())
                drop_center = tape or drop_center
        cells = tp.drop_cells(drop_center, c.DROP_GRID_ROWS, c.DROP_GRID_COLS, c.DROP_SPACING,
                              center, c.TOWER_EXCLUSION_RADIUS + c.BLOCK_LENGTH / 2)
        if len(cells) < len(slots):
            raise Failed(f'Drop grid has {len(cells)} free cells for {len(slots)} blocks')
        for i, (slot, cell) in enumerate(zip(slots, cells)):
            t0 = time.time()
            self.set_state('DEMOLISH')
            ok = True
            try:
                self.motion.pick(slot.x, slot.y, slot.bottom_z, slot.yaw, table_z)
                self.motion.place(cell[0], cell[1], table_z, c.DROP_YAW_RAD, table_z,
                                  use_offset=False)
            except MotionError as e:
                ok = False
                self.get_logger().error(f'Unstack block {i} failed: {e}')
                self.recover_block((slot.x, slot.y, slot.z, slot.yaw), table_z, slot.bottom_z)
            self.log.log_block(phase='demolish', block_idx=i, layer=slot.layer, slot=slot.index,
                               color=slot.color,
                               pick_attempts=1, pick_success=ok, target_x=cell[0],
                               target_y=cell[1], target_z=table_z,
                               verify_status='ok' if ok else 'failed',
                               time_sec=time.time() - t0)


def main(args=None):
    rclpy.init(args=args)
    node = Orchestrator()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
