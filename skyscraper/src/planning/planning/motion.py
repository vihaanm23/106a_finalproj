"""MotionExecutor: pick / place / push / observe primitives for the UR7e (lab5 patterns).

Big moves:   IK -> MoveIt RRTConnect (/plan_kinematic_path) -> FollowJointTrajectory.
Short moves: straight-line IK waypoints (IKPlanner.cartesian_path), slow, deterministic.
Gripper:     /toggle_gripper (Trigger) with the state tracked in software.

Every motion checks the abort flag first. All lateral moves happen at the travel
height; descents/ascents are always vertical straight lines.
Call from a worker thread while the node is spun by a MultiThreadedExecutor.
"""

import math
import time

from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from planning import tower_planner as tp
from planning.ik import (IKPlanner, make_joint_state, positions_by_name,
                         scale_trajectory_time, trajectory_duration, wait_future)
from skyscraper_common.geometry import grasp_yaw_candidates, tool_quat

TRAJ_ACTION = '/scaled_joint_trajectory_controller/follow_joint_trajectory'


def quat_rotate(q, v):
    """Rotate vector v by quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # v' = v + 2w (u x v) + 2 u x (u x v), u = (x, y, z)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


class MotionError(Exception):
    pass


class AbortError(Exception):
    pass


class MotionExecutor:
    def __init__(self, node, cfg, dry_run=False, abort_check=lambda: False):
        self.node = node
        self.log = node.get_logger()
        self.cfg = cfg
        self.dry_run = dry_run
        self.abort_check = abort_check
        self.names = list(cfg.JOINT_NAMES)
        self.w3 = self.names.index('wrist_3_joint')
        cb = ReentrantCallbackGroup()
        self.ik = IKPlanner(node, self.names, cb)
        self.exec_ac = ActionClient(node, FollowJointTrajectory, TRAJ_ACTION, callback_group=cb)
        self.gripper_cli = node.create_client(Trigger, '/toggle_gripper', callback_group=cb)
        self.switch_cli = node.create_client(SwitchController,
                                             '/controller_manager/switch_controller',
                                             callback_group=cb)
        node.create_subscription(JointState, '/joint_states', self._js_cb, 10, callback_group=cb)
        self.joint_state = None
        self.sim_positions = None          # dry run: where the arm "is"
        self.startup_positions = None
        self.gripper_closed = not cfg.ASSUME_GRIPPER_OPEN_AT_START
        self.wrist = None                  # last commanded wrist target (x, y, z, tool_yaw)
        self.connected = False

    # ---- setup ---------------------------------------------------------------
    def _js_cb(self, msg):
        if positions_by_name(msg, self.names) is not None:
            self.joint_state = msg

    def connect(self):
        """Wait for joint states + MoveIt, switch to the trajectory controller. Returns bool."""
        t_end = time.time() + 10.0
        while self.joint_state is None and time.time() < t_end:
            time.sleep(0.1)
        if self.joint_state is None:
            if not self.dry_run:
                self.log.error('No /joint_states received. Is the UR driver running?')
                return False
            fallback = self.cfg.OBSERVE_JOINTS or [4.722, -1.850, -1.425, -1.405, 1.593, -3.141]
            self.sim_positions = list(fallback)
            self.log.warn('[dry_run] no /joint_states, using a fake arm state')
        if not self.ik.wait_for_services(timeout=10.0):
            if not self.dry_run:
                return False
            self.ik.fake = True
            self.log.warn('[dry_run] MoveIt not available: IK/planning are faked')
        if not self.dry_run:
            self._switch_to_trajectory_controller()
        self.startup_positions = self.current_positions()
        self.log.info(f'Startup joints: {[round(p, 3) for p in self.startup_positions]}')
        self.connected = True
        return True

    def _switch_to_trajectory_controller(self):
        if not self.switch_cli.wait_for_service(timeout_sec=5.0):
            self.log.warn('switch_controller service not available; assuming controller is active')
            return
        req = SwitchController.Request()
        req.activate_controllers = ['scaled_joint_trajectory_controller']
        req.deactivate_controllers = ['freedrive_mode_controller', 'forward_position_controller',
                                      'forward_velocity_controller']
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        res = wait_future(self.switch_cli.call_async(req), 5.0)
        self.log.info(f'Controller switch: {"ok" if res is not None and res.ok else "no response"}')

    # ---- state -----------------------------------------------------------------
    def current_positions(self):
        if self.dry_run and self.sim_positions is not None:
            return list(self.sim_positions)
        if self.joint_state is None:
            raise MotionError('No joint state')
        return positions_by_name(self.joint_state, self.names)

    def current_js(self):
        return make_joint_state(self.names, self.current_positions())

    def check_abort(self):
        if self.abort_check():
            raise AbortError('Abort requested')

    def travel_wrist_z(self, table_z):
        c = self.cfg
        return tp.travel_fingertip_z(table_z, c.NUM_LAYERS, c.BLOCK_HEIGHT,
                                     c.TRAVEL_CLEARANCE) + c.GRIPPER_LENGTH

    # ---- execution ---------------------------------------------------------------
    def execute(self, jt, label=''):
        self.check_abort()
        if not jt.points:
            return
        dur = trajectory_duration(jt)
        if self.dry_run:
            self.log.info(f'[dry_run] {label}: {len(jt.points)} pts, {dur:.1f}s -> '
                          f'{[round(p, 3) for p in jt.points[-1].positions]}')
            self.sim_positions = positions_by_name(
                make_joint_state(jt.joint_names, jt.points[-1].positions), self.names)
            return
        if not self.exec_ac.wait_for_server(timeout_sec=5.0):
            raise MotionError('FollowJointTrajectory action server not available')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = jt
        gh = wait_future(self.exec_ac.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            raise MotionError(f'{label}: trajectory goal rejected')
        res = wait_future(gh.get_result_async(), dur + self.cfg.EXEC_TIMEOUT_MARGIN)
        if res is None:
            gh.cancel_goal_async()
            raise MotionError(f'{label}: trajectory timed out')
        if res.result.error_code != 0:
            raise MotionError(f'{label}: execution failed, code {res.result.error_code} '
                              f'{res.result.error_string}')
        self.log.info(f'{label}: done ({dur:.1f}s)')

    def go_joints(self, positions, label='joints', speed_scale=None):
        self.check_abort()
        speed = speed_scale or self.cfg.MOVE_SPEED_SCALE
        tries = max(1, int(self.cfg.PLAN_ATTEMPTS))
        jt = None
        for k in range(tries):      # RRTConnect is random: a second try often succeeds
            jt = self.ik.plan_to_joints(self.current_js(), positions, speed, self.cfg.PLANNING_TIME)
            if jt is not None:
                break
            self.log.warn(f'Planning to {label} failed (try {k + 1}/{tries})')
        if jt is None:
            raise MotionError(f'Planning to {label} failed after {tries} tries')
        self.execute(jt, label)

    def go_observe(self):
        target = self.cfg.OBSERVE_JOINTS or self.startup_positions
        cur = self.current_positions()
        if max(abs(a - b) for a, b in zip(cur, target)) < 0.01:
            self.wrist = None
            return
        if self.wrist is not None and self.wrist[2] < self.travel_wrist_z(self._table_z_hint()):
            self.lift_to(self.travel_wrist_z(self._table_z_hint()))   # never sweep low
        self.go_joints(target, 'observe')
        self.wrist = None

    def _table_z_hint(self):
        return getattr(self, 'table_z', -0.18)

    def gripper(self, close):
        """Set the gripper (toggle only if the tracked state differs)."""
        self.check_abort()
        if self.gripper_closed == close:
            return
        name = 'close' if close else 'open'
        if self.dry_run:
            self.log.info(f'[dry_run] gripper {name}')
        else:
            if not self.gripper_cli.wait_for_service(timeout_sec=5.0):
                raise MotionError('/toggle_gripper service not available')
            res = wait_future(self.gripper_cli.call_async(Trigger.Request()), 3.0)
            if res is None or not res.success:
                raise MotionError(f'Gripper {name} failed')
            time.sleep(self.cfg.GRIPPER_SETTLE_SEC)
        self.gripper_closed = close
        self.log.info(f'Gripper {name}')

    # ---- Cartesian primitives -------------------------------------------------------
    def solve_tool_yaw(self, x, y, zw, block_yaw):
        """Pick the grasp (of the two 180-deg equivalent ones) needing the least wrist_3 turn."""
        c = self.cfg
        cur = self.current_positions()
        best = None
        for ty in grasp_yaw_candidates(block_yaw, c.GRASP_YAW_OFFSET_RAD):
            q = tool_quat(ty, c.TOOL_DOWN_QUAT)
            sol = self.ik.compute_ik(self.current_js(), x, y, zw, *q, quiet=True)
            if sol is None or abs(sol[self.w3]) > c.MAX_WRIST_ROT:
                continue
            cost = abs(sol[self.w3] - cur[self.w3])
            if best is None or cost < best[0]:
                best = (cost, ty, sol)
        if best is None:
            raise MotionError(f'No IK for ({x:.3f},{y:.3f},{zw:.3f}) at yaw '
                              f'{math.degrees(block_yaw):.0f}deg (both grasps tried)')
        return best[1], best[2]

    def look_over(self, x, y, cam_height, block_yaw, table_z):
        """Put the CAMERA straight over (x, y), cam_height above the table, for a close-up look.

        The camera sits WRIST_TO_CAMERA_XYZ from wrist_3_link, so the wrist goes to
        (x, y) minus that offset rotated by the tool orientation. Of the two grasp
        yaws, the one needing the least wrist_3 turn is used (same as the pick, so
        the pick that follows needs almost no wrist rotation).
        """
        self.check_abort()
        c = self.cfg
        self.table_z = table_z
        cur = self.current_positions()
        best = None
        for ty in grasp_yaw_candidates(block_yaw, c.GRASP_YAW_OFFSET_RAD):
            q = tool_quat(ty, c.TOOL_DOWN_QUAT)
            ox, oy, oz = quat_rotate(q, c.WRIST_TO_CAMERA_XYZ)
            wx, wy = x - ox, y - oy
            wz = max(table_z + cam_height - oz, self.travel_wrist_z(table_z))
            sol = self.ik.compute_ik(self.current_js(), wx, wy, wz, *q, quiet=True)
            if sol is None or abs(sol[self.w3]) > c.MAX_WRIST_ROT:
                continue
            cost = abs(sol[self.w3] - cur[self.w3])
            if best is None or cost < best[0]:
                best = (cost, (wx, wy, wz, ty), sol)
        if best is None:
            raise MotionError(f'No IK for a close-up look over ({x:.3f},{y:.3f})')
        self.go_joints(best[2], 'close-up look')
        self.wrist = best[1]

    def move_above(self, x, y, zw, block_yaw, label='above', tool_yaw=None):
        """Joint-space (RRT) move to a wrist pose at travel height.

        tool_yaw: use this grasp yaw instead of choosing one (falls back to choosing
        if it has no IK solution).
        """
        sol = None
        if tool_yaw is not None:
            q = tool_quat(tool_yaw, self.cfg.TOOL_DOWN_QUAT)
            sol = self.ik.compute_ik(self.current_js(), x, y, zw, *q, quiet=True)
            if sol is not None and abs(sol[self.w3]) > self.cfg.MAX_WRIST_ROT:
                sol = None
            ty = tool_yaw
        if sol is None:
            ty, sol = self.solve_tool_yaw(x, y, zw, block_yaw)
        self.go_joints(sol, label)
        self.wrist = (x, y, zw, ty)

    def move_line(self, xyz, speed_scale, label='line'):
        """Straight-line wrist move from the last commanded pose, same tool yaw."""
        self.check_abort()
        if self.wrist is None:
            raise MotionError('move_line without a known start pose')
        c = self.cfg
        q = tool_quat(self.wrist[3], c.TOOL_DOWN_QUAT)
        jt = self.ik.cartesian_path(self.current_positions(), self.wrist[:3], xyz, q, speed_scale,
                                    c.MAX_CART_SPEED, c.CART_STEP, c.MAX_JOINT_STEP)
        if jt is None:
            raise MotionError(f'Straight-line {label} failed')
        self.execute(jt, label)
        self.wrist = (xyz[0], xyz[1], xyz[2], self.wrist[3])

    def lift_to(self, zw, speed_scale=None):
        if self.wrist is None or self.wrist[2] >= zw:
            return
        self.move_line((self.wrist[0], self.wrist[1], zw),
                       speed_scale or self.cfg.APPROACH_SPEED_SCALE, 'lift')

    # ---- task primitives -------------------------------------------------------
    def pick(self, x, y, bottom_z, block_yaw, table_z):
        """observe/travel -> above -> down -> close -> above."""
        c = self.cfg
        self.table_z = table_z
        L = c.GRIPPER_LENGTH
        x += c.PICK_XY_OFFSET[0]
        y += c.PICK_XY_OFFSET[1]
        f_grasp = tp.grasp_fingertip_z(bottom_z, table_z, c.BLOCK_HEIGHT,
                                       c.GRASP_HEIGHT_FRACTION, c.TABLE_CLEARANCE)
        z_above = max(bottom_z + c.BLOCK_HEIGHT + c.PRE_GRASP_CLEARANCE + L,
                      self.travel_wrist_z(table_z))
        # Shift toward the camera in the gripper frame: choose the grasp yaw first,
        # then move along the horizontal wrist->camera direction for that yaw.
        ty = None
        shift = getattr(c, 'PICK_TOWARD_CAMERA', 0.0)
        if shift:
            ty, _ = self.solve_tool_yaw(x, y, z_above, block_yaw)
            cx, cy, _ = quat_rotate(tool_quat(ty, c.TOOL_DOWN_QUAT), c.WRIST_TO_CAMERA_XYZ)
            n = math.hypot(cx, cy)
            if n > 1e-6:
                x += shift * cx / n
                y += shift * cy / n
        self.log.info(f'PICK at ({x:.3f},{y:.3f}) yaw {math.degrees(block_yaw):.0f}deg, '
                      f'fingertips z={f_grasp:.3f}')
        self.gripper(False)
        self.move_above(x, y, z_above, block_yaw, 'above pick', tool_yaw=ty)
        self.move_line((x, y, f_grasp + L), c.APPROACH_SPEED_SCALE, 'down pick')
        self.gripper(True)
        self.move_line((x, y, z_above), c.APPROACH_SPEED_SCALE, 'up pick')

    def place(self, x, y, surface_z, yaw, table_z, use_offset=True):
        """travel -> above -> pre-place -> slow descent -> open -> above."""
        c = self.cfg
        self.table_z = table_z
        L = c.GRIPPER_LENGTH
        if use_offset:
            x += c.PLACE_XY_OFFSET[0]
            y += c.PLACE_XY_OFFSET[1]
        f_final = tp.place_fingertip_z(surface_z, c.BLOCK_HEIGHT, c.GRASP_HEIGHT_FRACTION,
                                       c.PLACE_RELEASE_HEIGHT)
        f_pre = f_final + c.PRE_PLACE_CLEARANCE
        z_above = max(f_pre + L, self.travel_wrist_z(table_z))
        self.log.info(f'PLACE at ({x:.3f},{y:.3f}) yaw {math.degrees(yaw):.0f}deg, '
                      f'release fingertips z={f_final:.3f}')
        self.move_above(x, y, z_above, yaw, 'above place')
        if z_above > f_pre + L + 1e-4:
            self.move_line((x, y, f_pre + L), c.APPROACH_SPEED_SCALE, 'pre place')
        self.move_line((x, y, f_final + L), c.PLACE_SPEED_SCALE, 'slow place')
        self.gripper(False)
        self.move_line((x, y, z_above), c.APPROACH_SPEED_SCALE, 'up place')

    def push(self, center_xy, table_z):
        """Closed gripper sweeps horizontally through the tower at PUSH_HEIGHT_LAYER."""
        c = self.cfg
        self.table_z = table_z
        L = c.GRIPPER_LENGTH
        d = (math.cos(c.PUSH_DIRECTION_RAD), math.sin(c.PUSH_DIRECTION_RAD))
        sx = center_xy[0] - d[0] * c.PUSH_START_OFFSET
        sy = center_xy[1] - d[1] * c.PUSH_START_OFFSET
        ex, ey = sx + d[0] * c.PUSH_DISTANCE, sy + d[1] * c.PUSH_DISTANCE
        f_push = table_z + (c.PUSH_HEIGHT_LAYER + 0.5) * c.BLOCK_HEIGHT
        z_travel = self.travel_wrist_z(table_z)
        self.log.info(f'PUSH from ({sx:.3f},{sy:.3f}) to ({ex:.3f},{ey:.3f}) at z={f_push:.3f}')
        self.gripper(True)
        self.move_above(sx, sy, z_travel, c.PUSH_DIRECTION_RAD, 'above push')
        self.move_line((sx, sy, f_push + L), c.APPROACH_SPEED_SCALE, 'down push')
        self.move_line((ex, ey, f_push + L), c.PUSH_SPEED_SCALE, 'push')
        self.move_line((ex, ey, z_travel), c.APPROACH_SPEED_SCALE, 'up push')
        self.gripper(False)

    def shift_camera(self, dx, dy, dz, label='shift camera'):
        """Move the wrist (and camera) in a straight line by (dx, dy, dz), same orientation."""
        self.check_abort()
        fk = self.ik.compute_fk(self.current_js())
        if fk is None:
            raise MotionError(f'Cannot {label}: no FK')
        xyz, quat = fk
        c = self.cfg
        jt = self.ik.cartesian_path(self.current_positions(), xyz,
                                    (xyz[0] + dx, xyz[1] + dy, xyz[2] + dz),
                                    quat, c.APPROACH_SPEED_SCALE, c.MAX_CART_SPEED, c.CART_STEP,
                                    c.MAX_JOINT_STEP)
        if jt is None:
            raise MotionError(f'Cannot {label} (out of reach / joint jump)')
        self.execute(jt, label)
        self.wrist = None      # not a tool-down pose; go_observe() plans back from here

    def raise_camera(self, dz):
        """Move the wrist (and camera) straight up by dz, same orientation, to see more table."""
        self.shift_camera(0.0, 0.0, dz, f'raise camera {dz * 100:.0f} cm')

    def recover(self, table_z):
        """After a failure: straight up to travel height, then back to observe."""
        self.table_z = table_z
        try:
            self.lift_to(self.travel_wrist_z(table_z))
        except MotionError as e:
            self.log.error(f'Recovery lift failed: {e}')
        self.go_observe()


__all__ = ['MotionExecutor', 'MotionError', 'AbortError', 'scale_trajectory_time']
