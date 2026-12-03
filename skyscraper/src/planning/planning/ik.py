"""IKPlanner (from lab5), extended for Skyscraper.

Changes vs lab5:
  * takes an existing node instead of being a Node, and waits on futures by polling,
    so it works from the orchestrator's worker thread (node spun by a MultiThreadedExecutor)
  * plan_to_joints() takes an explicit start state and velocity scaling
  * cartesian_path(): "Cartesian-ish" straight-line move = IK at small steps along the line,
    seeded by the previous solution, sent as one multi-point JointTrajectory
  * scale_trajectory_time(): slow any trajectory by a constant factor
"""

import math
import time

import numpy as np
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint, RobotTrajectory
from moveit_msgs.srv import GetMotionPlan, GetPositionFK, GetPositionIK
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

GROUP = 'ur_manipulator'
IK_LINK = 'wrist_3_link'
PLANNER_ID = 'RRTConnectkConfigDefault'
MIN_SEGMENT_TIME = 0.05


def wait_future(fut, timeout):
    """Block (from a worker thread) until a future is done. Returns result or None."""
    t_end = time.time() + timeout
    while not fut.done():
        if time.time() > t_end:
            return None
        time.sleep(0.005)
    return fut.result()


def to_duration(t):
    sec = int(math.floor(t))
    return Duration(sec=sec, nanosec=int((t - sec) * 1e9))


def from_duration(d):
    return d.sec + d.nanosec * 1e-9


def positions_by_name(js, names):
    """Joint positions of `names`, in that order, from a JointState (None if missing)."""
    lookup = dict(zip(js.name, js.position))
    try:
        return [float(lookup[n]) for n in names]
    except KeyError:
        return None


def make_joint_state(names, positions):
    js = JointState()
    js.name = list(names)
    js.position = [float(p) for p in positions]
    return js


def scale_trajectory_time(traj, factor):
    """Stretch a JointTrajectory (or RobotTrajectory) in time by `factor` (>1 = slower)."""
    jt = traj.joint_trajectory if isinstance(traj, RobotTrajectory) else traj
    for p in jt.points:
        p.time_from_start = to_duration(from_duration(p.time_from_start) * factor)
        p.velocities = [v / factor for v in p.velocities]
        p.accelerations = [a / (factor * factor) for a in p.accelerations]
    return traj


def trajectory_duration(jt):
    return from_duration(jt.points[-1].time_from_start) if jt.points else 0.0


class IKPlanner:
    def __init__(self, node, joint_names, callback_group=None, fake=False):
        """fake=True: no MoveIt (dry-run off-robot); IK returns the seed, plans are 1 point."""
        self.node = node
        self.log = node.get_logger()
        self.joint_names = list(joint_names)
        self.fake = fake
        self.ik_client = node.create_client(GetPositionIK, '/compute_ik',
                                            callback_group=callback_group)
        self.plan_client = node.create_client(GetMotionPlan, '/plan_kinematic_path',
                                              callback_group=callback_group)
        self.fk_client = node.create_client(GetPositionFK, '/compute_fk',
                                            callback_group=callback_group)

    def wait_for_services(self, timeout=10.0):
        ok = True
        for srv, name in [(self.ik_client, 'compute_ik'), (self.plan_client, 'plan_kinematic_path')]:
            if not srv.wait_for_service(timeout_sec=timeout):
                self.log.error(f'/{name} service not available')
                ok = False
        return ok

    # ---- IK -----------------------------------------------------------------
    def compute_ik(self, seed_js, x, y, z, qx=0.0, qy=1.0, qz=0.0, qw=0.0, quiet=False):
        """IK for wrist_3_link at (x, y, z) in base_link. Returns joint positions list or None."""
        if self.fake:
            return positions_by_name(seed_js, self.joint_names)
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = float(x), float(y), float(z)
        pose.pose.orientation.x, pose.pose.orientation.y = float(qx), float(qy)
        pose.pose.orientation.z, pose.pose.orientation.w = float(qz), float(qw)
        req = GetPositionIK.Request()
        req.ik_request.pose_stamped = pose
        req.ik_request.ik_link_name = IK_LINK
        req.ik_request.robot_state.joint_state = seed_js
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout = Duration(sec=2)
        req.ik_request.group_name = GROUP
        result = wait_future(self.ik_client.call_async(req), 5.0)
        if result is None:
            self.log.error('IK service call failed / timed out.')
            return None
        if result.error_code.val != result.error_code.SUCCESS:
            if not quiet:
                self.log.warn(f'IK failed at ({x:.3f},{y:.3f},{z:.3f}), code {result.error_code.val}')
            return None
        return positions_by_name(result.solution.joint_state, self.joint_names)

    # ---- FK ------------------------------------------------------------------
    def compute_fk(self, js):
        """wrist_3_link pose in base_link for a JointState: ((x, y, z), (qx, qy, qz, qw)) or None."""
        if self.fake:
            return None
        if not self.fk_client.wait_for_service(timeout_sec=2.0):
            self.log.error('/compute_fk service not available')
            return None
        req = GetPositionFK.Request()
        req.header.frame_id = 'base_link'
        req.fk_link_names = [IK_LINK]
        req.robot_state.joint_state = js
        result = wait_future(self.fk_client.call_async(req), 5.0)
        if result is None or result.error_code.val != 1 or not result.pose_stamped:
            self.log.error('FK failed')
            return None
        p = result.pose_stamped[0].pose
        return ((p.position.x, p.position.y, p.position.z),
                (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))

    # ---- joint-space planning (RRTConnect) -----------------------------------
    def plan_to_joints(self, start_js, target_positions, speed_scale=0.3, planning_time=5.0):
        """Returns a trajectory_msgs/JointTrajectory or None."""
        if self.fake:
            jt = JointTrajectory()
            jt.joint_names = self.joint_names
            jt.points = [JointTrajectoryPoint(positions=list(target_positions),
                                              time_from_start=to_duration(1.0))]
            return jt
        req = GetMotionPlan.Request()
        mpr = req.motion_plan_request
        mpr.group_name = GROUP
        mpr.allowed_planning_time = float(planning_time)
        mpr.planner_id = PLANNER_ID
        mpr.num_planning_attempts = 3
        mpr.max_velocity_scaling_factor = float(speed_scale)
        mpr.max_acceleration_scaling_factor = float(speed_scale)
        mpr.start_state.joint_state = start_js
        goal = Constraints()
        for name, pos in zip(self.joint_names, target_positions):
            goal.joint_constraints.append(JointConstraint(
                joint_name=name, position=float(pos), tolerance_above=0.01,
                tolerance_below=0.01, weight=1.0))
        mpr.goal_constraints.append(goal)
        result = wait_future(self.plan_client.call_async(req), planning_time + 5.0)
        if result is None:
            self.log.error('Planning service call failed / timed out.')
            return None
        if result.motion_plan_response.error_code.val != 1:
            self.log.error(f'Planning failed, code {result.motion_plan_response.error_code.val}')
            return None
        return result.motion_plan_response.trajectory.joint_trajectory

    # ---- straight-line ("Cartesian-ish") moves --------------------------------
    def cartesian_path(self, start_positions, start_xyz, end_xyz, quat, speed_scale,
                       max_cart_speed=0.25, step=0.01, max_joint_step=0.35):
        """IK every `step` meters from start_xyz to end_xyz (both wrist_3_link targets).

        Returns a JointTrajectory or None (IK failed or a joint jumped, e.g. a wrist flip).
        """
        start = np.asarray(start_xyz, float)
        end = np.asarray(end_xyz, float)
        dist = float(np.linalg.norm(end - start))
        n = max(1, int(math.ceil(dist / step)))
        seg_time = max(MIN_SEGMENT_TIME, (dist / n) / (max_cart_speed * speed_scale))
        prev = list(start_positions)
        jt = JointTrajectory()
        jt.joint_names = self.joint_names
        sols = []
        for i in range(1, n + 1):
            p = start + (end - start) * i / n
            sol = self.compute_ik(make_joint_state(self.joint_names, prev), *p, *quat)
            if sol is None:
                return None
            jump = max(abs(a - b) for a, b in zip(sol, prev))
            if jump > max_joint_step:
                self.log.error(f'Straight-line move: joint jump {jump:.2f} rad at step {i}/{n}')
                return None
            sols.append(sol)
            prev = sol
        # velocities: central differences, zero at the end (cubic interpolation in the JTC)
        pts = [list(start_positions)] + sols
        for i in range(1, len(pts)):
            point = JointTrajectoryPoint()
            point.positions = pts[i]
            if i == len(pts) - 1:
                point.velocities = [0.0] * len(self.joint_names)
            else:
                point.velocities = [(b - a) / (2 * seg_time) for a, b in zip(pts[i - 1], pts[i + 1])]
            point.time_from_start = to_duration(i * seg_time)
            jt.points.append(point)
        return jt
