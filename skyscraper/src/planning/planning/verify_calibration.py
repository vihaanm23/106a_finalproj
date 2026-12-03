"""Calibration check: move the fingertips to a commanded (x, y) just above the table.

Touch-test the camera->robot calibration: put a small mark on the table, read its
position from rviz (or use the tape centroid), and see whether the fingertips land on it.

  ros2 run planning verify_calibration --ros-args -p x:=0.10 -p y:=0.55
  ros2 run planning verify_calibration --ros-args -p use_tape:=true
  ros2 run planning verify_calibration --ros-args -p use_tape:=true -p yaw_deg:=90.0 -p dry_run:=true

Also useful to check GRASP_YAW_OFFSET_RAD: with yaw_deg = the yaw of a block on the
table, the fingers must close ACROSS the block's short side.
(AR-tag based checking, USE_ARUCO_CHECK, is intentionally not implemented.)
"""

import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from planning.motion import MotionError, MotionExecutor
from skyscraper_common.ros_params import declare_config_params, read_config


class VerifyCalibration(Node):
    def __init__(self):
        super().__init__('verify_calibration')
        declare_config_params(self)
        self.declare_parameter('x', 0.10)
        self.declare_parameter('y', 0.55)
        self.declare_parameter('yaw_deg', 0.0)
        self.declare_parameter('use_tape', False)
        self.declare_parameter('height_above_table', 0.01)   # fingertip clearance
        self.declare_parameter('hold_sec', 5.0)
        self.declare_parameter('dry_run', False)
        self.cfg = read_config(self)
        self.tape, self.table_z = [], []
        cb = ReentrantCallbackGroup()
        self.create_subscription(PointStamped, '/tape_pose', lambda m: self.tape.append(m), 5,
                                 callback_group=cb)
        self.create_subscription(PointStamped, '/table_z', lambda m: self.table_z.append(m), 5,
                                 callback_group=cb)
        self.motion = MotionExecutor(self, self.cfg, bool(self.get_parameter('dry_run').value))
        threading.Thread(target=self.run, daemon=True).start()

    def wait_for(self, buf, n=5, timeout=10.0):
        buf.clear()
        t_end = time.time() + timeout
        while len(buf) < n and time.time() < t_end:
            time.sleep(0.05)
        return list(buf)

    def run(self):
        p = lambda n: self.get_parameter(n).value   # noqa: E731
        c = self.cfg
        try:
            if not self.motion.connect():
                raise MotionError('connect failed')
            self.motion.go_observe()
            time.sleep(c.SETTLE_SEC)
            if c.TABLE_Z is not None:
                table_z = float(c.TABLE_Z)
            else:
                msgs = self.wait_for(self.table_z)
                if not msgs:
                    raise MotionError('no /table_z (is block_detector running?)')
                table_z = float(np.median([m.point.z for m in msgs]))
            x, y = float(p('x')), float(p('y'))
            if p('use_tape'):
                msgs = self.wait_for(self.tape)
                if not msgs:
                    raise MotionError('no /tape_pose (is tape_detector running?)')
                x = float(np.median([m.point.x for m in msgs]))
                y = float(np.median([m.point.y for m in msgs]))
            x += c.PICK_XY_OFFSET[0]   # same correction a real pick uses
            y += c.PICK_XY_OFFSET[1]
            yaw = math.radians(float(p('yaw_deg')))
            zw_touch = table_z + float(p('height_above_table')) + c.GRIPPER_LENGTH
            zw_above = self.motion.travel_wrist_z(table_z)
            self.get_logger().info(f'Target ({x:.3f}, {y:.3f}), table z {table_z:.3f}, '
                                   f'fingertips will stop {p("height_above_table") * 1000:.0f} mm '
                                   'above the table')
            self.motion.table_z = table_z
            self.motion.move_above(x, y, zw_above, yaw)
            self.motion.move_line((x, y, zw_touch), c.PLACE_SPEED_SCALE, 'touch')
            self.get_logger().info(f'Holding {p("hold_sec")} s: check the fingertip position now')
            time.sleep(float(p('hold_sec')))
            self.motion.move_line((x, y, zw_above), c.APPROACH_SPEED_SCALE, 'up')
            self.motion.go_observe()
            self.get_logger().info('Done.')
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'verify_calibration failed: {e}')
        rclpy.try_shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = VerifyCalibration()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
