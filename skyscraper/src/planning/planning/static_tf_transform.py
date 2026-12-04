"""Static TF wrist_3_link -> camera_depth_optical_frame (lab5), values from config.py.

Re-sent on a timer, as in lab5, so it keeps priority over any camera_link-based
transform for the same child frame published by the RealSense driver.

The camera offset can be changed while running; the new transform is used at once:
  ros2 param set /tf_node xyz "[-0.025, 0.13, 0.0]"      # meters, in wrist_3_link
  ros2 param set /tf_node rpy_deg "[0.0, 1.0, 0.0]"      # degrees, about wrist_3_link x/y/z
"""

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from tf2_ros import StaticTransformBroadcaster

from skyscraper_common import config


class ConstantTransformPublisher(Node):
    def __init__(self):
        super().__init__('constant_tf_publisher')
        self.declare_parameter('xyz', [float(v) for v in config.WRIST_TO_CAMERA_XYZ])
        self.declare_parameter('rpy_deg', [float(v) for v in config.WRIST_TO_CAMERA_RPY_DEG])
        self.br = StaticTransformBroadcaster(self)
        self.t = TransformStamped()
        self.t.header.frame_id = config.WRIST_FRAME
        self.t.child_frame_id = config.CAMERA_FRAME
        self.set_transform(self.get_parameter('xyz').value, self.get_parameter('rpy_deg').value)
        self.add_on_set_parameters_callback(self.on_params)
        self.create_timer(0.05, self.broadcast)

    def set_transform(self, xyz, rpy_deg):
        xyz = [float(v) for v in xyz]
        rpy_deg = [float(v) for v in rpy_deg]
        rot = R.from_euler('xyz', rpy_deg, degrees=True)
        tr = self.t.transform
        tr.translation.x, tr.translation.y, tr.translation.z = xyz
        tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w = [float(v) for v in rot.as_quat()]
        G = np.eye(4)
        G[:3, :3] = rot.as_matrix()
        G[:3, 3] = xyz
        self.get_logger().info(f'{config.WRIST_FRAME} -> {config.CAMERA_FRAME}: xyz {xyz} m, '
                               f'rpy {rpy_deg} deg\n{np.round(G, 4)}')

    def on_params(self, params):
        new = {p.name: p.value for p in params}
        if not ({'xyz', 'rpy_deg'} & set(new)):
            return SetParametersResult(successful=True)
        xyz = new.get('xyz', self.get_parameter('xyz').value)
        rpy = new.get('rpy_deg', self.get_parameter('rpy_deg').value)
        try:
            if len(xyz) != 3 or len(rpy) != 3:
                raise ValueError('need 3 values')
            self.set_transform(xyz, rpy)
        except (TypeError, ValueError) as e:
            return SetParametersResult(successful=False, reason=f'xyz / rpy_deg: {e}')
        self.broadcast()
        return SetParametersResult(successful=True)

    def broadcast(self):
        self.t.header.stamp = self.get_clock().now().to_msg()
        self.br.sendTransform(self.t)


def main(args=None):
    rclpy.init(args=args)
    node = ConstantTransformPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
