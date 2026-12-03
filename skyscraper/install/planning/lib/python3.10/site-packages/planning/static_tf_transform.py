"""Static TF wrist_3_link -> camera_depth_optical_frame (lab5), values from config.py.

Re-sent on a timer, as in lab5, so it keeps priority over any camera_link-based
transform for the same child frame published by the RealSense driver.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from tf2_ros import StaticTransformBroadcaster

from skyscraper_common import config


class ConstantTransformPublisher(Node):
    def __init__(self):
        super().__init__('constant_tf_publisher')
        self.declare_parameter('xyz', list(config.WRIST_TO_CAMERA_XYZ))
        self.declare_parameter('rpy', list(config.WRIST_TO_CAMERA_RPY))
        xyz = [float(v) for v in self.get_parameter('xyz').value]
        rpy = [float(v) for v in self.get_parameter('rpy').value]
        G = np.eye(4)
        G[:3, :3] = R.from_euler('xyz', rpy).as_matrix()
        G[:3, 3] = xyz
        q = R.from_matrix(G[:3, :3]).as_quat()
        self.br = StaticTransformBroadcaster(self)
        self.t = TransformStamped()
        self.t.header.frame_id = config.WRIST_FRAME
        self.t.child_frame_id = config.CAMERA_FRAME
        self.t.transform.translation.x, self.t.transform.translation.y, \
            self.t.transform.translation.z = xyz
        (self.t.transform.rotation.x, self.t.transform.rotation.y,
         self.t.transform.rotation.z, self.t.transform.rotation.w) = [float(v) for v in q]
        self.create_timer(0.05, self.broadcast)
        self.get_logger().info(f'{config.WRIST_FRAME} -> {config.CAMERA_FRAME}:\n{np.round(G, 4)}')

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
