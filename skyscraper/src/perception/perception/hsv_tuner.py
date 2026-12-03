"""HSV tuner for the tape and block colors (adapted from lab5).

Shows the RealSense color image next to the HSV mask, with trackbars for one range
of one color. Keys: p = print the `ros2 param set` line + config.py line, q = quit.
  ros2 run perception hsv_tuner                                  # tape (TAPE_COLOR)
  ros2 run perception hsv_tuner --ros-args -p color:=green
  ros2 run perception hsv_tuner --ros-args -p color:=red -p range_index:=1   # red's 2nd range
"""

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from skyscraper_common import config

WINDOW = 'hsv_tuner'
VIEW_SIZE = (640, 360)
NAMES = ('H min', 'H max', 'S min', 'V min')


class HsvTuner(Node):
    def __init__(self):
        super().__init__('hsv_tuner')
        self.declare_parameter('image_topic', config.COLOR_IMAGE_TOPIC)
        self.declare_parameter('color', config.TAPE_COLOR)
        self.declare_parameter('range_index', 0)
        self.color = self.get_parameter('color').value
        self.idx = int(self.get_parameter('range_index').value)
        default_node = '/tape_detector' if self.color == config.TAPE_COLOR else '/block_detector'
        self.declare_parameter('target_node', default_node)
        self.flat = list(getattr(config, f'{self.color.upper()}_HSV'))
        self.bridge = CvBridge()
        self.frame = None
        topic = self.get_parameter('image_topic').value
        self.create_subscription(Image, topic, self.image_cb, 1)
        cv2.namedWindow(WINDOW)
        start = self.flat[4 * self.idx:4 * self.idx + 4]
        for name, val, mx in zip(NAMES, start, (179, 179, 255, 255)):
            cv2.createTrackbar(name, WINDOW, int(val), mx, lambda _v: None)
        self.create_timer(0.05, self.update)
        self.get_logger().info(f'Tuning {self.color} range {self.idx} on {topic}. '
                               'Keys: p = print params, q = quit')

    def image_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.frame = cv2.resize(img, VIEW_SIZE)

    def values(self):
        return [cv2.getTrackbarPos(n, WINDOW) for n in NAMES]

    def update(self):
        if self.frame is not None:
            h_min, h_max, s_min, v_min = self.values()
            hsv = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, 255, 255]))
            cv2.imshow(WINDOW, np.hstack((self.frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            flat = list(self.flat)
            flat[4 * self.idx:4 * self.idx + 4] = self.values()
            node = self.get_parameter('target_node').value
            print(f'ros2 param set {node} {self.color}_hsv "{flat}"')
            print(f'# config.py: {self.color.upper()}_HSV = {flat}')
        elif key == ord('q'):
            raise SystemExit


def main(args=None):
    rclpy.init(args=args)
    node = HsvTuner()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
