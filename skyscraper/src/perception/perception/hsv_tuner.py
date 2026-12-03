"""HSV tuner for the tape color (adapted from lab5).

Shows the RealSense color image next to the HSV mask, with trackbars.
Keys: p = print `ros2 param set` lines for tape_detector, q = quit.
Run: ros2 run perception hsv_tuner   (optional: -p target_node:=/tape_detector)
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


class HsvTuner(Node):
    def __init__(self):
        super().__init__('hsv_tuner')
        self.declare_parameter('image_topic', config.COLOR_IMAGE_TOPIC)
        self.declare_parameter('target_node', '/tape_detector')
        self.bridge = CvBridge()
        self.frame = None
        topic = self.get_parameter('image_topic').value
        self.create_subscription(Image, topic, self.image_cb, 1)
        cv2.namedWindow(WINDOW)
        for name, val, mx in (('H min', config.TAPE_H_MIN, 179), ('H max', config.TAPE_H_MAX, 179),
                              ('S min', config.TAPE_S_MIN, 255), ('V min', config.TAPE_V_MIN, 255)):
            cv2.createTrackbar(name, WINDOW, int(val), mx, lambda _v: None)
        self.create_timer(0.05, self.update)
        self.get_logger().info(f'Tuning on {topic}. Keys: p = print params, q = quit')

    def image_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.frame = cv2.resize(img, VIEW_SIZE)

    def values(self):
        return [cv2.getTrackbarPos(n, WINDOW) for n in ('H min', 'H max', 'S min', 'V min')]

    def update(self):
        if self.frame is not None:
            h_min, h_max, s_min, v_min = self.values()
            hsv = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, 255, 255]))
            cv2.imshow(WINDOW, np.hstack((self.frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            node = self.get_parameter('target_node').value
            for name, v in zip(('tape_h_min', 'tape_h_max', 'tape_s_min', 'tape_v_min'),
                               self.values()):
                print(f'ros2 param set {node} {name} {v}')
            print('# and copy into skyscraper_common/config.py: '
                  'TAPE_H_MIN, TAPE_H_MAX, TAPE_S_MIN, TAPE_V_MIN = %d, %d, %d, %d'
                  % tuple(self.values()))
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
