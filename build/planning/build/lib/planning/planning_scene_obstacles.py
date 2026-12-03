"""Adds the table, wall, computer and the attached camera mount / gripper boxes to MoveIt.

Reads `obstacles_config` (yaml, see config/obstacles.yaml) and publishes a diff on
/planning_scene a few times (MoveIt may come up after this node).
"""

import yaml
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

REPUBLISH_PERIOD = 2.0
REPUBLISH_COUNT = 15


def box(name, frame, size, center):
    co = CollisionObject()
    co.id = name
    co.header.frame_id = frame
    prim = SolidPrimitive()
    prim.type = SolidPrimitive.BOX
    prim.dimensions = [float(v) for v in size]
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = [float(v) for v in center]
    pose.orientation.w = 1.0
    co.primitives.append(prim)
    co.primitive_poses.append(pose)
    co.operation = CollisionObject.ADD
    return co


class PlanningSceneObstacles(Node):
    def __init__(self):
        super().__init__('planning_scene_obstacles')
        self.declare_parameter('obstacles_config', '')
        path = self.get_parameter('obstacles_config').value
        with open(path) as f:
            cfg = yaml.safe_load(f)
        frame = cfg.get('frame_id', 'base_link')
        self.scene = PlanningScene()
        self.scene.is_diff = True
        for name, o in (cfg.get('world_obstacles') or {}).items():
            self.scene.world.collision_objects.append(box(name, frame, o['size'], o['center']))
        for name, o in (cfg.get('attached_obstacles') or {}).items():
            aco = AttachedCollisionObject()
            aco.link_name = o['link']
            aco.object = box(name, o['link'], o['size'], o['center'])
            aco.touch_links = list(o.get('touch_links', []))
            self.scene.robot_state.attached_collision_objects.append(aco)
        self.scene.robot_state.is_diff = True
        self.pub = self.create_publisher(PlanningScene, '/planning_scene', 10)
        self.count = 0
        self.create_timer(REPUBLISH_PERIOD, self.publish)
        self.get_logger().info(f'Loaded obstacles from {path}')

    def publish(self):
        if self.count >= REPUBLISH_COUNT:
            return
        self.pub.publish(self.scene)
        self.count += 1


def main(args=None):
    rclpy.init(args=args)
    node = PlanningSceneObstacles()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
