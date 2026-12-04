"""Skyscraper bringup (based on lab5 bringup).

Starts: RealSense (pointcloud on), perception nodes, wrist->camera static TF, MoveIt
(ur_moveit_config, ur7e), planning-scene obstacles and the orchestrator.
NOT started here (start them as in lab5, per staff instructions): the UR driver
(ur_robot_driver), free-drive, and the /toggle_gripper service.

  ros2 launch planning skyscraper_bringup.launch.py mode:=both dry_run:=false
  ros2 service call /skyscraper/start std_srvs/srv/Trigger
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from skyscraper_common import config


def generate_launch_description():
    mode = LaunchConfiguration('mode')
    dry_run = LaunchConfiguration('dry_run')
    auto_start = LaunchConfiguration('auto_start')
    launch_rviz = LaunchConfiguration('launch_rviz')
    use_camera = LaunchConfiguration('use_camera')
    segmenter = LaunchConfiguration('segmenter')

    args = [
        DeclareLaunchArgument('mode', default_value='both', description='build | demolish | both'),
        DeclareLaunchArgument('dry_run', default_value='false',
                              description='plan and print, never move the arm or gripper'),
        DeclareLaunchArgument('auto_start', default_value='false',
                              description='start the run without calling /skyscraper/start'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        DeclareLaunchArgument('use_camera', default_value='true',
                              description='set false if the RealSense is already running'),
        DeclareLaunchArgument('segmenter', default_value=config.SEGMENTER,
                              description='block segmentation: sam2 | hsv'),
    ]

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
        launch_arguments={
            'pointcloud.enable': 'true',
            'rgb_camera.color_profile': '1920x1080x30',
        }.items(),
        condition=IfCondition(use_camera),
    )

    perception_nodes = [
        Node(package='perception', executable='block_detector', name='block_detector',
             output='screen', parameters=[{'segmenter': segmenter}]),
    ] + [
        Node(package='perception', executable=name, name=name, output='screen')
        for name in ('tape_detector', 'tower_state')
    ]

    tf_node = Node(package='planning', executable='tf', name='tf_node', output='screen')

    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ur_moveit_config'), 'launch', 'ur_moveit.launch.py')),
        launch_arguments={'ur_type': 'ur7e', 'launch_rviz': launch_rviz}.items(),
    )

    obstacles = Node(
        package='planning', executable='planning_scene_obstacles',
        name='planning_scene_obstacles', output='screen',
        parameters=[{'obstacles_config': os.path.join(
            get_package_share_directory('planning'), 'config', 'obstacles.yaml')}],
    )

    orchestrator = Node(
        package='planning', executable='orchestrator', name='orchestrator', output='screen',
        parameters=[{
            'mode': mode,
            'dry_run': ParameterValue(dry_run, value_type=bool),
            'auto_start': ParameterValue(auto_start, value_type=bool),
        }],
    )

    shutdown_on_exit = RegisterEventHandler(OnProcessExit(
        target_action=orchestrator,
        on_exit=[EmitEvent(event=Shutdown(reason='orchestrator exited'))],
    ))

    return LaunchDescription(args + [realsense] + perception_nodes +
                             [tf_node, moveit, obstacles, orchestrator, shutdown_on_exit])
