"""Mapping stage: simulation + slam_toolbox. Drive the rover around (teleop or
scripts/mapping_tour.py), then save the map:

    ros2 launch rover_bringup mapping.launch.py
    ros2 run nav2_map_server map_saver_cli -f arena --ros-args -p use_sim_time:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup = get_package_share_directory('rover_bringup')
    slam = get_package_share_directory('slam_toolbox')
    rviz = LaunchConfiguration('rviz')
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='false'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'sim.launch.py')),
            launch_arguments={'headless': LaunchConfiguration('headless')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(slam, 'launch', 'online_async_launch.py')),
            launch_arguments={
                'use_sim_time': 'true',
                'slam_params_file': os.path.join(bringup, 'config', 'slam_toolbox.yaml'),
            }.items()),
        Node(package='rviz2', executable='rviz2', condition=IfCondition(rviz),
             arguments=['-d', os.path.join(bringup, 'config', 'rover.rviz')],
             parameters=[{'use_sim_time': True}]),
    ])
