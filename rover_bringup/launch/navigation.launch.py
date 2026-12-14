"""Navigation stage: simulation + Nav2 on a saved map, optionally with a mission.

    ros2 launch rover_bringup navigation.launch.py
    ros2 launch rover_bringup navigation.launch.py mission:=true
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
    nav2 = get_package_share_directory('nav2_bringup')
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('map', default_value=os.path.join(bringup, 'maps', 'arena.yaml')),
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(bringup, 'config', 'nav2_params.yaml')),
        DeclareLaunchArgument('mission', default_value='false',
                              description='Run the waypoint mission once Nav2 is up'),
        DeclareLaunchArgument('waypoints_file',
                              default_value=os.path.join(bringup, 'config', 'mission_arena.yaml')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'sim.launch.py')),
            launch_arguments={'headless': LaunchConfiguration('headless')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav2, 'launch', 'bringup_launch.py')),
            launch_arguments={
                'map': LaunchConfiguration('map'),
                'params_file': LaunchConfiguration('params_file'),
                'use_sim_time': 'true',
                'autostart': 'true',
                'use_composition': 'False',
            }.items()),
        Node(package='rover_nodes', executable='mission_runner', output='screen',
             condition=IfCondition(LaunchConfiguration('mission')),
             parameters=[{'waypoints_file': LaunchConfiguration('waypoints_file'),
                          'use_sim_time': True}]),
        Node(package='rviz2', executable='rviz2', condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', os.path.join(bringup, 'config', 'rover.rviz')],
             parameters=[{'use_sim_time': True}]),
    ])
