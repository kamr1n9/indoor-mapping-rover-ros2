"""Start the rover in the Gazebo test arena with the custom drive and scan nodes.

    ros2 launch rover_bringup sim.launch.py            # with Gazebo window
    ros2 launch rover_bringup sim.launch.py headless:=true
"""

import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro
import yaml


def rover_dimensions():
    path = os.path.join(get_package_share_directory('rover_description'), 'config', 'rover.yaml')
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def launch_setup(context):
    desc = get_package_share_directory('rover_description')
    bringup = get_package_share_directory('rover_bringup')
    headless = LaunchConfiguration('headless').perform(context).lower() == 'true'
    world = LaunchConfiguration('world').perform(context)
    dims = rover_dimensions()

    gz_args = f'-r -s --headless-rendering {world}' if headless else f'-r {world}'
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items())

    # The Gazebo model is generated from xacro so it shares rover.yaml with the URDF.
    sdf = xacro.process_file(os.path.join(desc, 'urdf', 'rover.sdf.xacro')).toxml()
    sdf_file = os.path.join(tempfile.gettempdir(), 'rover_generated.sdf')
    with open(sdf_file, 'w', encoding='utf-8') as f:
        f.write(sdf)
    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-file', sdf_file, '-name', 'rover', '-allow_renaming', 'false',
                   '-x', LaunchConfiguration('x').perform(context),
                   '-y', LaunchConfiguration('y').perform(context),
                   '-z', str(dims['wheel']['radius'] + 0.005),
                   '-Y', LaunchConfiguration('yaw').perform(context)])

    urdf = xacro.process_file(os.path.join(desc, 'urdf', 'rover.urdf.xacro')).toxml()
    state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        parameters=[{'robot_description': urdf, 'use_sim_time': True}])

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        parameters=[{'config_file': os.path.join(bringup, 'config', 'gz_bridge.yaml'),
                     'use_sim_time': True}])

    wheel = dims['wheel']
    drive = Node(
        package='rover_nodes', executable='mecanum_drive', output='screen',
        parameters=[{'wheel_radius': wheel['radius'],
                     'half_wheelbase': wheel['half_wheelbase'],
                     'half_track': wheel['half_track'],
                     'use_sim_time': True}])

    scan_filter = Node(
        package='rover_nodes', executable='scan_filter', output='screen',
        parameters=[os.path.join(bringup, 'config', 'scan_filter.yaml'), {'use_sim_time': True}])

    return [gazebo, spawn, state_publisher, bridge, drive, scan_filter]


def generate_launch_description():
    world = os.path.join(get_package_share_directory('rover_description'), 'worlds', 'arena.sdf')
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false',
                              description='Run Gazebo without its window'),
        DeclareLaunchArgument('world', default_value=world),
        DeclareLaunchArgument('x', default_value='-0.6'),
        DeclareLaunchArgument('y', default_value='-1.2'),
        DeclareLaunchArgument('yaw', default_value='1.5708'),
        OpaqueFunction(function=launch_setup),
    ])
