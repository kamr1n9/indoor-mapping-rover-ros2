"""YOLOv5 object detection on the rover camera.

    ros2 launch rover_bringup detector.launch.py model_path:=/path/to/yolov5n.onnx
    ros2 launch rover_bringup detector.launch.py model_path:=... classes:="['person', 'chair']"
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def setup(context):
    params = {
        'model_path': LaunchConfiguration('model_path').perform(context),
        'max_rate': float(LaunchConfiguration('max_rate').perform(context)),
        'conf_threshold': float(LaunchConfiguration('conf_threshold').perform(context)),
        'use_sim_time': LaunchConfiguration('use_sim_time').perform(context).lower() == 'true',
    }
    classes = yaml.safe_load(LaunchConfiguration('classes').perform(context)) or []
    if classes:
        params['classes'] = [str(c) for c in classes]
    names = LaunchConfiguration('class_names_file').perform(context)
    if names:
        params['class_names_file'] = names
    return [Node(package='rover_nodes', executable='yolo_detector', output='screen',
                 remappings=[('image', LaunchConfiguration('image_topic'))],
                 parameters=[params])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model_path', description='YOLOv5 ONNX file (FP32)'),
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('classes', default_value='[]',
                              description='Class names to keep, e.g. "[person, chair]"'),
        DeclareLaunchArgument('class_names_file', default_value='',
                              description='Names of a custom-trained model, one per line'),
        DeclareLaunchArgument('max_rate', default_value='5.0'),
        DeclareLaunchArgument('conf_threshold', default_value='0.4'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        OpaqueFunction(function=setup),
    ])
