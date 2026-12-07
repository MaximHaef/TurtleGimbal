"""Starts all gimbal nodes, each in its own process.

    ros2 launch gimbal_bringup gimbal.launch.py [model:=<name>|none|<path>]

`model` overrides the predictor's residual network from gimbal.yaml
(gimbal_predictor/models/README.md). gimbal_control gets the same value, because it uses that
model's IMU A mounting R_BA unless `mounting_file` is set.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    params = os.path.join(get_package_share_directory('gimbal_bringup'), 'config', 'gimbal.yaml')
    model = LaunchConfiguration('model').perform(context)
    predictor_params = [params] + ([{'model': model}] if model else [])
    return [
        Node(package='gimbal_control', executable='imu_node', name='imu_a',
             parameters=[params], output='screen'),
        Node(package='gimbal_predictor', executable='predictor_node', name='predictor',
             parameters=predictor_params, output='screen'),
        Node(package='gimbal_control', executable='control_node', name='gimbal_control',
             parameters=predictor_params, output='screen'),
        Node(package='gimbal_vision', executable='vision_node', name='vision',
             parameters=[params], output='screen'),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model', default_value='',
                              description='predictor model: folder name in gimbal_predictor/models, '
                                          'path to a model folder, or none; empty = gimbal.yaml'),
        OpaqueFunction(function=nodes),
    ])
