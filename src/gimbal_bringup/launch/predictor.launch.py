"""Starts only the predictor, for running it on the robot Pi (src/gimbal_predictor/ROBOT_PI.md).

    ros2 launch gimbal_bringup predictor.launch.py [model:=<name>|none|<path>] [threads:=1]
                                                   [nice:=10] [cpus:=2,3] [period:=0.1] [samples:=4]

Parameters come from the same gimbal.yaml as on the gimbal Pi; keep the two copies equal. The
gimbal Pi then runs `gimbal.launch.py predictor:=false` with the same `model`.

The robot Pi also runs base_command, the robot's stop on timeout, and kobuki_node. So the
predictor gets few ONNX Runtime threads (`threads`, overrides `inference_threads`), a lower
priority (`nice`) and, if `cpus` is given, only those cores (taskset). `period` and `samples`
override predictor_period and num_samples of gimbal.yaml, to fit the inference time measured here.

`mounting_file` in gimbal.yaml is an absolute path on the gimbal Pi. If it does not exist here,
the file of the same name in this machine's installed gimbal_bringup/config is used (the same
file, copied with the package); the launch fails if there is none.
"""
import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def local_mounting_file(params, config_dir):
    """The predictor's mounting_file of gimbal.yaml, moved into config_dir if it is not on this machine."""
    with open(params) as f:
        path = (yaml.safe_load(f)['predictor']['ros__parameters'].get('mounting_file') or '').strip()
    if not path or os.path.isfile(path):
        return path
    local = os.path.join(config_dir, os.path.basename(path))
    if not os.path.isfile(local):
        raise FileNotFoundError(f'mounting_file {path} of gimbal.yaml is not on this machine, '
                                f'and neither is {local}')
    return local


def nodes(context):
    config_dir = os.path.join(get_package_share_directory('gimbal_bringup'), 'config')
    params = os.path.join(config_dir, 'gimbal.yaml')
    arg = lambda name: LaunchConfiguration(name).perform(context).strip()  # noqa: E731
    overrides = {'inference_threads': int(arg('threads')),
                 'mounting_file': local_mounting_file(params, config_dir)}
    if arg('model'):
        overrides['model'] = arg('model')
    if arg('period'):
        overrides['predictor_period'] = float(arg('period'))
    if arg('samples'):
        overrides['num_samples'] = int(arg('samples'))
    prefix = f'nice -n {int(arg("nice"))}'
    if arg('cpus'):
        prefix = f'taskset -c {arg("cpus")} ' + prefix
    return [Node(package='gimbal_predictor', executable='predictor_node', name='predictor',
                 parameters=[params, overrides], prefix=prefix, output='screen')]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model', default_value='',
                              description='folder name in gimbal_predictor/models, path to a model folder, '
                                          'or none; empty = gimbal.yaml'),
        DeclareLaunchArgument('threads', default_value='1',
                              description='ONNX Runtime threads (replaces inference_threads of gimbal.yaml)'),
        DeclareLaunchArgument('nice', default_value='10',
                              description='nice level of the predictor process (higher = lower priority)'),
        DeclareLaunchArgument('cpus', default_value='',
                              description='cores for the predictor, e.g. 2,3 (taskset); empty = any core'),
        DeclareLaunchArgument('period', default_value='',
                              description='predictor period [s] (replaces predictor_period); empty = gimbal.yaml'),
        DeclareLaunchArgument('samples', default_value='',
                              description='M (replaces num_samples); empty = gimbal.yaml'),
        OpaqueFunction(function=nodes),
    ])
