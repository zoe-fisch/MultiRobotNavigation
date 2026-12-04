"""Fuse the physical MBots' maps without starting navigation or control."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare('cooperative_exploration'), 'config', 'exploration.yaml'])
    port = ParameterValue(LaunchConfiguration('port'), value_type=int)
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=config),
        DeclareLaunchArgument('port', default_value='18432'),
        Node(package='cooperative_exploration', executable='mbot_map_receiver',
             parameters=[{'port': port}], output='screen'),
        Node(package='cooperative_exploration', executable='mbot_map_sender',
             parameters=[{'robot_id': 'robot1', 'port': port}], output='screen'),
        Node(package='cooperative_exploration', executable='map_manager',
             parameters=[LaunchConfiguration('params_file')], output='screen'),
    ])
