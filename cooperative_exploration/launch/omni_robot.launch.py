"""Run local navigation, control, and the SSH relay on one Omni Pi."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    robot = LaunchConfiguration('robot_id')
    radius = ParameterValue(LaunchConfiguration('robot_radius_m'), value_type=float)
    port = ParameterValue(LaunchConfiguration('port'), value_type=int)
    enabled = ParameterValue(LaunchConfiguration('motion_enabled'), value_type=bool)

    return LaunchDescription([
        DeclareLaunchArgument('robot_id', choices=['robot1', 'robot2']),
        DeclareLaunchArgument('robot_radius_m', default_value='0.10'),
        DeclareLaunchArgument('port', default_value='18432'),
        DeclareLaunchArgument('motion_enabled', default_value='false'),
        Node(package='cooperative_exploration', executable='mbot_map_sender', namespace=robot,
             parameters=[{'robot_id': robot, 'port': port, 'autonomous': True,
                          'motion_enabled': enabled, 'robot_radius_m': radius}], output='screen'),
        Node(package='cooperative_exploration', executable='navigation', namespace=robot,
             parameters=[{'base_frame': 'base_footprint', 'robot_radius_m': radius,
                          'goal_tolerance': 0.04, 'progress_timeout': 12.0}],
             remappings=[('map', '/map'), ('goal_pose', 'local_goal_pose'),
                         ('cancel_goal', 'local_cancel_goal'), ('goal_status', 'local_goal_status')],
             output='screen'),
        Node(package='cooperative_exploration', executable='robot_controller', namespace=robot,
             parameters=[{'odom_topic': '/odom', 'velocity_topic': 'bridge_cmd_vel',
                          'linear_speed': 0.08, 'angular_speed': 0.3, 'waypoint_tolerance': 0.025}],
             output='screen'),
    ])
