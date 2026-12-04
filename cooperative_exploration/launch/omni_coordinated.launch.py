"""Run the coordinated exploration stack on the first physical Omni Pi."""

from math import isfinite

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def start_nodes(context):
    starts = {}
    for robot in ('robot1', 'robot2'):
        name = f'{robot}_start_pose'
        pose = [float(value) for value in LaunchConfiguration(name).perform(context).split(',')]
        if len(pose) != 3 or not all(isfinite(value) for value in pose):
            raise ValueError(f'{name} must be x,y,yaw in meters and radians')
        starts[name] = pose
    if starts['robot1_start_pose'][:2] == starts['robot2_start_pose'][:2]:
        raise ValueError('The two robots must have distinct measured starting positions')

    radius = ParameterValue(LaunchConfiguration('robot_radius_m'), value_type=float)
    port = ParameterValue(LaunchConfiguration('port'), value_type=int)
    robot_launch = PathJoinSubstitution([
        FindPackageShare('cooperative_exploration'), 'launch', 'omni_robot.launch.py'
    ])
    return [
        Node(package='cooperative_exploration', executable='mbot_map_receiver',
             parameters=[{'port': port, 'autonomous': True}], output='screen'),
        Node(package='cooperative_exploration', executable='map_manager',
             parameters=[starts], output='screen'),
        Node(package='cooperative_exploration', executable='explorer', parameters=[starts, {
            'active_robots': 'robot1,robot2', 'pose_timeout_s': 1.0,
            'robot1_base_frame': 'robot1/base_footprint', 'robot2_base_frame': 'robot2/base_footprint',
            'robot_radius_m': radius,
            'help_enabled': ParameterValue(LaunchConfiguration('help_enabled'), value_type=bool),
        }], output='screen'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(robot_launch),
            launch_arguments={'robot_id': 'robot1', 'port': LaunchConfiguration('port'),
                              'robot_radius_m': LaunchConfiguration('robot_radius_m'),
                              'motion_enabled': LaunchConfiguration('motion_enabled')}.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot1_start_pose', description='Measured map origin in shared frame: x,y,yaw'),
        DeclareLaunchArgument('robot2_start_pose', description='Measured map origin in shared frame: x,y,yaw'),
        DeclareLaunchArgument('robot_radius_m', default_value='0.10'),
        DeclareLaunchArgument('port', default_value='18432'),
        DeclareLaunchArgument('motion_enabled', default_value='false'),
        DeclareLaunchArgument('help_enabled', default_value='true'),
        OpaqueFunction(function=start_nodes),
    ])
