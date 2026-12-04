"""Run a complete two-robot demo using the built-in maze simulator."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start_nodes(context):
    starts = {'robot1': [0.5, 0.5, 0.0], 'robot2': [3.5, 3.5, 0.0]}
    selected = LaunchConfiguration('active_robots').perform(context)
    robots = [robot.strip() for robot in selected.split(',')]
    if not robots or len(set(robots)) != len(robots) or any(robot not in starts for robot in robots):
        raise ValueError('Choose robot1, robot2, or both for active_robots')

    radius = ParameterValue(LaunchConfiguration('robot_radius_m'), value_type=float)
    start_poses = {f'{robot}_start_pose': pose for robot, pose in starts.items()}
    common = {'active_robots': selected, **start_poses}
    actions = []
    for robot in robots:
        pose = starts[robot]
        actions.extend([
            Node(package='cooperative_exploration', executable='simulated_maze', namespace=robot,
                 parameters=[{'start_pose': pose, 'robot_radius_m': radius, 'publish_reference': robot == robots[0]}], output='screen'),
            Node(package='cooperative_exploration', executable='navigation', namespace=robot,
                 parameters=[{'robot_radius_m': radius, 'goal_tolerance': 0.03}], output='screen'),
            Node(package='cooperative_exploration', executable='robot_controller', namespace=robot,
                 parameters=[{'waypoint_tolerance': 0.02}], output='screen'),
        ])
    actions.extend([
        Node(package='cooperative_exploration', executable='map_manager', parameters=[common], output='screen'),
        Node(package='cooperative_exploration', executable='explorer', output='screen', parameters=[
            common,
            {'robot_radius_m': radius,
             'results_directory': ParameterValue(LaunchConfiguration('results_directory'), value_type=str),
             'coverage_target': ParameterValue(LaunchConfiguration('coverage_target'), value_type=float),
             'estimated_maze_area_m2': ParameterValue(LaunchConfiguration('estimated_maze_area_m2'), value_type=float),
             'help_enabled': ParameterValue(LaunchConfiguration('help_enabled'), value_type=bool)},
        ]),
    ])
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('active_robots', default_value='robot1,robot2'),
        DeclareLaunchArgument('robot_radius_m', default_value='0.10'),
        DeclareLaunchArgument('estimated_maze_area_m2', default_value='14.0'),
        DeclareLaunchArgument('coverage_target', default_value='90.0'),
        DeclareLaunchArgument('results_directory', default_value='results/data'),
        DeclareLaunchArgument('help_enabled', default_value='false'),
        OpaqueFunction(function=start_nodes),
    ])
