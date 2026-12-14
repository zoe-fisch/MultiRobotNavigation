"""Start the exploration stack for physical robots publishing sensor data."""

from os import environ
from shlex import quote

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from launch_ros.substitutions import FindPackageShare
from lifecycle_msgs.msg import Transition


def start_nodes(context):
    active_robots = LaunchConfiguration('active_robots').perform(context)
    robots = [robot.strip() for robot in active_robots.split(',') if robot.strip()]
    radius = float(LaunchConfiguration('robot_radius_m').perform(context))
    maze_area = float(LaunchConfiguration('estimated_maze_area_m2').perform(context))
    params_file = LaunchConfiguration('params_file')
    common = {'active_robots': active_robots, 'shared_frame': LaunchConfiguration('shared_frame').perform(context)}
    slam_config = PathJoinSubstitution([FindPackageShare('slam_toolbox'), 'config', 'mapper_params_online_async.yaml'])
    domains = [int(domain) for domain in LaunchConfiguration('hardware_domains').perform(context).split(',')]
    shared_domain = int(environ.get('ROS_DOMAIN_ID') or '0')
    if len(domains) < len(robots):
        raise ValueError('Provide a hardware domain for each active robot')
    domains = domains[:len(robots)]
    if len(robots) != len(set(robots)) or len(set(domains)) != len(domains):
        raise ValueError('Robot names and raw hardware domains must be distinct')
    if any(not 0 <= domain <= 232 or domain == shared_domain for domain in domains):
        raise ValueError('Hardware domains must be valid and separate from the exploration domain')

    hosts_arg = LaunchConfiguration('robot_hosts').perform(context)
    hosts = [host.strip() for host in hosts_arg.split(',')] if hosts_arg else []
    if hosts and (len(hosts) != len(robots) or len(set(hosts)) != len(hosts) or not all(hosts)):
        raise ValueError('Provide one distinct SSH host per active robot')
    hardware_workspace = LaunchConfiguration('hardware_workspace').perform(context)

    actions = []
    base_frames = {f'{robot}_base_frame': f'{robot}/base_footprint' for robot in robots}
    for index, (robot, domain) in enumerate(zip(robots, domains)):
        if hosts:
            setup = quote(hardware_workspace)
            if not hardware_workspace.startswith('/'):
                setup = f'"$HOME"/{setup}'
            remote = (
                f'source {setup}/install/setup.bash && '
                f'export ROS_DOMAIN_ID={domain} && exec ros2 launch mbot_bringup mbot_bringup.launch.py'
            )
            actions.append(ExecuteProcess(
                cmd=['ssh', '-tt', '-o', 'BatchMode=yes', '--', hosts[index], 'bash -lc ' + quote(remote)],
                name=f'{robot}_bringup', output='screen',
            ))
        base = base_frames[f'{robot}_base_frame']
        slam = LifecycleNode(
            package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox',
            namespace=robot, output='screen',
            parameters=[slam_config, {
                'map_frame': f'{robot}/map', 'odom_frame': f'{robot}/odom', 'base_frame': base,
                'map_name': f'/{robot}/map', 'scan_topic': f'/{robot}/scan',
                'mode': 'mapping', 'use_sim_time': False,
            }],
        )
        actions.extend([
            Node(package='cooperative_exploration', executable='mbot_bridge', namespace=robot,
                 additional_env={'MBOT_RAW_DOMAIN_ID': str(domain)}, output='screen'),
            RegisterEventHandler(OnStateTransition(
                target_lifecycle_node=slam, start_state='configuring', goal_state='inactive',
                entities=[EmitEvent(event=ChangeState(
                    lifecycle_node_matcher=matches_action(slam),
                    transition_id=Transition.TRANSITION_ACTIVATE,
                ))],
            )),
            slam,
            EmitEvent(event=ChangeState(
                lifecycle_node_matcher=matches_action(slam),
                transition_id=Transition.TRANSITION_CONFIGURE,
            )),
            Node(package='cooperative_exploration', executable='navigation', namespace=robot,
                 parameters=[{'base_frame': base, 'robot_radius_m': radius, 'goal_tolerance': 0.03}], output='screen'),
            Node(package='cooperative_exploration', executable='robot_controller', namespace=robot,
                 parameters=[{'waypoint_tolerance': 0.02}], output='screen'),
        ])
    actions.extend([
        Node(package='cooperative_exploration', executable='map_manager',
             parameters=[params_file, common], output='screen'),
        Node(package='cooperative_exploration', executable='explorer', output='screen',
             parameters=[params_file, common, {
                 **base_frames, 'robot_radius_m': radius, 'estimated_maze_area_m2': maze_area,
                 'results_directory': LaunchConfiguration('results_directory').perform(context),
                 'coverage_target': float(LaunchConfiguration('coverage_target').perform(context)),
                 'help_enabled': LaunchConfiguration('help_enabled').perform(context).lower() == 'true',
             }]),
    ])
    return actions


def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare('cooperative_exploration'), 'config', 'exploration.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('active_robots', default_value='robot1,robot2'),
        DeclareLaunchArgument('hardware_domains', default_value='41,42'),
        DeclareLaunchArgument('robot_hosts', default_value=''),
        DeclareLaunchArgument('hardware_workspace', default_value='mbot_ros2_ws'),
        DeclareLaunchArgument('shared_frame', default_value='shared_map'),
        DeclareLaunchArgument('help_enabled', default_value='false'),
        DeclareLaunchArgument('robot_radius_m', default_value='0.10'),
        DeclareLaunchArgument('estimated_maze_area_m2', default_value='14.0'),
        DeclareLaunchArgument('coverage_target', default_value='90.0'),
        DeclareLaunchArgument('results_directory', default_value='results/data'),
        DeclareLaunchArgument('params_file', default_value=config),
        OpaqueFunction(function=start_nodes),
    ])
