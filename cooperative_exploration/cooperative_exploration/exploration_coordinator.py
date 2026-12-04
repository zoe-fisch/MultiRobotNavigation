"""Coordinate frontier exploration and return-to-start from the laptop."""

import json
from math import atan2, cos, sin

import rclpy
from geometry_msgs.msg import Pose, PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .communication import GoalStatus
from .frontier_detection import FrontierDetector
from .route_planning import estimate_route
from .task_allocator import FrontierGoal, RouteEstimate, TaskAllocator

class ExplorationCoordinator(Node):
    def __init__(self):
        super().__init__('exploration_coordinator')

        # Read active robots, measured starting poses, shared frame and help settings.
        robot_parameter = self.declare_parameter(
            'active_robots', ['robot1', 'robot2']
        ).value
        if isinstance(robot_parameter, str):
            self.active_robots = [
                robot_id.strip()
                for robot_id in robot_parameter.split(',')
                if robot_id.strip()
            ]
        else:
            self.active_robots = list(robot_parameter)

        self.shared_frame = self.declare_parameter(
            'shared_frame', 'shared_map'
        ).value
        self.help_enabled = self.declare_parameter(
            'help_enabled', False
        ).value
        self.nominal_speed_mps = self.declare_parameter(
            'nominal_speed_mps', 0.15
        ).value
        self.robot_radius_m = self.declare_parameter(
            'robot_radius_m', 0.10
        ).value
        self.sensor_range_m = self.declare_parameter(
            'sensor_range_m', 1.0
        ).value
        minimum_gain = self.declare_parameter(
            'minimum_gain_cells', 10
        ).value
        keep_goal_below = self.declare_parameter(
            'keep_goal_below_s', 5.0
        ).value

        self.starting_poses = {}  # Dictionary to store measured starting poses for each robot
        self.poses = {}  # Dictionary to store robot poses
        self.shared_map = None  # Latest fused occupancy grid

        # Initialize frontier detection, allocation and metrics.
        self.frontier_goals = []  # List of detected frontier goals
        self.active_goals = {}  # Dictionary to store active goals for each robot
        self.route_estimates = {}  # Dictionary to store route estimates for each robot-goal pair
        self.metrics = None  # MetricsCollector instance for performance metrics
        self.frontier_detector = FrontierDetector()
        self.goal_correlations = {}
        self.return_goals = set()
        self.blocked_return_goals = set()
        self.frontier_id_counter = 0
        self.previous_frontiers = {}

        # Subscribe to /shared_map and each robot goal_status and create goal publishers.
        self.goal_status_subs = {} # Dictionary to store goal status subscribers for each robot(#Communicaiton)
        self.subscriber = self.create_subscription(OccupancyGrid, "/shared_map", self.get_shared_map, 10)
        self.goal_pubs = {}  # Dictionary to store goal publishers for each robot(#Communicaiton)

        for robot_id in self.active_robots:
            starting_parameter = self.declare_parameter(
                f'{robot_id}_start_pose', [0.0, 0.0, 0.0]
            ).value
            if len(starting_parameter) >= 2:
                yaw = float(starting_parameter[2]) if len(starting_parameter) >= 3 else 0.0
                start_pose = PoseStamped()
                start_pose.header.frame_id = self.shared_frame
                start_pose.pose.position.x = float(starting_parameter[0])
                start_pose.pose.position.y = float(starting_parameter[1])
                start_pose.pose.orientation = Quaternion(
                    z=sin(yaw / 2.0),
                    w=cos(yaw / 2.0),
                )
                self.starting_poses[robot_id] = start_pose
                self.active_goals[robot_id] = None
                self.poses[robot_id] = None

            base_frame = self.declare_parameter(
                f'{robot_id}_base_frame', f'{robot_id}/base_link'
            ).value
            map_frame = self.declare_parameter(
                f'{robot_id}_map_frame', f'{robot_id}/map'
            ).value
            self.goal_status_subs[robot_id] = self.create_subscription(
                String,
                f'/{robot_id}/goal_status',
                lambda msg, rid=robot_id: self.get_goal_status_message(rid, msg),
                10,
            )
            self.goal_pubs[robot_id] = self.create_publisher(
                PoseStamped, f'/{robot_id}/goal_pose', 10
            )
            setattr(self, f'{robot_id}_base_frame', base_frame)
            setattr(self, f'{robot_id}_map_frame', map_frame)

        #Set up TF (meaning the transform buffer) and the periodic coordination timer.
        self.tf_buffer = Buffer() # Buffer for storing TF transforms
        self.tf_listener = TransformListener(self.tf_buffer, self)  # This sets up a listener to receive TF transforms and populate the buffer
        self.coordination_timer = self.create_timer(1.0, self.coordination_loop)  # Call coordination_loop every second

        # Initialize the task allocator and its reservation settings.
        self.task_allocator = TaskAllocator(
            minimum_gain_cells=int(minimum_gain),
            keep_goal_below_s=float(keep_goal_below),
        )

    def get_shared_map(self, msg: OccupancyGrid) -> None:
        """Cache the latest fused occupancy grid."""
        self.shared_map = msg

    def lookup_robot_pose(self, robot_id: str) -> PoseStamped:
        """Use TF to obtain the robot base pose in the shared map frame."""
        # Get the robot's position and orientation in the shared map frame.
        try:
            base_frame = getattr(self, f'{robot_id}_base_frame', f'{robot_id}/base_link')
            transform = self.tf_buffer.lookup_transform(
                self.shared_frame, base_frame, Time()
            )
        except TransformException:
            return None

        # Store the robot's position and orientation in a PoseStamped message.
        pose = PoseStamped()
        pose.header = transform.header

        pos = transform.transform.translation
        pose.pose.position.x = pos.x
        pose.pose.position.y = pos.y
        pose.pose.position.z = pos.z
        pose.pose.orientation = transform.transform.rotation

        return pose

    def get_goal_status(self, robot_id: str, goal_id: str, status: GoalStatus) -> None:
        """Apply reached, blocked or canceled feedback to the matching active goal."""

        # Ignore feedback for goals that are no longer active.
        correlation = self.goal_correlations.get(robot_id)
        active_goal_id = correlation[0] if correlation is not None else None
        active_frontier_id = correlation[1] if correlation is not None else self.active_goals.get(robot_id)
        if goal_id not in (active_goal_id, active_frontier_id):
            return

        if robot_id in self.return_goals:
            if status == GoalStatus.REACHED:
                self.return_goals.remove(robot_id)
                self.blocked_return_goals.discard(robot_id)
            elif status == GoalStatus.BLOCKED:
                self.blocked_return_goals.add(robot_id)
                self.return_goals.discard(robot_id)
            elif status == GoalStatus.CANCELED:
                self.blocked_return_goals.discard(robot_id)
            self.goal_correlations.pop(robot_id, None)
            return

        # Release reached, blocked or canceled exploration goals.
        if status in (GoalStatus.REACHED, GoalStatus.CANCELED, GoalStatus.BLOCKED):
            if active_frontier_id is not None:
                self.task_allocator.release_reservation(robot_id, active_frontier_id)
            self.task_allocator.release_reservation(robot_id, goal_id)
            self.active_goals[robot_id] = None
            self.goal_correlations.pop(robot_id, None)

    def get_goal_status_message(self, robot_id: str, msg: String) -> None:
        """Parse a goal-status JSON message and apply it."""
        try:
            status_data = json.loads(msg.data)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(status_data, dict):
            return
        if status_data.get('robot_id') != robot_id:
            return
        goal_id = status_data.get('goal_id')
        status_value = status_data.get('status')
        try:
            status = GoalStatus(status_value)
        except (TypeError, ValueError):
            return
        if isinstance(goal_id, str):
            self.get_goal_status(robot_id, goal_id, status)

    def publish_goal(self, robot_id: str, goal_id: str, shared_pose: PoseStamped) -> None:
        """Transform a shared-frame goal into the receiving robot's local map frame."""

        #Publish the local pose using its header stamp as the goal correlation ID.
        publisher = self.goal_pubs.get(robot_id) # find the correct pubisher
        if publisher is None:
            return
        try:
            map_frame = getattr(self, f'{robot_id}_map_frame', f'{robot_id}/map')
            local_pose = self.tf_buffer.transform(shared_pose, map_frame)
        except TransformException:
            return
        stamp = local_pose.header.stamp
        stamp_id = f'{stamp.sec}.{stamp.nanosec:09d}'
        if stamp_id == '0.000000000':
            stamp_id = f'{self.get_clock().now().sec}.{self.get_clock().now().nanosec:09d}'
            local_pose.header.stamp = self.get_clock().now().to_msg()
        self.goal_correlations[robot_id] = (stamp_id, goal_id)
        publisher.publish(local_pose)

    def calculate_marginal_gain(
        self, candidate_goal: FrontierGoal | None, requesting_robot: str
    ) -> int:
        """Estimate unknown coverage gained from a candidate, excluding branch A."""
        if candidate_goal is None or self.shared_map is None:
            return 0

        width = self.shared_map.info.width
        height = self.shared_map.info.height
        resolution = self.shared_map.info.resolution
        origin = self.shared_map.info.origin
        q = origin.orientation
        yaw = atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z),
        )
        cos_yaw = cos(yaw)
        sin_yaw = sin(yaw)

        def world_to_cell(point):
            dx = point[0] - origin.position.x
            dy = point[1] - origin.position.y
            grid_x = cos_yaw * dx + sin_yaw * dy
            grid_y = -sin_yaw * dx + cos_yaw * dy
            return int(grid_x / resolution), int(grid_y / resolution)

        candidate_cell = world_to_cell(candidate_goal.position)
        candidate_visible = self.frontier_detector.visible_unknown_cells(
            self.shared_map, candidate_cell, self.sensor_range_m
        )

        branch_a_visible = set()
        branch_a_id = self.task_allocator.reservations.get(requesting_robot)
        if branch_a_id is not None:
            branch_a = next(
                (
                    goal for goal in self.frontier_goals
                    if goal.frontier_id == branch_a_id
                ),
                None,
            )
            if branch_a is not None:
                branch_a_cell = world_to_cell(branch_a.position)
                branch_a_visible = self.frontier_detector.visible_unknown_cells(
                    self.shared_map, branch_a_cell, self.sensor_range_m
                )

        return len(candidate_visible - branch_a_visible)

    def estimate_candidate_routes(self, robot_ids: list[str], goals: list[FrontierGoal]) -> dict[tuple[str, str], RouteEstimate]:
        """Build the route table used for closest-frontier assignment and help."""

        if self.shared_map is None:
            return {}

        # Find the current poses of the robots.
        robot_poses = {}
        for robot_id in robot_ids:
            robot_pose = self.lookup_robot_pose(robot_id)
            if robot_pose is not None:
                robot_poses[robot_id] = robot_pose

        # Store the estimated routes for each robot and frontier.
        robot_goal_routes = {}

        for robot_id, robot_pose in robot_poses.items():
            for goal in goals:
                route = estimate_route(
                    self.shared_map,
                    robot_pose,
                    goal,
                    self.nominal_speed_mps,
                    robot_radius_m=self.robot_radius_m,
                )
                if route is not None:
                    robot_goal_routes[(robot_id, goal.frontier_id)] = route

        for key in list(self.route_estimates):
            if key[0] in robot_ids:
                del self.route_estimates[key]
        self.route_estimates.update(robot_goal_routes)

        return robot_goal_routes

    def evaluate_help_request(self, requesting_robot: str, offered_goal: FrontierGoal) -> None:
        """Evaluate branch B for the peer and commit an accepted reservation change."""
        if self.shared_map is None:
            return

        # Find robot B and A
        robotB = next((robot_id for robot_id in self.active_robots if robot_id != requesting_robot),None)
        if robotB is None:
            return

        #Estimate B's route and coverage gain for the peer.
        robotB_pose = self.lookup_robot_pose(robotB)
        robotB_route_estimate = estimate_route(
            self.shared_map,
            robotB_pose,
            offered_goal,
            self.nominal_speed_mps,
            robot_radius_m=self.robot_radius_m,
        ) if robotB_pose is not None else None

        #Exclude cells visible from the requesting robot's reserved branch A.
        current_goalB = self.active_goals.get(robotB)

        # Calculate marginal coverage gain after excluding branch A's coverage.
        offered_gain_cells = self.calculate_marginal_gain(
            offered_goal, requesting_robot
        )
        current_routeB = self.route_estimates.get((robotB, current_goalB)) if current_goalB is not None else None
        current_goal = next(
            (
                goal for goal in self.frontier_goals
                if goal.frontier_id == current_goalB
            ),
            None,
        )
        current_gain_cells = (
            self.calculate_marginal_gain(current_goal, requesting_robot)
            if current_goal is not None
            else 0
        )

        # Check whether robot B should accept the offered frontier.
        should_accept = self.task_allocator.should_accept_help(
            offered_route=robotB_route_estimate,
            offered_gain_cells=offered_gain_cells,
            current_route=current_routeB,
            current_gain_cells=current_gain_cells
        )

        # Compare against the peer's current goal and replace it only after commit.
        if should_accept:
            reservation_switched = self.task_allocator.switch_reservation(robotB, offered_goal)
            if reservation_switched:
                self.active_goals[robotB] = offered_goal.frontier_id
                shared_pose = PoseStamped()
                shared_pose.header.frame_id = self.shared_frame
                shared_pose.header.stamp = self.get_clock().now().to_msg()
                shared_pose.pose.position.x = offered_goal.position[0]
                shared_pose.pose.position.y = offered_goal.position[1]
                shared_pose.pose.orientation.w = 1.0
                self.publish_goal(robotB, offered_goal.frontier_id, shared_pose)

    def return_to_start(self) -> None:
        """Send each active robot to its own measured starting pose."""

        #Track return goals separately and finish when all active robots are home.
        for robot_id in self.active_robots:
            starting_pose = self.starting_poses.get(robot_id)
            if starting_pose is None:
                continue
            if robot_id in self.return_goals:
                continue
            return_pose = PoseStamped()
            return_pose.header = starting_pose.header
            return_pose.header.stamp = self.get_clock().now().to_msg()
            return_pose.pose = starting_pose.pose
            self.return_goals.add(robot_id)
            self.blocked_return_goals.discard(robot_id)
            self.publish_goal(robot_id, f'return_{robot_id}', return_pose)

    def coordination_loop(self) -> None:
        """Run one serialized update of the exploration policy."""
        # Wait for the fused grid and shared-frame poses, then refresh frontiers.
        if self.shared_map is None:
            return  # Wait for the fused occupancy grid

        # Find the current poses of the robots.
        for robot_id in self.active_robots:
            pose = self.lookup_robot_pose(robot_id)
            if pose is not None:
                self.poses[robot_id] = pose

        # Refresh frontier detection.
        frontiers = self.frontier_detector.detect_frontiers(self.shared_map)
        groups = self.frontier_detector.group_frontiers(frontiers)
        representatives = self.frontier_detector.calculate_centers(groups)
        detected_goals = []
        for x, y in representatives:
            world_x, world_y = self.frontier_detector.grid_to_world(
                self.shared_map, x, y
            )
            detected_goals.append((world_x, world_y))
        self.update_frontiers(detected_goals)

        # Release mapped or blocked goals and estimate route costs for available goals.
        valid_frontier_ids = {goal.frontier_id for goal in self.frontier_goals}
        for robot_id, frontier_id in list(self.active_goals.items()):
            if frontier_id is not None and frontier_id not in valid_frontier_ids:
                self.task_allocator.release_reservation(robot_id, frontier_id)
                self.active_goals[robot_id] = None
                self.goal_correlations.pop(robot_id, None)

        # Assign nearest reachable frontiers and evaluate help offers when enabled.
        available_robots = [
            robot_id for robot_id in self.active_robots
            if self.active_goals.get(robot_id) is None
        ]

        robot_goal_routes = self.estimate_candidate_routes(available_robots, self.frontier_goals)

        assigned_goals = self.task_allocator.assign_targets(
            available_robots, self.frontier_goals, robot_goal_routes
        )

        for robot_id, goal in assigned_goals.items():
            self.active_goals[robot_id] = goal.frontier_id
            shared_pose = PoseStamped()
            shared_pose.header.frame_id = self.shared_map.header.frame_id or self.shared_frame
            shared_pose.header.stamp = self.get_clock().now().to_msg()
            shared_pose.pose.position.x = goal.position[0]
            shared_pose.pose.position.y = goal.position[1]
            shared_pose.pose.orientation.w = 1.0
            self.publish_goal(robot_id, goal.frontier_id, shared_pose)

        if self.help_enabled:
            for requesting_robot in sorted(self.active_robots):
                if self.task_allocator.reservations.get(requesting_robot) is None:
                    continue
                marginal_gain = {
                    goal.frontier_id: self.calculate_marginal_gain(
                        goal, requesting_robot
                    )
                    for goal in self.frontier_goals
                }
                offered_goal = self.task_allocator.propose_help(
                    requesting_robot,
                    self.frontier_goals,
                    marginal_gain,
                )
                if offered_goal is not None:
                    self.evaluate_help_request(requesting_robot, offered_goal)

        # Record maps, trajectories and fixed-target experiment measurements.
        if self.metrics is not None:
            for robot_id, pose in self.poses.items():
                if pose is not None:
                    self.metrics.record_pose(robot_id, pose)

            known_traversable = sum(
                1 for value in self.shared_map.data
                if 0 <= value < 50
            )
            known_nonoccupied = sum(
                1 for value in self.shared_map.data
                if value != -1
            )
            coverage = self.metrics.calculate_coverage(
                known_traversable,
                known_traversable + known_nonoccupied - known_traversable,
            )
            self.metrics.record_coverage(coverage)

        reachable_frontier_exists = bool(robot_goal_routes)

        # Return home when no reachable frontier or active exploration goal remains.
        no_active_goals = all(
            self.active_goals.get(robot_id) is None
            for robot_id in self.active_robots
        )
        if no_active_goals and not reachable_frontier_exists:
            self.return_to_start()

        for robot_id in list(self.blocked_return_goals):
            starting_pose = self.starting_poses.get(robot_id)
            if starting_pose is not None:
                retry_pose = PoseStamped()
                retry_pose.header = starting_pose.header
                retry_pose.header.stamp = self.get_clock().now().to_msg()
                retry_pose.pose = starting_pose.pose
                self.blocked_return_goals.discard(robot_id)
                self.return_goals.add(robot_id)
                self.publish_goal(robot_id, f'return_{robot_id}', retry_pose)

    def update_frontiers(self, detected_positions: list[tuple[float, float]]) -> None:
        """Create stable frontier IDs and track them across map updates."""
        resolution = self.shared_map.info.resolution
        identity_radius = max(resolution * 2.0, 0.20)
        used_ids = set()
        updated = []

        for position in detected_positions:
            matching_id = None
            matching_distance = identity_radius
            for frontier_id, previous_position in self.previous_frontiers.items():
                if frontier_id in used_ids:
                    continue
                dx = position[0] - previous_position[0]
                dy = position[1] - previous_position[1]
                distance = (dx * dx + dy * dy) ** 0.5
                if distance < matching_distance:
                    matching_id = frontier_id
                    matching_distance = distance

            if matching_id is None:
                self.frontier_id_counter += 1
                matching_id = f'frontier_{self.frontier_id_counter}'

            used_ids.add(matching_id)
            updated.append(FrontierGoal(matching_id, position))

        self.frontier_goals = updated
        self.previous_frontiers = {
            goal.frontier_id: goal.position for goal in updated
        }

def main(args=None):
    rclpy.init(args=args)
    node = ExplorationCoordinator()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
