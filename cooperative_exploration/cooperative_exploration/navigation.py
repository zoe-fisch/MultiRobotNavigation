"""Robot-local navigation from an assigned goal to controller waypoints."""

import json
from heapq import heappop, heappush
from time import monotonic
from math import atan2, ceil, cos, floor, hypot, sin

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

from .communication import GoalStatus


def footprint_check(grid, robot_radius_m):
    """Build a check for clearance around a cell center."""
    # Compare the radius to the nearest edge of each neighboring cell
    info = grid.info
    resolution = info.resolution
    offsets = []
    if robot_radius_m > 0:
        radius_cells = ceil(robot_radius_m / resolution + 0.5)
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                gap_x = max(abs(dx) - 0.5, 0) * resolution
                gap_y = max(abs(dy) - 0.5, 0) * resolution
                if hypot(gap_x, gap_y) <= robot_radius_m:
                    offsets.append((dx, dy))

    def has_clearance(cell):
        # Treat unknown cells and space outside the map as blocked
        for dx, dy in offsets:
            x = cell[0] + dx
            y = cell[1] + dy
            if not (0 <= x < info.width and 0 <= y < info.height):
                return False
            if not 0 <= grid.data[y * info.width + x] < 50:
                return False
        return True

    return has_clearance


def _bresenham_line_of_sight_check(start, target, is_free):
    """Check whether every cell crossed between two cell centers is free."""
    x, y = start
    target_x, target_y = target
    dx = abs(target_x - x)
    dy = abs(target_y - y)
    step_x = 1 if target_x > x else -1
    step_y = 1 if target_y > y else -1

    crossed_x = crossed_y = 0
    while (x, y) != target:
        next_x = (2 * crossed_x + 1) * dy
        next_y = (2 * crossed_y + 1) * dx
        if next_x < next_y:
            x += step_x
            crossed_x += 1
        elif next_y < next_x:
            y += step_y
            crossed_y += 1
        else:
            # Check both adjacent cells when crossing a grid corner.
            if not is_free((x + step_x, y)) or not is_free((x, y + step_y)):
                return False
            x += step_x
            y += step_y
            crossed_x += 1
            crossed_y += 1

        if not is_free((x, y)):
            return False

    return True


def _string_pull(route, is_free):
    """Shorten a grid path by skipping intermediate cells with clear line of sight."""
    if len(route) <= 2:
        return route

    res = [route[0]]
    anchor = 0
    while anchor < len(route) - 1:
        next_index = anchor + 1
        for candidate in range(len(route) - 1, anchor + 1, -1):
            if _bresenham_line_of_sight_check(route[anchor], route[candidate], is_free):
                next_index = candidate
                break
        res.append(route[next_index])
        anchor = next_index

    return res


def _find_cells(grid, start, target, *, has_clearance=None):
    """Find a string-pulled A* route through known free cells."""
    width = grid.info.width
    height = grid.info.height

    def is_free(cell):
        x, y = cell
        if not (0 <= x < width and 0 <= y < height):
            return False
        if not 0 <= grid.data[y * width + x] < 50:
            return False
        return has_clearance is None or has_clearance(cell)

    if not is_free(start) or not is_free(target):
        return []

    frontier = [(0, 0, start)]
    costs = {start: 0}
    parents = {start: None}

    while frontier:
        _, cost, cell = heappop(frontier)
        if cost != costs[cell]:
            continue
        if cell == target:
            route = []
            while cell is not None:
                route.append(cell)
                cell = parents[cell]
            return _string_pull(route[::-1], is_free)

        x, y = cell
        for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            next_cost = cost + 1
            if not is_free(neighbor) or next_cost >= costs.get(neighbor, float('inf')):
                continue
            costs[neighbor] = next_cost
            parents[neighbor] = cell
            distance_left = abs(neighbor[0] - target[0]) + abs(neighbor[1] - target[1])
            heappush(frontier, (next_cost + distance_left, next_cost, neighbor))

    return []


class RobotNavigation(Node):
    def __init__(self):
        super().__init__('navigation')

        namespace = self.get_namespace().strip('/')
        self.robot_id = self.declare_parameter('robot_id', namespace.split('/')[-1]).value
        base_frame = f'{namespace}/base_link' if namespace else 'base_link'
        self.base_frame = self.declare_parameter('base_frame', base_frame).value
        self.robot_radius_m = self.declare_parameter('robot_radius_m', 0.10).value
        self.progress_timeout = self.declare_parameter('progress_timeout', 0.0).value
        self.last_progress = None
        self.goal_tolerance = self.declare_parameter('goal_tolerance', 0.10).value

        self.grid = None
        self.active_goal = None
        self.active_goal_id = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # Match the latched OccupancyGrid publisher in ROB330's SLAM node.
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_subscription = self.create_subscription(
            OccupancyGrid, 'map', self.receive_map, map_qos
        )
        self.goal_subscription = self.create_subscription(
            PoseStamped, 'goal_pose', self.receive_goal, 10
        )
        self.cancel_subscription = self.create_subscription(
            Empty, 'cancel_goal', self.cancel_goal, 10
        )
        self.path_publisher = self.create_publisher(Path, 'waypoints', 10)
        self.status_publisher = self.create_publisher(String, 'goal_status', 10)
        self.progress_timer = self.create_timer(0.1, self.check_progress)

    def receive_map(self, msg: OccupancyGrid) -> None:
        """Cache a valid local planning map."""
        info = msg.info
        if (
            msg.header.frame_id and info.resolution > 0
            and info.width > 0 and info.height > 0
            and len(msg.data) == info.width * info.height
        ):
            self.grid = msg

    def receive_goal(self, msg: PoseStamped) -> None:
        """Replace the active plan and correlate the outcome with the goal stamp."""
        stamp = msg.header.stamp
        goal_id = f'{stamp.sec}.{stamp.nanosec:09d}'

        if goal_id == self.active_goal_id:
            return
        if self.active_goal_id is not None:
            self.finish_goal(GoalStatus.CANCELED)

        path = self.plan_waypoints(msg)
        if not path.poses:
            self.publish_goal_status(goal_id, GoalStatus.BLOCKED)
            return

        self.active_goal = msg
        self.active_goal_id = goal_id
        self.last_progress = None
        self.path_publisher.publish(path)

    def cancel_goal(self, _message: Empty) -> None:
        if self.active_goal is not None:
            self.finish_goal(GoalStatus.CANCELED)

    def lookup_position(self, frame_id: str):
        """Look up the robot base position in the requested frame."""
        try:
            transform = self.tf_buffer.lookup_transform(frame_id, self.base_frame, Time())
        except TransformException:
            return None
        return transform.transform.translation

    def plan_waypoints(self, goal: PoseStamped) -> Path:
        """Plan a path in the local grid frame, or return an empty path."""
        path = Path()
        path.header = goal.header
        grid = self.grid
        if grid is None or goal.header.frame_id != grid.header.frame_id:
            return path

        start = self.lookup_position(grid.header.frame_id)
        if start is None:
            return path

        resolution = grid.info.resolution
        origin = grid.info.origin.position
        q = grid.info.origin.orientation
        yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        c, s = cos(yaw), sin(yaw)

        def to_cell(position):
            dx, dy = position.x - origin.x, position.y - origin.y
            return floor((c * dx + s * dy) / resolution), floor((-s * dx + c * dy) / resolution)

        if not 0 <= self.robot_radius_m < min(grid.info.width, grid.info.height) * resolution / 2:
            return path

        route = _find_cells(grid, to_cell(start), to_cell(goal.pose.position),
                            has_clearance=footprint_check(grid, self.robot_radius_m))
        if not route:
            return path

        # Convert the string-pulled cell centers into waypoints in the grid frame.
        for col, row in route:
            waypoint = PoseStamped()
            waypoint.header = path.header
            x = (col + 0.5) * resolution
            y = (row + 0.5) * resolution
            waypoint.pose.position.x = origin.x + c * x - s * y
            waypoint.pose.position.y = origin.y + s * x + c * y
            waypoint.pose.position.z = origin.z
            waypoint.pose.orientation.w = 1.0
            path.poses.append(waypoint)
        path.poses.append(goal)
        return path

    def check_progress(self) -> None:
        """Report completion when the robot is within the goal tolerance."""
        if self.active_goal is None:
            return
        position = self.lookup_position(self.active_goal.header.frame_id)
        if position is None:
            return
        target = self.active_goal.pose.position
        if hypot(target.x - position.x, target.y - position.y) <= self.goal_tolerance:
            self.finish_goal(GoalStatus.REACHED)
            return
        if self.progress_timeout > 0:
            now = monotonic()
            if self.last_progress is None or hypot(
                position.x - self.last_progress[0], position.y - self.last_progress[1]
            ) >= 0.025:
                self.last_progress = (position.x, position.y, now)
            elif now - self.last_progress[2] >= self.progress_timeout:
                self.finish_goal(GoalStatus.BLOCKED)

    def finish_goal(self, status: GoalStatus) -> None:
        """Clear the controller path and report the active goal's final status."""
        path = Path()
        path.header = self.active_goal.header
        self.path_publisher.publish(path)
        self.publish_goal_status(self.active_goal_id, status)
        self.active_goal = None
        self.active_goal_id = None

    def publish_goal_status(self, goal_id: str, status: GoalStatus) -> None:
        """Report the outcome to the coordinator with its goal correlation ID."""
        msg = String()
        msg.data = json.dumps({
            'robot_id': self.robot_id,
            'goal_id': goal_id,
            'status': status.value,
        })
        self.status_publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RobotNavigation()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
