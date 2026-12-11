"""Estimate travel cost for potentially other froniter, and whether it can be reached."""

from __future__ import annotations

from collections import deque
from math import atan2, cos, floor, hypot, isfinite, sin

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid

from .navigation import _find_cells, footprint_check
from .task_allocator import FrontierGoal, RouteEstimate


def estimate_route(grid: OccupancyGrid, robot_pose: PoseStamped, goal: FrontierGoal, nominal_speed_mps: float, *, robot_radius_m: float = 0.0) -> RouteEstimate | None:
    return estimate_routes(grid, robot_pose, [goal], nominal_speed_mps, robot_radius_m=robot_radius_m).get(goal.frontier_id)


def estimate_routes(grid: OccupancyGrid, robot_pose: PoseStamped, goals: list[FrontierGoal], nominal_speed_mps: float, *, robot_radius_m: float = 0.0) -> dict[str, RouteEstimate]:
    """Estimate routes to all candidate goals from one robot pose."""
    info = grid.info
    resolution = info.resolution
    if (
        not goals or not isfinite(resolution) or resolution <= 0
        or info.width <= 0 or info.height <= 0
        or len(grid.data) != info.width * info.height
        or robot_pose.header.frame_id != grid.header.frame_id
        or not isfinite(nominal_speed_mps) or nominal_speed_mps <= 0
        or not isfinite(robot_radius_m) or robot_radius_m < 0
        or robot_radius_m >= min(info.width, info.height) * resolution / 2
    ):
        return {}

    # Undo the grid origin's translation and rotation before indexing cells
    origin = info.origin.position
    q = info.origin.orientation
    yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    cos_yaw = cos(yaw)
    sin_yaw = sin(yaw)

    def to_grid(x, y):
        dx = x - origin.x
        dy = y - origin.y
        return cos_yaw * dx + sin_yaw * dy, -sin_yaw * dx + cos_yaw * dy

    position = robot_pose.pose.position
    start_x, start_y = to_grid(position.x, position.y)
    if not all(map(isfinite, (start_x, start_y))):
        return {}

    start = floor(start_x / resolution), floor(start_y / resolution)
    has_clearance = footprint_check(grid, robot_radius_m)

    def traversable(cell):
        x, y = cell
        return (0 <= x < info.width and 0 <= y < info.height
                and 0 <= grid.data[y * info.width + x] < 50 and has_clearance(cell))

    if not traversable(start):
        return {}

    targets = {}
    for goal in goals:
        x, y = to_grid(*goal.position)
        if not isfinite(x) or not isfinite(y):
            continue
        cell = floor(x / resolution), floor(y / resolution)
        if traversable(cell):
            targets.setdefault(cell, []).append((goal.frontier_id, x, y))

    def center_distance(x, y, cell):
        return hypot(x - (cell[0] + 0.5) * resolution, y - (cell[1] + 0.5) * resolution)

    start_offset = center_distance(start_x, start_y, start)
    routes = {}
    if len(targets) == 1:
        # Keep the directed A* search for a single destination
        target = next(iter(targets))
        route = _find_cells(grid, start, target, has_clearance=has_clearance)
        route_cells = sum(
            hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(route, route[1:])
        )
        reached = [(target, route_cells)] if route else []
    else:
        # Equal-cost grid steps let one breadth-first search serve every destination
        reached = []
        remaining = set(targets)
        visited = {start}
        queue = deque([(start, 0)])
        while queue and remaining:
            cell, distance = queue.popleft()
            if cell in remaining:
                remaining.remove(cell)
                reached.append((cell, distance))
            x, y = cell
            for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    if traversable(neighbor):
                        queue.append((neighbor, distance + 1))

    for cell, steps in reached:
        for identifier, x, y in targets[cell]:
            if cell == start:
                length = hypot(x - start_x, y - start_y)
            else:
                length = steps * resolution + start_offset + center_distance(x, y, cell)
            routes[identifier] = RouteEstimate(length_m=length, travel_time_s=length / nominal_speed_mps)
    return routes
