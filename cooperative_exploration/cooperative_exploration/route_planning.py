"""Estimate travel cost for potentially other froniter, and whether it can be reached."""

from __future__ import annotations

from math import atan2, ceil, cos, floor, hypot, isfinite, sin

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid

from .navigation import _find_cells
from .task_allocator import FrontierGoal, RouteEstimate


def estimate_route(grid: OccupancyGrid, robot_pose: PoseStamped, goal: FrontierGoal, nominal_speed_mps: float, *, robot_radius_m: float = 0.0) -> RouteEstimate | None:
    """Estimate route length and travel time through known free cells."""
    info = grid.info
    resolution = info.resolution
    if (
        not isfinite(resolution) or resolution <= 0
        or info.width <= 0 or info.height <= 0
        or len(grid.data) != info.width * info.height
        or robot_pose.header.frame_id != grid.header.frame_id
        or not isfinite(nominal_speed_mps) or nominal_speed_mps <= 0
        or not isfinite(robot_radius_m) or robot_radius_m < 0
    ):
        return None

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
    goal_x, goal_y = to_grid(*goal.position)
    if not all(map(isfinite, (start_x, start_y, goal_x, goal_y))):
        return None

    start_cell = floor(start_x / resolution), floor(start_y / resolution)
    goal_cell = floor(goal_x / resolution), floor(goal_y / resolution)

    # Compare the radius to the nearest edge of each neighboring cell
    offsets = []
    if robot_radius_m > 0:
        if robot_radius_m >= min(info.width, info.height) * resolution / 2:
            return None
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

    route = _find_cells(grid, start_cell, goal_cell, has_clearance=has_clearance)
    if not route:
        return None

    if start_cell == goal_cell:
        # Within one cell, measure directly between the two positions
        length_m = hypot(goal_x - start_x, goal_y - start_y)
    else:
        # Count the grid steps, then add the distance from each endpoint to its cell center
        length_m = (len(route) - 1) * resolution
        length_m += hypot(start_x - (start_cell[0] + 0.5) * resolution, start_y - (start_cell[1] + 0.5) * resolution)
        length_m += hypot(goal_x - (goal_cell[0] + 0.5) * resolution, goal_y - (goal_cell[1] + 0.5) * resolution)

    return RouteEstimate(length_m=length_m, travel_time_s=length_m / nominal_speed_mps)
