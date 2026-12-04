"""Identify unexplored boundaries in an occupancy grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple
from collections import deque
from math import atan2, ceil, cos, hypot, sin

if TYPE_CHECKING:
    from nav_msgs.msg import OccupancyGrid


Frontier = Tuple[int, int]


class FrontierDetector:
    def __init__(self):
        self.unknown_value = -1 
        self.free_threshold = 0
   
    def is_unknown(self, value: int) -> bool:
        """Check whether a grid cell is unexplored."""
        if (value == self.unknown_value):
            return True 
        return False

    def is_free(self, value: int) -> bool:
        """Check whether a grid cell is traversable."""
        if (value <= self.free_threshold and value > -1):
            return True
        return False

    def get_neighbors(
        self, x: int, y: int, width: int, height: int
    ) -> List[Frontier]:
        """Return neighboring grid coordinates."""
        potential_neighbors = []
        potential_neighbors.append((x + 1, y))
        potential_neighbors.append((x, y + 1))
        potential_neighbors.append((x - 1, y))
        potential_neighbors.append((x, y - 1))
        neighbors = []
        for nx, ny in potential_neighbors:
            if 0 <= nx < width and 0 <= ny < height:
                neighbors.append((nx, ny))
        return neighbors

    def is_frontier(
        self, grid: OccupancyGrid, x: int, y: int
    ) -> bool:
        """Check whether a free cell borders an unknown cell."""
        width = grid.info.width
        height = grid.info.height
        cur_cell = grid.data[y * width + x]
        if not self.is_free(cur_cell):
            return False

        for nx, ny in self.get_neighbors(x, y, width, height):
            neighbor_value = grid.data[ny * width + nx]
            if self.is_unknown(neighbor_value):
                return True
        return False

    def detect_frontiers(
        self, grid: OccupancyGrid
    ) -> List[Frontier]:
        """Identify all frontier cells in the occupancy grid."""
        frontiers = []
        for y in range(grid.info.height):
            for x in range(grid.info.width):
                if self.is_frontier(grid, x, y):
                    frontiers.append((x, y))
        return frontiers
    

    def group_frontiers(
        self, frontiers: List[Frontier]
    ) -> List[List[Frontier]]:
        """Group neighboring frontier cells into regions."""
        unvisited_cells = set(frontiers)
        groups = []
        while unvisited_cells:
            # Start a new group with a cell that isnt grouped yet
            start = unvisited_cells.pop()
            group = []
            queue = deque([start])
            while queue:
                x, y = queue.popleft()
                group.append((x, y))
                # Go through cells that share an edge and add them to group
                neighbors = ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1))
                for neighbor in neighbors:
                    if neighbor in unvisited_cells:
                        # Indicate when a cell has been added to a group
                        unvisited_cells.remove(neighbor)
                        queue.append(neighbor)
            groups.append(group)
        return groups

    def calculate_centers(
        self, groups: List[List[Frontier]]
    ) -> List[Frontier]:
        """Calculate representative coordinates for each frontier."""
        centers = []
        for group in groups:
            if not group:
                continue

            avg_x = sum(x for x, _ in group) / len(group)
            avg_y = sum(y for _, y in group) / len(group)

            # Choose a group member so the goal stays on a free cell
            chosen = min(group, key=lambda cell: (cell[0] - avg_x) ** 2 + (cell[1] - avg_y) ** 2,)
            centers.append(chosen)
        return centers

    def grid_to_world(
        self, grid: OccupancyGrid, x: int, y: int
    ) -> Tuple[float, float]:
        """Return the cell center in meters in the map frame."""
        resolution = grid.info.resolution
        origin = grid.info.origin
        local_x = (x + 0.5) * resolution
        local_y = (y + 0.5) * resolution

        orientation = origin.orientation
        yaw = atan2(2.0 * (orientation.w * orientation.z + orientation.x * orientation.y), 1.0 - 2.0 * (orientation.y ** 2 + orientation.z ** 2),)
        return (origin.position.x + local_x * cos(yaw) - local_y * sin(yaw), origin.position.y + local_x * sin(yaw) + local_y * cos(yaw),)


    def visible_unknown_cells(
        self, grid: OccupancyGrid, viewpoint: Frontier, sensor_range_m: float
    ) -> set[Frontier]:
        """Estimate the unknown cells visible from a candidate frontier."""
        width = grid.info.width
        height = grid.info.height
        resolution = grid.info.resolution
        start_x, start_y = viewpoint
        if (
            resolution <= 0
            or sensor_range_m <= 0
            or not 0 <= start_x < width
            or not 0 <= start_y < height
            or not self.is_free(grid.data[start_y * width + start_x])
        ):
            return set()

        radius = ceil(min(sensor_range_m / resolution, max(width, height)))
        visible = set()
        for y in range(max(0, start_y - radius), min(height, start_y + radius + 1)):
            for x in range(max(0, start_x - radius), min(width, start_x + radius + 1)):
                if not self.is_unknown(grid.data[y * width + x]):
                    continue
                if hypot(x - start_x, y - start_y) * resolution > sensor_range_m:
                    continue
                if self._ray_is_clear(grid, viewpoint, (x, y)):
                    visible.add((x, y))
        return visible

    def _ray_is_clear(
        self, grid: OccupancyGrid, start: Frontier, target: Frontier
    ) -> bool:
        """Check the cells crossed by a ray between two cell centers."""
        x, y = start
        target_x, target_y = target
        dx = abs(target_x - x)
        dy = abs(target_y - y)
        step_x = 1 if target_x > x else -1
        step_y = 1 if target_y > y else -1
        width = grid.info.width

        crossed_x = crossed_y = 0
        while (x, y) != target:
            next_x = (2 * crossed_x + 1) * dy
            next_y = (2 * crossed_y + 1) * dx
            if next_x <= next_y:
                x += step_x
                crossed_x += 1
            if next_y <= next_x:
                y += step_y
                crossed_y += 1

            value = grid.data[y * width + x]
            if not self.is_unknown(value) and not self.is_free(value):
                return False
        return True


def main(args=None):
    """Publish representative frontier poses for each shared map."""
    import rclpy
    from geometry_msgs.msg import Pose, PoseArray
    from nav_msgs.msg import OccupancyGrid

    rclpy.init(args=args)
    node = rclpy.create_node("frontier_detector")
    detector = FrontierDetector()
    publisher = node.create_publisher(PoseArray, "/frontier_goals", 10)

    def publish_frontiers(grid: OccupancyGrid) -> None:
        targets = PoseArray()
        # Keep the shared map coordinate frame 
        targets.header = grid.header
        frontiers = detector.detect_frontiers(grid)
        groups = detector.group_frontiers(frontiers)
        # Convert one cell per group into a pose in the map frame
        for x, y in detector.calculate_centers(groups):
            pose = Pose()
            pose.position.x, pose.position.y = detector.grid_to_world(grid, x, y)
            pose.orientation.w = 1.0
            targets.poses.append(pose)
        # Publish empty results so subscribers know the old goals are gone
        publisher.publish(targets)

    node.create_subscription(OccupancyGrid, "/shared_map", publish_frontiers, 10)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
