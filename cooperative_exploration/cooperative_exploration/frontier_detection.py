"""Identify unexplored boundaries in an occupancy grid."""

from typing import List, Tuple
from collections import deque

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
        # TODO: Select a representative free cell from each group.
        pass

    def grid_to_world(
        self, grid: OccupancyGrid, x: int, y: int
    ) -> Tuple[float, float]:
        """Convert grid coordinates into world coordinates."""
        # TODO: Apply resolution and the full map origin pose to the cell center.
        pass


    def visible_unknown_cells(
        self, grid: OccupancyGrid, viewpoint: Frontier, sensor_range_m: float
    ) -> set[Frontier]:
        """Estimate the unknown cells visible from a candidate frontier."""
        # TODO: Ray-cast within LiDAR range and stop at occupied cells.
        # TODO: Deduplicate visible cells for marginal coverage comparisons.
        pass


def main(args=None):
    """Optional ROS 2 node entry point for frontier detection."""
    # TODO: Create a node subscribing to the shared occupancy grid.
    # TODO: Publish detected exploration targets.
    raise NotImplementedError
