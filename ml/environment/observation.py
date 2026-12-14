
"""Define the observation structure for learned exploration."""

from typing import Dict, List, Tuple


class ExplorationObservation:
    def __init__(self, grid: List, robot_poses: Dict,
                 exploration_targets: List, assigned_frontiers: Dict,
                 help_request: Dict):
        """Initialize the observation."""

        # Store the occupancy grid.
        self.grid = grid

        #Store robot positions.
        self.robot_poses = robot_poses

        # Store available exploration targets.
        self.exploration_targets = exploration_targets

        # Store current frontier assignments.
        self.assigned_frontiers = assigned_frontiers

        #Store help-request information.
        self.help_request = help_request

    def get_state(self) -> Dict:
        """Return the complete observation state."""

        # Combine observation components into a dictionary.
        observation = {
            "grid": self.grid,
            "robot_poses": self.robot_poses,
            "exploration_targets": self.exploration_targets,
            "assigned_frontiers": self.assigned_frontiers,
            "help_request": self.help_request
        }

        return observation
