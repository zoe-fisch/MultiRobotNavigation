"""Define the offline environment contract for learned exploration."""

from typing import Dict, List, Optional, Tuple

from collections import deque # queue is used to check if wall blocks frontier
from copy import deepcopy # codesn't modify make copy for learning


class CooperativeExplorationEnv:
    def __init__(self, config: Dict):
        """Initialize the exploration environment."""
        # Store environment configuration.
        self.environment = config
        
        # Initialize robot states, map, and round data.
        self.robot_states = {}
        self.map = None
        self.exploration_targets = []
        self.assigned_frontiers = {}
        self.data = []
        self.help_request = {}
        self.explored = 0.0
        self.travel_cost = 0.0
        self.previous_explored = 0.0
        self.coverage_target = config.get("coverage_target", 0.95)
        self.travel_cost_threshold = config.get("travel_cost_threshold", 10)
        self.max_steps = config.get("max_steps", 100) # max number of decisions
        self.step_count = 0
        self.total_targets = 0 # used to calculate exploration coverage

    def reset(self, scenario: Optional[Dict] = None, seed: Optional[int] = None) -> Dict:
        """Reset the environment and return the initial observation."""
        # Reset the map and robot positions.
        scenario = scenario if scenario is not None else self.environment
        self.map = deepcopy(scenario["map"])
        self.robot_states = {}
        # Store every grid position as a tuple so the state can be hashable later.
        for robot_id, position in deepcopy(scenario["robot_poses"]).items():
            self.robot_states[robot_id] = tuple(position)
        #Initialize assigned areas and targets.
        self.exploration_targets = []
        for target in deepcopy(scenario["exploration_targets"]):
            self.exploration_targets.append(tuple(target))
        self.total_targets = len(self.exploration_targets)
        self.assigned_frontiers = {}
        self.data = []
        #reset exploration
        self.explored = 0.0
        self.travel_cost = 0.0
        self.previous_explored = 0.0
        self.help_request = {}
        self.step_count = 0
        #Return the initial observation.
        return self.get_observation()

    def is_free(self, frontier_id: Tuple[int, int]) -> bool:
        """Check whether a grid coordinate is open for exploration."""
        # Check that the map is available.
        if self.map is None:
            return False
        # Check that the grid coordinate is inside the map.
        x, y = frontier_id
        if y < 0 or y >= len(self.map) or x < 0 or x >= len(self.map[y]):
            return False
        # The offline YAML uses 0 for free cells and 1 for obstacles.
        return self.map[y][x] == 0

    def is_reachable(self, robot_id: str, frontier_id: Tuple[int, int]) -> bool:
        """Check whether a robot can reach a frontier."""
        # Check that the robot and frontier exist.
        if robot_id not in self.robot_states:
            return False
        if frontier_id not in self.exploration_targets:
            return False
        # Do not assign an obstacle or a robot which starts inside an obstacle.
        if not self.is_free(frontier_id) or not self.is_free(self.robot_states[robot_id]):
            return False
        # Find a four-connected path so the robot cannot travel through walls.
        visited = {self.robot_states[robot_id]}
        queue = deque([self.robot_states[robot_id]])
        while queue:
            x, y = queue.popleft()
            if (x, y) == frontier_id:
                return True
            # Check the free cells that share an edge with the current cell.
            for next_cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if next_cell not in visited and self.is_free(next_cell):
                    visited.add(next_cell)
                    queue.append(next_cell)
        return False

    def get_observation(self) -> Dict:
        """Build the observation used by the learned policy."""
        #Include occupancy grid, robot poses, frontiers,
        grid = deepcopy(self.map) # dont give policy direct access to environment map
        robot_poses = deepcopy(self.robot_states) # current robot coordinate
        targets = list(self.exploration_targets) # targets still unexplored
        frontiers = self.assigned_frontiers.copy() # current robot assignment
        # current reservations, and optional help-request state.
        help_request = self.help_request.copy()
        return {"grid": grid, "robot_poses": robot_poses,
                "assigned_frontiers": frontiers, "exploration_targets": targets,
                "help_request": help_request}

    def get_valid_actions(self) -> List:
        """Return the frontier choices currently available to the policy."""
        targets = self.exploration_targets
        #Include reachable and unreserved frontier candidates.
        frontiers = self.assigned_frontiers.values()
        unreserved = [target for target in targets if target not in frontiers]
        valid_motions = []
        # Go in sorted order so equal Q-values make the same choice every time.
        for robot_id in sorted(self.robot_states):
            for frontier_id in sorted(unreserved):
                if self.is_reachable(robot_id, frontier_id):
                    valid_motions.append((robot_id, tuple(frontier_id)))
        # Include an abstention action when no reachable target remains.
        if not valid_motions:
            valid_motions.append(-1)
        return valid_motions

    def step(self, action: Tuple[str, Tuple[int, int]] | int) -> Tuple[Dict, float, bool, Dict]:
        """Apply a policy decision and return the next environment state."""
        #Validate the selected action.
        distance = 0.0
        coverage_gain = 0.0 # how much new target coverage this decision gets
        valid_actions = self.get_valid_actions()
        if action not in valid_actions:
            raise ValueError("Invalid action selected")
        #Apply the selected frontier assignment.
        if action != -1:
            robot_id, frontier_id = action
            # robot current position
            current_poses = self.robot_states[robot_id]
            #Calc Euclidean distance from robot position to the selected frontier.
            distance = ((frontier_id[0] - current_poses[0]) ** 2
                        + (frontier_id[1] - current_poses[1]) ** 2) ** 0.5
            self.robot_states[robot_id] = frontier_id # update the robot position
            self.travel_cost += distance
            #Marked as explored and remove it so it cannot be assigned twice.
            # Store it briefly so round data shows which robot was assigned.
            self.assigned_frontiers[robot_id] = frontier_id
            self.exploration_targets.remove(frontier_id)
            self.explored = ((self.total_targets - len(self.exploration_targets))
                             / self.total_targets if self.total_targets else 1.0)
            coverage_gain = self.explored - self.previous_explored # coverage added now
            #Get rid of the last assigned exploration area after the decision.
            self.assigned_frontiers.pop(robot_id, None)
        #Calculate reward and update round state.
        self.step_count += 1 # each assignment is one high level decision
        termination = self.is_terminated()
        reward = self.calculate_reward(distance, coverage_gain, action, termination)
        self.record_round_data(action, reward)
        observation = self.get_observation()
        data = {"coverage": self.explored, "travel_cost": self.travel_cost,
                "completion_time": self.step_count, "round_data": deepcopy(self.data)}
        #Return observation, reward, termination, and round data.
        return observation, reward, termination, data

    def calculate_reward(self, distance: float = 0.0, coverage_gain: float = 0.0,
                         action=-1, termination: bool = False) -> float:
        """Calculate the reward for the latest policy decision."""
        # Reward useful exploration and penalize inefficient decisions.
        reward = coverage_gain * self.environment.get("exploration_reward", 20.0)
        # Subtract travel so agents do not pick far away targets without reason.
        reward -= distance * self.environment.get("travel_cost_weight", 0.25)
        if action == -1:
            reward -= self.environment.get("abstain_penalty", 1.0)
        # Give an extra reward after the full coverage target is reached.
        if termination and self.explored >= self.coverage_target:
            reward += self.environment.get("completion_reward", 5.0)
        self.previous_explored = self.explored
        return reward

    def is_terminated(self) -> bool:
        """Check whether the exploration round has ended."""
        #Check coverage target and maximum round length.
        if self.explored >= self.coverage_target:
            return True
        # check if max number of deciisions
        if self.step_count >= self.max_steps:
            return True
        if not self.exploration_targets:
            return True
        # Stop when remaining targets are blocked from both robots.
        if self.get_valid_actions() == [-1]:
            return True
        return False

    def record_round_data(self, action: Tuple[str, Tuple[int, int]] | int, reward: float) -> None:
        """Record policy decisions and outcomes for evaluation."""
        # Store selected frontiers, coverage, travel cost,
        # reservations, and reward.
        round = {"action": action, "reward": reward,
                 "coverage": self.explored, "travel_cost": self.travel_cost,
                 "assignments": self.assigned_frontiers.copy()}
        self.data.append(round)
