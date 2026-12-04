"""Coordinator-side closest-frontier assignment and optional help requests."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


Target = Tuple[float, float]  # Meters in the shared map frame


@dataclass(frozen=True)
class FrontierGoal:
    frontier_id: str
    position: Target


@dataclass(frozen=True)
class RouteEstimate:
    length_m: float
    travel_time_s: float


class TaskAllocator:
    def __init__(self, minimum_gain_cells: int, keep_goal_below_s: float):
        self.minimum_gain_cells = minimum_gain_cells
        self.keep_goal_below_s = keep_goal_below_s
        # Each robot can hold one frontier reservation at a time
        self.reservations: Dict[str, str] = {}

    def assign_targets(self, available_robots: List[str], goals: List[FrontierGoal], routes: Dict[Tuple[str, str], RouteEstimate]) -> Dict[str, FrontierGoal]:
        """Reserve the nearest reachable unreserved frontier for each idle robot."""
        assignments = {}
        reserved_frontiers = set(self.reservations.values())

        # Sort robot IDs so assignment order is predictable
        for robot_id in sorted(available_robots):
            if robot_id in self.reservations:
                continue

            best_goal = None
            best_rank = None

            for goal in goals:
                if goal.frontier_id in reserved_frontiers:
                    continue

                route = routes.get((robot_id, goal.frontier_id))
                # A missing route means this robot cannot reach the frontier
                if route is None:
                    continue

                # Break ties using the frontier ID
                rank = (route.length_m, goal.frontier_id)
                if best_rank is None or rank < best_rank:
                    best_goal = goal
                    best_rank = rank

            if best_goal is not None:
                # Reserve the frontier before assigning the next robot
                self.reservations[robot_id] = best_goal.frontier_id
                reserved_frontiers.add(best_goal.frontier_id)
                assignments[robot_id] = best_goal

        return assignments

    def propose_help(self, requesting_robot: str, candidate_goals: List[FrontierGoal], marginal_gain_by_frontier: Dict[str, int]) -> Optional[FrontierGoal]:
        """Offer an unreserved frontier that adds coverage beyond the current goal."""
        # A help request starts from a frontier the requesting robot already holds
        if requesting_robot not in self.reservations:
            return None

        reserved_frontiers = set(self.reservations.values())
        best_goal = None
        best_rank = None

        for goal in candidate_goals:
            if goal.frontier_id in reserved_frontiers:
                continue

            gain = marginal_gain_by_frontier.get(goal.frontier_id, 0)
            if gain <= 0:
                continue

            # Prefer higher gain and break ties by frontier ID
            rank = (-gain, goal.frontier_id)
            if best_rank is None or rank < best_rank:
                best_goal = goal
                best_rank = rank

        # The receiving robot claims the frontier only after accepting the offer
        return best_goal

    def should_accept_help(self, offered_route: Optional[RouteEstimate], offered_gain_cells: int, current_route: Optional[RouteEstimate], current_gain_cells: int) -> bool:
        """Decide whether an idle or busy robot should explore branch B."""
        if offered_route is None or offered_gain_cells <= 0:
            return False

        # Without a reachable current goal, use the idle robot's minimum gain
        if current_route is None:
            return offered_gain_cells >= self.minimum_gain_cells

        current_time = current_route.travel_time_s
        # Let a robot finish a goal it is already close to reaching
        if current_time < self.keep_goal_below_s:
            return False

        offered_time = offered_route.travel_time_s
        if offered_time == current_time:
            return offered_gain_cells > current_gain_cells

        # Compare new cells per second without dividing by a zero travel time
        return offered_gain_cells * current_time > current_gain_cells * offered_time

    def switch_reservation(self, robot_id: str, goal: FrontierGoal) -> bool:
        """Reserve B and release the old goal in one coordinator update."""
        if self.reservations.get(robot_id) == goal.frontier_id:
            return True
        # The offer may have been claimed since it was proposed
        if goal.frontier_id in self.reservations.values():
            return False

        # Replacing the entry also releases the robot's previous frontier
        self.reservations[robot_id] = goal.frontier_id
        return True

    def release_reservation(self, robot_id: str, frontier_id: str) -> None:
        """Release the matching reservation after completion or invalidation."""
        # Feedback for an old goal can arrive after a reservation switch
        if self.reservations.get(robot_id) == frontier_id:
            del self.reservations[robot_id]
