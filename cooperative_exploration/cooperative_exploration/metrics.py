"""Collect and store multi-robot exploration performance metrics."""

from __future__ import annotations

import csv
import json
from math import atan2, cos, floor, hypot, sin
from pathlib import Path
from time import monotonic

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid


def _grid_transform(grid: OccupancyGrid) -> tuple[float, float, float, float]:
    """Return the translation and planar rotation of the grid origin."""
    origin = grid.info.origin
    q = origin.orientation
    yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    return origin.position.x, origin.position.y, cos(yaw), sin(yaw)


class MetricsCollector:
    def __init__(
        self, output_directory: str = 'results/data', coverage_target: float = 90.0
    ):
        if not 0.0 <= coverage_target <= 100.0:
            raise ValueError("Coverage target must be a percentage between 0 and 100.")

        self.start_time = monotonic()
        self.robot_distances: dict[str, float] = {}
        self.pose_records: dict[str, list[PoseStamped]] = {}
        self.coverage_records: list[tuple[float, float]] = []
        self.coverage_target = coverage_target
        self.target_elapsed_seconds: float | None = None
        self.target_total_distance_m: float | None = None
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def calculate_coverage(
        self, explored_cells: int, total_traversable_cells: int
    ) -> float:
        """Calculate percentage of explored traversable area."""
        if total_traversable_cells == 0:
            return 0.0

        return (explored_cells / total_traversable_cells) * 100.0

    def record_distance(self, robot_id: str, distance: float) -> None:
        """Add a distance in meters to the robot's running total."""
        previous_total = self.robot_distances.get(robot_id, 0.0)
        self.robot_distances[robot_id] = previous_total + distance

    def record_coverage(self, coverage: float) -> None:
        """Record a coverage percentage at the current elapsed time."""
        elapsed_seconds = self.get_elapsed_time()
        self.coverage_records.append((elapsed_seconds, coverage))
        self.record_coverage_target(coverage)

    def record_pose(self, robot_id: str, pose: PoseStamped) -> None:
        """Store a shared-frame trajectory sample and accumulate distance."""
        history = self.pose_records.setdefault(robot_id, [])
        position = pose.pose.position

        if history:
            previous_pose = history[-1]
            if previous_pose.header.frame_id != pose.header.frame_id:
                raise ValueError("A robot's trajectory samples must share a frame.")
            previous_position = previous_pose.pose.position
            self.record_distance(
                robot_id,
                hypot(position.x - previous_position.x, position.y - previous_position.y),
            )
        else:
            self.robot_distances.setdefault(robot_id, 0.0)

        history.append(pose)

    def compare_reference_map(
        self, shared_map: OccupancyGrid, reference_map: OccupancyGrid
    ) -> dict[str, float | int]:
        """Sample the shared map at known reference cell centers in a common frame."""
        if shared_map.header.frame_id != reference_map.header.frame_id:
            raise ValueError("The shared and reference maps must use the same frame.")

        for grid in (shared_map, reference_map):
            if grid.info.resolution <= 0:
                raise ValueError("Grid resolution must be positive.")
            if len(grid.data) != grid.info.width * grid.info.height:
                raise ValueError("Grid data length must match the grid dimensions.")

        shared_info = shared_map.info
        reference_info = reference_map.info
        shared_x, shared_y, shared_cos, shared_sin = _grid_transform(shared_map)
        reference_x, reference_y, reference_cos, reference_sin = _grid_transform(
            reference_map
        )
        matching_cells = 0
        disagreeing_cells = 0
        unmapped_cells = 0

        for index, reference_cell in enumerate(reference_map.data):
            if reference_cell == -1:
                continue

            row, column = divmod(index, reference_info.width)
            x = (column + 0.5) * reference_info.resolution
            y = (row + 0.5) * reference_info.resolution
            dx = reference_x - shared_x + reference_cos * x - reference_sin * y
            dy = reference_y - shared_y + reference_sin * x + reference_cos * y
            shared_column = floor((shared_cos * dx + shared_sin * dy) / shared_info.resolution)
            shared_row = floor((-shared_sin * dx + shared_cos * dy) / shared_info.resolution)

            if 0 <= shared_column < shared_info.width and 0 <= shared_row < shared_info.height:
                shared_cell = shared_map.data[shared_row * shared_info.width + shared_column]
            else:
                shared_cell = -1

            if shared_cell == -1:
                unmapped_cells += 1
            elif (shared_cell >= 50) == (reference_cell >= 50):
                matching_cells += 1
            else:
                disagreeing_cells += 1

        mapped_cells = matching_cells + disagreeing_cells
        known_reference_cells = mapped_cells + unmapped_cells
        return {
            "reference_coverage_percent": self.calculate_coverage(
                mapped_cells, known_reference_cells
            ),
            "label_accuracy_percent": self.calculate_coverage(matching_cells, mapped_cells),
            "known_reference_cells": known_reference_cells,
            "unmapped_cells": unmapped_cells,
            "disagreeing_cells": disagreeing_cells,
        }

    def record_coverage_target(self, coverage: float) -> None:
        """Capture elapsed time and summed distance on first reaching the target."""
        if self.target_elapsed_seconds is None and coverage >= self.coverage_target:
            self.target_elapsed_seconds = self.get_elapsed_time()
            self.target_total_distance_m = sum(self.robot_distances.values())

    def get_elapsed_time(self) -> float:
        """Return elapsed experiment time in seconds."""
        return monotonic() - self.start_time

    def save_map(self, name: str, grid: OccupancyGrid) -> None:
        """Save a grid with enough geometry to plot it in its own frame."""
        x, y, c, s = _grid_transform(grid)
        data = {
            'frame_id': grid.header.frame_id,
            'width': grid.info.width,
            'height': grid.info.height,
            'resolution': grid.info.resolution,
            'origin': [x, y, atan2(s, c)],
            'data': list(grid.data),
        }
        (self.output_directory / f'{name}.json').write_text(json.dumps(data) + '\n')

    def save_map_accuracy(self, shared_map: OccupancyGrid, reference_map: OccupancyGrid) -> None:
        metrics = self.compare_reference_map(shared_map, reference_map)
        (self.output_directory / 'map_accuracy.json').write_text(json.dumps(metrics, indent=2) + '\n')

    def save_results(self, filename: str) -> None:
        """Write coverage, distance totals, poses, and the target result to CSV."""
        with (self.output_directory / filename).open("w", newline="") as output:
            fields = (
                "record_type", "robot_id", "elapsed_seconds", "coverage_percent",
                "distance_m", "target_reached", "frame_id", "stamp_sec",
                "stamp_nanosec", "x", "y", "z", "qx", "qy", "qz", "qw",
            )
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for elapsed_seconds, coverage in self.coverage_records:
                writer.writerow({
                    "record_type": "coverage",
                    "elapsed_seconds": elapsed_seconds,
                    "coverage_percent": coverage,
                })
            for robot_id, distance in sorted(self.robot_distances.items()):
                writer.writerow({
                    "record_type": "robot_distance",
                    "robot_id": robot_id,
                    "distance_m": distance,
                })
            for robot_id, history in sorted(self.pose_records.items()):
                for sample in history:
                    point = sample.pose.position
                    orientation = sample.pose.orientation
                    writer.writerow({
                        "record_type": "pose",
                        "robot_id": robot_id,
                        "frame_id": sample.header.frame_id,
                        "stamp_sec": sample.header.stamp.sec,
                        "stamp_nanosec": sample.header.stamp.nanosec,
                        "x": point.x, "y": point.y, "z": point.z,
                        "qx": orientation.x, "qy": orientation.y,
                        "qz": orientation.z, "qw": orientation.w,
                    })
            writer.writerow({
                "record_type": "coverage_target",
                "coverage_percent": self.coverage_target,
                "target_reached": self.target_elapsed_seconds is not None,
                "elapsed_seconds": self.target_elapsed_seconds,
                "distance_m": self.target_total_distance_m,
            })
