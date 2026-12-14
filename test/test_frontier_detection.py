from types import SimpleNamespace
import unittest

from cooperative_exploration.cooperative_exploration.frontier_detection import FrontierDetector


def make_grid(rows):
    return SimpleNamespace(
        info=SimpleNamespace(width=len(rows[0]) if rows else 0, height=len(rows), resolution=1.0),
        data=[cell for row in rows for cell in row],
    )


class TestFrontierDetection(unittest.TestCase):
    def setUp(self):
        self.detector = FrontierDetector()

    def test_only_free_cells_bordering_unknown_are_frontiers(self):
        grid = make_grid([[0, 0, -1], [100, 100, -1]])
        self.assertEqual(self.detector.detect_frontiers(grid), [(1, 0)])

    def test_empty_grid_has_no_frontiers(self):
        self.assertEqual(self.detector.detect_frontiers(make_grid([])), [])

    def test_fully_explored_grid_has_no_frontiers(self):
        grid = make_grid([[0, 100], [0, 0]])
        self.assertEqual(self.detector.detect_frontiers(grid), [])

    def test_separate_frontiers_form_separate_groups(self):
        grid = make_grid([[-1, 0, 100, 0, -1], [-1, 0, 100, 0, -1]])
        groups = self.detector.group_frontiers(self.detector.detect_frontiers(grid))
        self.assertEqual(
            {frozenset(group) for group in groups},
            {frozenset({(1, 0), (1, 1)}), frozenset({(3, 0), (3, 1)})},
        )

    def test_representative_stays_on_a_free_frontier_cell(self):
        grid = make_grid([[-1, -1, -1], [0, 100, 0], [0, 0, 0]])
        groups = self.detector.group_frontiers(self.detector.detect_frontiers(grid))
        centers = self.detector.calculate_centers(groups)
        self.assertEqual(len(centers), 2)
        for x, y in centers:
            self.assertEqual(grid.data[y * grid.info.width + x], 0)
            self.assertTrue(self.detector.is_frontier(grid, x, y))

    def test_wall_and_sensor_range_limit_gain(self):
        wall = make_grid([[0, 100, -1]])
        open_grid = make_grid([[0, 0, -1, -1]])
        self.assertEqual(self.detector.visible_unknown_cells(wall, (0, 0), 3.0), set())
        self.assertEqual(self.detector.visible_unknown_cells(open_grid, (0, 0), 2.0), {(2, 0)})
