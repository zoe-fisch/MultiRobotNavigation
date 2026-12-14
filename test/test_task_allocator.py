import unittest

from cooperative_exploration.cooperative_exploration.task_allocator import FrontierGoal, RouteEstimate, TaskAllocator


class TestTaskAllocator(unittest.TestCase):
    def setUp(self):
        self.allocator = TaskAllocator(minimum_gain_cells=10, keep_goal_below_s=5.0)
        self.a = FrontierGoal('a', (1.0, 0.0))
        self.b = FrontierGoal('b', (3.0, 0.0))
        self.c = FrontierGoal('c', (4.0, 0.0))

    def test_shortest_planned_path_wins(self):
        # A wall makes the closer frontier require a longer route
        routes = {('r1', 'a'): RouteEstimate(6, 6), ('r1', 'b'): RouteEstimate(3, 3)}
        self.assertEqual(self.allocator.assign_targets(['r1'], [self.a, self.b], routes), {'r1': self.b})

    def test_skip_reserved_and_unreachable_goals_and_break_ties(self):
        self.allocator.reservations['r3'] = 'a'
        routes = {
            ('r1', 'a'): RouteEstimate(1, 1),
            ('r1', 'b'): RouteEstimate(2, 2),
            ('r1', 'c'): RouteEstimate(2, 2),
            ('r2', 'b'): RouteEstimate(1, 1),
        }
        assignments = self.allocator.assign_targets(['r2', 'r1'], [self.c, self.a, self.b], routes)
        self.assertEqual(assignments, {'r1': self.b})
        self.assertEqual(self.allocator.reservations, {'r3': 'a', 'r1': 'b'})

    def test_idle_threshold_and_busy_gain_rate(self):
        accept = self.allocator.should_accept_help
        offer = RouteEstimate(2, 6)
        self.assertFalse(accept(None, 100, None, 0))
        self.assertFalse(accept(offer, 9, None, 0))
        self.assertTrue(accept(offer, 10, None, 0))
        self.assertFalse(accept(offer, 100, RouteEstimate(1, 4), 1))
        self.assertTrue(accept(offer, 13, RouteEstimate(2, 10), 20))
        self.assertFalse(accept(offer, 12, RouteEstimate(2, 10), 20))

    def test_switch_releases_old_goal_and_claims_new_goal(self):
        self.allocator.reservations = {'r1': 'a', 'r2': 'c'}
        self.assertTrue(self.allocator.switch_reservation('r1', self.b))
        self.assertEqual(self.allocator.reservations, {'r1': 'b', 'r2': 'c'})
        self.allocator.release_reservation('r1', 'a')
        self.assertEqual(self.allocator.reservations['r1'], 'b')
        self.allocator.release_reservation('r1', 'b')
        self.assertNotIn('r1', self.allocator.reservations)

    def test_declined_or_stale_offer_preserves_reservations(self):
        self.allocator.reservations = {'r1': 'a', 'r2': 'c'}
        offer = self.allocator.propose_help('r2', [self.a, self.b, self.c], {'b': 8})
        self.assertEqual(offer, self.b)
        self.assertNotIn('b', self.allocator.reservations.values())
        self.assertFalse(self.allocator.should_accept_help(RouteEstimate(1, 1), 8, None, 0))
        self.assertEqual(self.allocator.reservations, {'r1': 'a', 'r2': 'c'})
        self.allocator.switch_reservation('r3', self.b)
        self.assertFalse(self.allocator.switch_reservation('r1', self.b))
        self.assertEqual(self.allocator.reservations['r1'], 'a')
