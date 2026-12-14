import tempfile
import unittest
from pathlib import Path

from ml.environment.exploration_environment import CooperativeExplorationEnv
from ml.evaluation.evaluate_agent import evaluate_policy
from ml.training.train_agent import (create_possibilities, get_state,
                                     initialize_policy, load_checkpoint,
                                     load_config, save_checkpoint,
                                     select_action, train_policy,
                                     update_q_value)


class TestCooperativeExplorationML(unittest.TestCase):
    def setUp(self):
        # Use the real submitted YAML but keep test training short.
        filename = Path(__file__).parents[1] / 'ml/training/environment.yaml'
        self.config = load_config(filename)
        self.config['rounds'] = 6
        self.environment = CooperativeExplorationEnv(self.config)

    def test_state_and_actions_are_hashable(self):
        # Q-table keys and selected actions both need dictionary-safe tuples.
        observation = self.environment.reset()
        state = get_state(observation)
        self.assertIsInstance(hash(state), int)
        for action in self.environment.get_valid_actions():
            self.assertIsInstance(hash(action), int)

    def test_obstacles_are_not_reachable_and_targets_are_not_reused(self):
        # Wall separates robot1 while robot2 reaches the only target.
        scenario = {'map': [[0, 1, 0]],
                    'robot_poses': {'robot1': [0, 0], 'robot2': [2, 0]},
                    'exploration_targets': [[2, 0]]}
        self.environment.reset(scenario)
        self.assertFalse(self.environment.is_reachable('robot1', (2, 0)))
        action = ('robot2', (2, 0))
        self.environment.step(action)
        self.assertNotIn(action, self.environment.get_valid_actions())

    def test_possibilities_are_reproducible_and_separated(self):
        # Same seed must make same split and no ID can appear in two groups.
        first = create_possibilities(self.config, 320)
        second = create_possibilities(self.config, 320)
        self.assertEqual(first, second)
        ids = [{scenario['scenario_id'] for scenario in group} for group in first]
        self.assertFalse(ids[0] & ids[1])
        self.assertFalse(ids[0] & ids[2])
        self.assertFalse(ids[1] & ids[2])

    def test_q_learning_update_and_greedy_selection(self):
        # Check known Q-learning calculation and epsilon zero greedy action.
        policy = initialize_policy(self.config, 1)
        policy['alpha'] = 0.5
        policy['gamma'] = 0.5
        policy['exploration_rate'] = 0.0
        state = (('robot1', (0, 0)),)
        next_state = (('robot1', (1, 0)),)
        policy['q_table'][next_state] = {'b': 4.0}
        update_q_value(policy, state, 'a', 2.0, next_state, ['b'], False)
        self.assertEqual(policy['q_table'][state]['a'], 2.0)
        policy['q_table'][state]['b'] = 3.0
        self.assertEqual(select_action(policy, ['a', 'b'], state), 'b')

    def test_checkpoint_loading_and_frozen_evaluation(self):
        # Save/load must keep the trained table and evaluator must not update it.
        training, validation, evaluation = create_possibilities(self.config, 320)
        policy = initialize_policy(self.config, 320)
        training_stats = train_policy(self.environment, policy, self.config, training)
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / 'policy.pkl'
            save_checkpoint(policy, self.config, training_stats, filename)
            loaded_policy, loaded_config, loaded_stats = load_checkpoint(filename)
        self.assertEqual(loaded_config['version'], self.config['version'])
        self.assertEqual(loaded_stats['rounds'], self.config['rounds'])
        q_table = {state: values.copy() for state, values in loaded_policy['q_table'].items()}
        results = evaluate_policy(self.config, loaded_policy, evaluation)
        self.assertEqual(loaded_policy['q_table'], q_table)
        self.assertEqual(len(results), len(evaluation) * 2)


if __name__ == '__main__':
    unittest.main()
