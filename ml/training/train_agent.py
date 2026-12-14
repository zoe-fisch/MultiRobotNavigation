"""Train exploration policies against the standalone offline environment."""

from typing import Dict, List, Tuple
import argparse
import json
from pathlib import Path # easier file paths for checkpoint folder
import pickle  # this is for putting it in directory
import random

import yaml

from ml.environment.exploration_environment import CooperativeExplorationEnv


def load_config(config_path: str) -> Dict: # config setting used to generate scenarios
    """Load a versioned environment configuration."""
    #Load the environment configuration.
    with open(config_path, "r") as config_file:
        environment_config = yaml.safe_load(config_file)
    #Validate the configuration version.
    if not isinstance(environment_config, dict) or "version" not in environment_config:
        raise ValueError("Configuration version is missing")
    return environment_config


def create_possibilities(config: Dict, seed: int) -> Tuple:
    """Create reproducible training and validation possibilities."""
    # Generate possibilities using the supplied configuration and seed.
    random_outcomes = random.Random(seed)
    # Separate training, validation, and held-out evaluation possibilities.
    training = [] # what agents learn from
    validation = [] # what is used to tune the learning
    evaluation = [] # unforeseen possibilities to measure the final performance
    # Get position targets and round number.
    robot_poses = config["robot_poses"]
    exploration_targets = []
    # Change YAML lists to tuples so target coordinates cannot change later.
    for target in config["exploration_targets"]:
        exploration_targets.append(tuple(target))
    grid = config["map"]
    outcomes = config.get("num_possibilities", 100)
    target_count = min(config.get("targets_per_scenario", len(exploration_targets)),
                       len(exploration_targets))
    free_cells = []
    # Get places robots can start without starting inside a wall.
    for y, row in enumerate(grid):
        for x, value in enumerate(row):
            if value == 0:
                free_cells.append((x, y))
    # make the cut offs for 70/15/15
    train_cutoff = int(0.70 * outcomes)
    valid_cutoff = int(0.85 * outcomes)
    # Create a different starting position and target group for each possibility.
    for outcome in range(outcomes):
        targets = random_outcomes.sample(exploration_targets, target_count)
        starts = random_outcomes.sample(free_cells, len(robot_poses))
        start_poses = {}
        # Put sampled positions back with the robot IDs from configuration.
        for index, robot_id in enumerate(sorted(robot_poses)):
            start_poses[robot_id] = starts[index]
        copy = {"map": [list(row) for row in grid],
                "robot_poses": start_poses,
                "exploration_targets": targets,
                "scenario_id": outcome}
        # Assign the possibility to the training, validation, or evaluation group.
        if outcome < train_cutoff:
            training.append(copy)
        elif outcome < valid_cutoff:
            validation.append(copy)
        else:
            evaluation.append(copy)
    return training, validation, evaluation


def initialize_policy(config: Dict, seed: int = 0):
    """Initialize the learned exploration policy."""
    # Select and document the ML framework and policy class. ( Tabular Q- learning policy )
    alpha = config.get("alpha", 0.1) # controls how much new info changes q-value
    gamma = config.get("gamma", 0.95) # values future reward compared to immediate reward
    exploration_rate = config.get("exploration_rate", 1.0)
    q_table = {}
    # Store random object inside policy so exploration can be reproduced by seed.
    policy = {"alpha": alpha, "gamma": gamma,
              "exploration_rate": exploration_rate,
              "minimum_exploration_rate": config.get("minimum_exploration_rate", 0.05),
              "exploration_decay": config.get("exploration_decay", 0.995),
              "q_table": q_table, "random": random.Random(seed)}
    return policy


def select_action(policy: Dict, valid_actions: List, state):
    """Select an action using an epsilon-greedy policy."""
    # Check environment gives at least one action before choosing one.
    if not valid_actions:
        raise ValueError("No valid actions available")
    # Explore with epsilon probability or use highest Q action.
    random_outcomes = policy.get("random", random)
    exploration_rate = policy["exploration_rate"]
    if random_outcomes.random() < exploration_rate:
        return random_outcomes.choice(valid_actions)
    # Choose table with the highest q value and keep ties predictable.
    q_table = policy["q_table"]
    state_values = q_table.get(state, {}) # learned values for current state
    best_value = max(state_values.get(action, 0.0) for action in valid_actions)
    for action in valid_actions:
        if state_values.get(action, 0.0) == best_value:
            return action


def get_state(observation: Dict) -> tuple:
    """Convert an environment observation into a hashable state."""
    # Extract robot positions and frontier information.
    robot_poses = observation["robot_poses"]
    exploration_targets = observation["exploration_targets"]
    robot_positions = []
    # Keep robot ID with x,y position and sort so dictionary order does not matter.
    for robot_id, position in robot_poses.items():
        robot_positions.append((robot_id, tuple(position)))
    robot_positions = tuple(sorted(robot_positions))
    targets = []
    # Sort remaining target coordinates so same situation makes same state.
    for target in exploration_targets:
        targets.append(tuple(target))
    targets = tuple(sorted(targets))
    state = (robot_positions, targets)
    return state


def update_q_value(policy: Dict, state, action, reward: float, next_state,
                   next_actions: List, terminated: bool) -> None:
    """Update one Q-table value with the Q-learning equation."""
    q_table = policy["q_table"]
    # Make current state dictionary when agent visits it first time.
    if state not in q_table:
        q_table[state] = {}
    current_q = q_table[state].get(action, 0.0)
    # Finished episodes have no future Q-value to add to reward.
    if terminated:
        future_q = 0.0
    else:
        future_q = None
        # Find highest possible next action value for Q-learning update.
        for next_action in next_actions:
            next_q = q_table.get(next_state, {}).get(next_action, 0.0)
            if future_q is None or next_q > future_q:
                future_q = next_q
        if future_q is None:
            future_q = 0.0
    # Q(s,a) becomes closer to reward plus best possible future value.
    q_table[state][action] = current_q + policy["alpha"] * (
        reward + policy["gamma"] * future_q - current_q)


def train_policy(environment, policy, config: Dict, scenarios: List = None) -> Dict:
    """Train the exploration policy using the offline environment."""
    # Run training episodes.
    rounds = config.get("rounds", 1000)
    round_results = [] # one total reward for every episode
    coverage_results = []
    travel_results = []
    scenarios = scenarios or [None] # lets original default config training still work
    # Update policy parameters using collected experience.
    for r in range(rounds):
        scenario = scenarios[r % len(scenarios)] # repeat training scenarios in same order
        observation = environment.reset(scenario) # reset envir
        round_rewards = 0.0 # round tracking
        terminated = False
        while not terminated: # repeat till round terminates
            valid_actions = environment.get_valid_actions()
            state = get_state(observation) # obs-> state conversion
            action = select_action(policy, valid_actions, state)
            # Apply selected action and get next environment information.
            next_obs, reward, terminated, data = environment.step(action)
            round_rewards += reward
            next_state = get_state(next_obs)
            # Update current action after seeing its next state and reward.
            update_q_value(policy, state, action, reward, next_state,
                           environment.get_valid_actions(), terminated)
            observation = next_obs # update obs
        round_results.append(round_rewards)
        coverage_results.append(data["coverage"])
        travel_results.append(data["travel_cost"])
        # Slowly use less random exploration but leave a small chance to explore.
        policy["exploration_rate"] = max(policy["minimum_exploration_rate"],
                                         policy["exploration_rate"] * policy["exploration_decay"])
    # return training stat
    training_stats = {"rounds": rounds, "rounds_rewards": round_results,
                      "coverage": coverage_results, "travel_cost": travel_results,
                      "average_reward": sum(round_results) / len(round_results) if round_results else 0.0,
                      "final_exploration_rate": policy["exploration_rate"]}
    return training_stats


def validate_policy(environment, policy, scenarios: List) -> Dict:
    """Evaluate policy performance on validation possibilities."""
    #intialize coverage travel
    coverage = []
    travel_cost = []
    completion_time = []
    old_rate = policy["exploration_rate"] # restore training rate after validation
    policy["exploration_rate"] = 0.0
    # Run the policy on validation possibilities without changing the Q-table.
    for scenario in scenarios:
        observation = environment.reset(scenario) #Reset the envir
        terminated = False
        data = {}
        # Choose only highest Q action during validation, no random action.
        while not terminated:
            state = get_state(observation)
            action = select_action(policy, environment.get_valid_actions(), state)
            observation, reward, terminated, data = environment.step(action)
        # Measure coverage, travel cost, and completion time.
        coverage.append(data["coverage"])
        travel_cost.append(data["travel_cost"])
        completion_time.append(data["completion_time"])
    policy["exploration_rate"] = old_rate
    performance = {"average_travel_cost": sum(travel_cost) / len(travel_cost) if travel_cost else 0.0,
                   "average_completion_time": sum(completion_time) / len(completion_time) if completion_time else 0.0,
                   "average_coverage": sum(coverage) / len(coverage) if coverage else 0.0}
    return performance


def save_checkpoint(policy, config: Dict, training_stats: Dict, filename=None) -> Path:
    """Save the trained policy and its experiment metadata."""
    # Make the direction where the checkpoints/results will be stored.
    root = Path(__file__).resolve().parents[1] # ML folder independent of terminal folder
    file_path = Path(filename) if filename else root / "models" / "checkpoints" / "q_learning_policy.pkl"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_policy = {}
    # Random object cannot be saved consistently, so recreate it when loading.
    for key, value in policy.items():
        if key != "random":
            checkpoint_policy[key] = value
    checkpoint_data = {"policy": checkpoint_policy, "config": config,
                       "training_stats": training_stats}
    with file_path.open("wb") as file:
        pickle.dump(checkpoint_data, file)
    return file_path


def load_checkpoint(filename):
    """Load a trained policy checkpoint for frozen evaluation."""
    with Path(filename).open("rb") as file:
        checkpoint_data = pickle.load(file)
    policy = checkpoint_data["policy"] # saved Q-table and training settings
    policy["random"] = random.Random(0)
    return policy, checkpoint_data["config"], checkpoint_data["training_stats"]


def freeze_policy(policy):
    """Freeze the selected policy for later evaluation."""
    # Disable further policy updates.
    policy["exploration_rate"] = 0.0 # stops rand exploration
    policy["alpha"] = 0.0 # prevent q_table updating due to equation
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("environment.yaml")))
    parser.add_argument("--seed", type=int, default=320)
    args = parser.parse_args()
    # Load config and split scenarios before Q-learning begins.
    config = load_config(args.config)
    training, validation, evaluation = create_possibilities(config, args.seed)
    environment = CooperativeExplorationEnv(config)
    policy = initialize_policy(config, args.seed)
    training_stats = train_policy(environment, policy, config, training)
    checkpoint = save_checkpoint(policy, config, training_stats)
    # Print validation result without using held-out evaluation possibilities.
    print(json.dumps({"checkpoint": str(checkpoint),
                      "validation": validate_policy(environment, policy, validation),
                      "held_out_scenarios": len(evaluation)}, indent=2))


if __name__ == "__main__":
    main()
