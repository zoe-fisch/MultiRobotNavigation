
"""Evaluate frozen learned exploration policies outside the ROS 2 packages."""

from typing import Dict, List
import argparse
import csv
import json
from pathlib import Path

import matplotlib # use non-screen backend so experiment works on laptop or terminal
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

from ml.environment.exploration_environment import CooperativeExplorationEnv
from ml.training.train_agent import (create_possibilities, freeze_policy,
                                     get_state, load_checkpoint, load_config,
                                     select_action)


def closest_frontier_action(environment) -> object:
    """Choose the closest reachable robot-frontier assignment."""
    # Get all reachable robot and target combinations from the environment.
    valid_actions = environment.get_valid_actions() # all reachable robot target choices
    if valid_actions == [-1]:
        return -1
    closest = None
    closest_distance = None
    
    # Compare distance from every robot to each target like coordinator baseline.
    for robot_id, frontier_id in valid_actions:
        position = environment.robot_states[robot_id]

        # Calculate straight-line distance between the robot and the target.
        distance = ((frontier_id[0] - position[0]) ** 2
                    + (frontier_id[1] - position[1]) ** 2) ** 0.5
        
        # Robot and frontier break equal distance ties the same way each run.
        rank = (distance, robot_id, frontier_id)
        if closest_distance is None or rank < closest_distance:
            closest = (robot_id, frontier_id)
            closest_distance = rank
            
    return closest


def run_scenario(environment, policy: Dict, scenario: Dict, method: str) -> Dict:
    """Run one frozen learned policy or closest-frontier baseline scenario."""
    observation = environment.reset(scenario) # both methods get fresh same scenario
    terminated = False
    total_reward = 0.0
    coverage_over_time = [0.0] # save every coverage value for graph later
    data = {}

    # Keep making assignments until the environment reaches a terminal state.
    while not terminated:
        
        # Pick baseline nearest target or Q-table action for the current state.
        if method == "closest_frontier":
            action = closest_frontier_action(environment)
            
        else:
            # Convert the current observation into a state before selecting an action.
            action = select_action(policy, environment.get_valid_actions(), get_state(observation))

        # Apply the selected assignment and collect the new environment results.
        observation, reward, terminated, data = environment.step(action)
        total_reward += reward # full episode reward for saved data
        coverage_over_time.append(data["coverage"])
        
    # Save the final measurements and coverage history for this scenario.
    return {"scenario_id": scenario.get("scenario_id"), "method": method,
            "coverage": data["coverage"], "travel_cost": data["travel_cost"],
            "completion_time": data["completion_time"], "total_reward": total_reward,
            "successful": data["coverage"] >= environment.coverage_target,
            "coverage_over_time": coverage_over_time}


def evaluate_policy(config: Dict, policy: Dict, scenarios: List) -> List:
    """Evaluate frozen policies on held-out possibilities without Q-table updates."""
    # Run both methods from fresh environments under the same scenarios.
    # Save the original Q-table so we can check that evaluation does not change it.
    q_table_before = {state: values.copy() for state, values in policy["q_table"].items()}

    # Turn off random exploration and learning updates during evaluation.
    frozen_policy = freeze_policy(policy.copy())
    results = []
    
    # Run each held-out scenario once for learned policy and once for baseline.
    for scenario in scenarios:
        # Give both methods the same starting map, robot positions, and targets.
        results.append(run_scenario(CooperativeExplorationEnv(config), frozen_policy,scenario, "q_learning"))
        results.append(run_scenario(CooperativeExplorationEnv(config), frozen_policy, scenario, "closest_frontier"))
        
    # Make sure the learned Q-values stayed unchanged during evaluation.
    if policy["q_table"] != q_table_before:
        raise RuntimeError("Evaluation changed the trained Q-table")
    return results


def save_results(results: List, output_directory) -> Path:
    """Save per-scenario measurements and aggregate comparison results."""
    output_directory = Path(output_directory) # folder for raw data and summary table

    # Create the results folder if it does not already exist.
    output_directory.mkdir(parents=True, exist_ok=True)
    filename = output_directory / "held_out_results.csv"
    
    # Save every individual scenario result in a CSV file.
    with filename.open("w", newline="") as file:
        fields = ["scenario_id", "method", "coverage", "travel_cost",
                  "completion_time", "total_reward", "successful", "coverage_over_time"]
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        
        # Save every individual run, not only averages, so results can be checked.
        for result in results:
            row = result.copy()

            # Convert coverage history into text so it can be stored in the CSV.
            row["coverage_over_time"] = json.dumps(row["coverage_over_time"])
            writer.writerow(row)
            
    summary = {}
    
    # Calculate same measurements for each method after all runs are saved.
    for method in sorted({result["method"] for result in results}):
        method_results = [result for result in results if result["method"] == method]
        
        # Count failed coverage runs separately from successful runs.
        # Calculate the average coverage, travel cost, and completion time.
        summary[method] = {"runs": len(method_results),
                           "successful_runs": sum(result["successful"] for result in method_results),
                           "unsuccessful_runs": sum(not result["successful"] for result in method_results),
                           "average_coverage": float(np.mean([result["coverage"] for result in method_results])),
                           "average_travel_cost": float(np.mean([result["travel_cost"] for result in method_results])),
                           "average_completion_time": float(np.mean([result["completion_time"] for result in method_results]))}
        
    # Save the average measurements separately from the individual scenario results.
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
   
    return filename


def save_graphs(results: List, training_stats: Dict, output_directory) -> None:
    """Save experiment graphs from the recorded training and evaluation data."""
    output_directory = Path(output_directory)

    # Make the folder where the experiment graphs will be stored.
    output_directory.mkdir(parents=True, exist_ok=True)
    rewards = training_stats["rounds_rewards"] # one total reward per training episode
    figure, axes = plt.subplots(figsize=(8, 5))

    # Plot the reward from each episode to show how training changed over time.
    axes.plot(range(1, len(rewards) + 1), rewards, alpha=0.35, label="Training reward")
    window = min(25, len(rewards)) # moving average window does not exceed episodes
    
    # Calculate a moving average to make the training trend easier to see.
    if window:
        moving_average = np.convolve(rewards, np.ones(window) / window, mode="valid")
        axes.plot(range(window, len(rewards) + 1), moving_average, label=f"{window}-episode moving average")
        
    axes.set(xlabel="Episode", ylabel="Reward")
    axes.legend()
    figure.savefig(output_directory / "training_reward.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    methods = sorted({result["method"] for result in results}) # learned and baseline labels
    figure, axes = plt.subplots(figsize=(8, 5))
    
    # Compare how coverage changes as each method makes more assignments.
    for method in methods:
        # Make lines same length by keeping final coverage after each run ends.
        lines = [result["coverage_over_time"] for result in results if result["method"] == method]

        # Keep the coverage history from shorter runs at its final value.
        steps = max(len(line) for line in lines)
        values = np.array([line + [line[-1]] * (steps - len(line)) for line in lines])

        # Average coverage across all scenarios for this method at each step.
        axes.plot(range(steps), values.mean(axis=0), label=method.replace("_", " "))
        
    axes.set(xlabel="Allocation decision", ylabel="Exploration coverage", ylim=(0, 1.05))
    axes.legend()
    figure.savefig(output_directory / "coverage_over_time.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    # Set up a separate comparison for the final performance measurements.
    labels = [method.replace("_", "\n") for method in methods]
    figure, axes = plt.subplots(1, 3, figsize=(11, 4))
    
    # Compare mean and spread for travel, decisions needed, and coverage.
    for index, key in enumerate(["travel_cost", "completion_time", "coverage"]):

        # Collect the measurements from each method across all held-out scenarios.
        values = [[result[key] for result in results if result["method"] == method]
                  for method in methods]

        # Show the average and standard deviation for each method.
        axes[index].bar(range(len(methods)), [np.mean(value) for value in values],
                        yerr=[np.std(value) for value in values], capsize=4)
        axes[index].set_xticks(range(len(methods)), labels)
        axes[index].set_ylabel(key.replace("_", " "))
        
    figure.tight_layout()
    figure.savefig(output_directory / "policy_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", default=str(root / "training" / "environment.yaml"))
    parser.add_argument("--checkpoint", default=str(root / "models" / "checkpoints" / "q_learning_policy.pkl"))
    parser.add_argument("--output-directory", default=str(root / "experiments" / "results"))
    parser.add_argument("--seed", type=int, default=320)
    args = parser.parse_args()

    # Load the environment settings and the trained Q-learning policy.
    config = load_config(args.config) # shared map and learning settings
    policy, _, training_stats = load_checkpoint(args.checkpoint)

    # Generate the same reproducible scenario split used during training.
    training, validation, evaluation = create_possibilities(config, args.seed)
    
    # Only evaluation split is used here. Training and validation stay held out.
    results = evaluate_policy(config, policy, evaluation)

    # Save the scenario measurements, summary table, and comparison graphs.
    save_results(results, args.output_directory)
    save_graphs(results, training_stats, args.output_directory)
    print(args.output_directory)


if __name__ == "__main__":
    main()
