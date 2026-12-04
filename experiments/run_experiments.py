"""Run the three exploration conditions in fresh simulated mazes."""

import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
from tempfile import mkdtemp


class ExperimentRunner:
    def __init__(self, repetitions=5, output_directory='results/data', duration=180.0,
                 coverage_target=90.0, estimated_maze_area_m2=14.0, robot_radius_m=0.10):
        if repetitions < 1 or duration <= 0:
            raise ValueError('Repetitions and duration must be positive')
        if not 0 < coverage_target <= 100 or estimated_maze_area_m2 <= 0 or robot_radius_m < 0:
            raise ValueError('Use a positive coverage target and maze area, and a nonnegative robot radius')
        self.repetitions = repetitions
        self.output_directory = Path(output_directory).resolve()
        self.duration = duration
        self.coverage_target = coverage_target
        self.estimated_maze_area_m2 = estimated_maze_area_m2
        self.robot_radius_m = robot_radius_m
        self.conditions = {
            'single_robot_baseline': ('robot1', False),
            'two_robot_baseline': ('robot1,robot2', False),
            'two_robot_help': ('robot1,robot2', True),
        }

    def repeat_experiment(self, condition, batch_directory):
        robots, help_enabled = self.conditions[condition]
        for repetition in range(1, self.repetitions + 1):
            directory = batch_directory / condition / f'run_{repetition:02}'
            directory.mkdir(parents=True)
            settings = {
                'active_robots': robots, 'help_enabled': str(help_enabled).lower(),
                'robot_radius_m': self.robot_radius_m,
                'estimated_maze_area_m2': self.estimated_maze_area_m2,
                'coverage_target': self.coverage_target, 'results_directory': directory,
            }
            metadata = {
                **settings, 'results_directory': str(directory), 'condition': condition,
                'repetition': repetition, 'duration_seconds': self.duration,
            }
            command = ['ros2', 'launch', 'cooperative_exploration', 'two_robot_simulation.launch.py']
            command.extend(f'{key}:={value}' for key, value in settings.items())
            print(f'{condition}, run {repetition}/{self.repetitions}', flush=True)
            with (directory / 'launch.log').open('w') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    process.wait(timeout=self.duration)
                except subprocess.TimeoutExpired:
                    pass  # The launch receives SIGINT so the coordinator can save results
                finally:
                    if process.poll() is None:
                        process.send_signal(signal.SIGINT)
                        try:
                            process.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
            metadata['launch_exit_code'] = process.returncode
            (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
            results = directory / 'exploration.csv'
            if process.returncode not in (0, -signal.SIGINT, 128 + signal.SIGINT) or not results.is_file():
                raise RuntimeError(f'Experiment failed. See {directory / "launch.log"}')
            with results.open(newline='') as stream:
                if not any(row['record_type'] == 'coverage' for row in csv.DictReader(stream)):
                    raise RuntimeError(f'No coverage samples were recorded. See {directory / "launch.log"}')

    def run(self, condition=None):
        self.output_directory.mkdir(parents=True, exist_ok=True)
        batch_directory = Path(mkdtemp(prefix='batch_', dir=self.output_directory))
        for name in (condition,) if condition else self.conditions:
            self.repeat_experiment(name, batch_directory)
        return batch_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--duration', type=float, default=180.0, help='Seconds per trial')
    parser.add_argument('--output-directory', default='results/data')
    parser.add_argument('--condition', choices=tuple(ExperimentRunner().conditions))
    parser.add_argument('--coverage-target', type=float, default=90.0)
    parser.add_argument('--estimated-maze-area-m2', type=float, default=14.0)
    parser.add_argument('--robot-radius-m', type=float, default=0.10)
    args = vars(parser.parse_args())
    condition = args.pop('condition')
    try:
        print(ExperimentRunner(**args).run(condition))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
