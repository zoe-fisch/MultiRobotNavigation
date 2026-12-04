"""Summarize and plot exploration measurements from one experiment batch."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
import numpy as np


class ResultsAnalyzer:
    def __init__(self, data_directory='results/data'):
        self.data_directory = Path(data_directory)
        self.output_directory = self.data_directory / 'analysis'

    def load_results(self, filename):
        with (self.data_directory / filename).open(newline='') as stream:
            return list(csv.DictReader(stream))

    def load_datasets(self):
        datasets = {}
        for metadata_path in sorted(self.data_directory.glob('*/run_*/metadata.json')):
            directory = metadata_path.parent
            filename = directory / 'exploration.csv'
            if not filename.exists():
                continue
            metadata = json.loads(metadata_path.read_text())
            rows = self.load_results(filename.relative_to(self.data_directory))
            if not any(row['record_type'] == 'coverage' for row in rows):
                continue
            datasets.setdefault(metadata['condition'], []).append((directory, rows))
        return datasets

    def save_figure(self, figure, filename):
        figure.savefig(self.output_directory / filename, dpi=150, bbox_inches='tight')
        plt.close(figure)

    def compare_coverage(self, datasets):
        figure, axes = plt.subplots(figsize=(8, 5))
        for condition, runs in datasets.items():
            for index, (_, rows) in enumerate(runs):
                samples = [row for row in rows if row['record_type'] == 'coverage']
                axes.plot([float(row['elapsed_seconds']) for row in samples],
                          [float(row['coverage_percent']) for row in samples],
                          alpha=0.55, color=f'C{list(datasets).index(condition)}',
                          label=condition if index == 0 else None)
        axes.set(xlabel='Elapsed time (s)', ylabel='Coverage (%)', ylim=(0, 105))
        axes.legend()
        self.save_figure(figure, 'coverage.png')

    def plot_comparison(self, series, ylabel, filename):
        figure, axes = plt.subplots(figsize=(8, 5))
        for index, (condition, values) in enumerate(series.items()):
            if values:
                axes.bar(index, np.mean(values), yerr=np.std(values), capsize=4)
            else:
                axes.annotate('No data', (index, 0), xytext=(0, 5), textcoords='offset points', ha='center')
        axes.set_xticks(range(len(series)), [name.replace('_', '\n') for name in series])
        axes.set(ylabel=ylabel)
        self.save_figure(figure, filename)

    def plot_trajectories(self, datasets):
        for condition, runs in datasets.items():
            for directory, rows in runs:
                figure, axes = plt.subplots(figsize=(6, 6))
                map_path = directory / 'reference_map.json'
                if not map_path.exists():
                    map_path = directory / 'shared_map.json'
                if map_path.exists():
                    grid = json.loads(map_path.read_text())
                    cells = np.asarray(grid['data']).reshape(grid['height'], grid['width'])
                    x, y, yaw = grid['origin']
                    resolution = grid['resolution']
                    transform = Affine2D().rotate(yaw).translate(x, y)
                    axes.imshow(np.where(cells < 0, 50, cells), cmap='gray_r', origin='lower',
                                extent=(0, grid['width'] * resolution, 0, grid['height'] * resolution),
                                transform=transform + axes.transData, vmin=0, vmax=100)
                    corners = transform.transform([(0, 0), (grid['width'] * resolution, 0),
                                                   (0, grid['height'] * resolution),
                                                   (grid['width'] * resolution, grid['height'] * resolution)])
                    axes.set_xlim(min(corners[:, 0]), max(corners[:, 0]))
                    axes.set_ylim(min(corners[:, 1]), max(corners[:, 1]))
                poses = [row for row in rows if row['record_type'] == 'pose']
                for robot in sorted({row['robot_id'] for row in poses}):
                    trajectory = [row for row in poses if row['robot_id'] == robot]
                    axes.plot([float(row['x']) for row in trajectory], [float(row['y']) for row in trajectory],
                              label=robot)
                if poses:
                    axes.legend()
                axes.set(xlabel='Shared x (m)', ylabel='Shared y (m)', aspect='equal')
                self.save_figure(figure, f'{condition}_{directory.name}_trajectories.png')

    def generate_all_graphs(self):
        datasets = self.load_datasets()
        if not datasets:
            raise ValueError('No completed runs found. Pass the batch directory printed by run_experiments.py')
        self.output_directory.mkdir(parents=True, exist_ok=True)
        distances, times, accuracy = {}, {}, {}
        with (self.output_directory / 'summary.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['condition', 'runs', 'target_reached', 'target_not_reached',
                             'mean_time_s', 'std_time_s', 'mean_distance_m', 'std_distance_m',
                             'map_accuracy_runs', 'mean_map_accuracy_percent', 'std_map_accuracy_percent'])
            for condition, runs in datasets.items():
                targets = [row for _, rows in runs for row in rows
                           if row['record_type'] == 'coverage_target' and row['target_reached'].lower() == 'true']
                times[condition] = [float(row['elapsed_seconds']) for row in targets]
                distances[condition] = [float(row['distance_m']) for row in targets]
                accuracy[condition] = []
                for directory, _ in runs:
                    comparison = directory / 'map_accuracy.json'
                    if comparison.exists():
                        values = json.loads(comparison.read_text())
                        if values['known_reference_cells'] > values['unmapped_cells']:
                            accuracy[condition].append(values['label_accuracy_percent'])

                def stats(values):
                    return (np.mean(values), np.std(values)) if values else ('', '')

                writer.writerow([condition, len(runs), len(targets), len(runs) - len(targets),
                                 *stats(times[condition]), *stats(distances[condition]),
                                 len(accuracy[condition]), *stats(accuracy[condition])])

        self.compare_coverage(datasets)
        self.plot_comparison(distances, 'Distance to target (m)', 'distance.png')
        self.plot_comparison(times, 'Time to target (s)', 'completion_time.png')
        self.plot_comparison(accuracy, 'Map label accuracy (%)', 'map_accuracy.png')
        self.plot_trajectories(datasets)
        return self.output_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch_directory')
    args = parser.parse_args()
    try:
        print(ResultsAnalyzer(args.batch_directory).generate_all_graphs())
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
