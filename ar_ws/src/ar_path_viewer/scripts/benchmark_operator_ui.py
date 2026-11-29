#!/usr/bin/env python3
"""Repeatable render-only benchmark for the optional operator UI."""

import argparse
import json
import statistics
import time

import numpy as np

from ar_path_viewer.costmap_minimap import CostmapMinimap
from ar_path_viewer.operator_ui import MissionDisplay
from ar_path_viewer.rendering import render_frame


def _case(frames, *, operator_ui, expanded):
    image = np.full((480, 640, 3), 40, np.uint8)
    segments = [((100, 430), (320, 300)), ((320, 300), (500, 260))]
    random = np.random.default_rng(4)
    points = np.column_stack((
        random.uniform(-3, 3, 5000),
        random.uniform(-3, 3, 5000),
        np.zeros(5000),
    ))
    costs = random.choice(
        np.asarray((-1, 0, 70, 100), np.int16),
        5000, p=(0.1, 0.65, 0.2, 0.05),
    )
    minimap = CostmapMinimap(
        points, costs, np.asarray(((0, 0, 0), (2, 0, 0))), 60, 100
    )
    mission = MissionDisplay(4, 10, 5, 1.2, 8.4, False, 95.0)
    samples = []
    started = time.perf_counter()
    for _ in range(frames):
        frame_started = time.perf_counter()
        render_frame(
            image, segments, 'ACTIVE',
            robot_view_enabled=True,
            robot_view_expanded=expanded,
            costmap_minimap=minimap if expanded else None,
            mission_display=mission if operator_ui else None,
            operator_statuses=('NO PATH',) if operator_ui else (),
        )
        samples.append((time.perf_counter() - frame_started) * 1000.0)
    elapsed = time.perf_counter() - started
    samples.sort()
    return {
        'frames': frames,
        'fps': frames / elapsed,
        'mean_ms': statistics.mean(samples),
        'p95_ms': samples[max(0, int(0.95 * frames) - 1)],
        'max_ms': samples[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames', type=int, default=1000)
    args = parser.parse_args()
    if args.frames < 10:
        raise SystemExit('--frames must be at least 10')
    print(json.dumps({
        'baseline_collapsed': _case(
            args.frames, operator_ui=False, expanded=False
        ),
        'operator_ui_collapsed': _case(
            args.frames, operator_ui=True, expanded=False
        ),
        'operator_ui_robot_view_expanded': _case(
            args.frames, operator_ui=True, expanded=True
        ),
        'scope': 'render-only synthetic; not NUC end-to-end FPS',
    }, indent=2))


if __name__ == '__main__':
    main()
