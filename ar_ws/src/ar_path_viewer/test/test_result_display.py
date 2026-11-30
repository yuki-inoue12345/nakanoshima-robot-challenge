"""Result UI evidence, persistence, progress and display-only contracts."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ar_path_viewer import rendering
from ar_path_viewer.costmap_alerts import CostmapAlert
from ar_path_viewer.mission_failure import NavigationFailureDisplay
from ar_path_viewer.operator_ui import MissionDisplay, OperatorUiRenderer
from ar_path_viewer.result_display import ArrivalEvidence, CompletionMotionGate


IDENTITY = ('a' * 64, 5)
NODE = 'koko_waypoint_follower'


def test_completion_persists_indefinitely_without_motion():
    gate = CompletionMotionGate()
    result = {'completed_ros_sec': 100.0, 'elapsed_sec': 30.0}
    for stamp in (100.1, 600.0, 1000.0):
        gate.observe(result, moving=False, stamp=stamp, now=stamp)
        assert not gate.dismissed(result)
    gate.observe(result, moving=None, stamp=None, now=2000.0)
    assert not gate.dismissed(result)
    assert result == {'completed_ros_sec': 100.0, 'elapsed_sec': 30.0}


def test_motion_boundary_and_new_result_identity():
    gate = CompletionMotionGate()
    result = {'completed_ros_sec': 100.0}
    for stamp in (100.125, 100.375, 100.625, 100.875, 101.124):
        gate.observe(result, moving=True, stamp=stamp, now=stamp)
        assert not gate.dismissed(result)
    gate.observe(result, moving=True, stamp=101.125, now=101.125)
    assert gate.dismissed(result)
    gate.observe(result, moving=False, stamp=102.0, now=102.0)
    assert gate.dismissed(result)
    new_result = dict(result)
    assert not gate.dismissed(new_result)
    gate.observe(new_result, moving=False, stamp=102.1, now=102.1)
    assert not gate.dismissed(new_result)


@pytest.mark.parametrize('bad', ('stationary', 'stale', 'gap', 'duplicate', 'rewind', 'unknown'))
def test_motion_interruption_cannot_accumulate(bad):
    gate = CompletionMotionGate()
    result = {'completed_ros_sec': 100.0}
    for t in (100.125, 100.375, 100.625):
        gate.observe(result, moving=True, stamp=t, now=t)
    args = {
        'stationary': (False, 100.875, 100.875),
        'stale': (True, 100.875, 101.375),
        'gap': (True, 101.0, 101.0),
        'duplicate': (True, 100.625, 100.875),
        'rewind': (True, 100.5, 100.5),
        'unknown': (None, 100.875, 100.875),
    }[bad]
    gate.observe(result, moving=args[0], stamp=args[1], now=args[2])
    gate.observe(result, moving=True, stamp=101.125, now=101.125)
    assert not gate.dismissed(result)


def test_precompletion_samples_and_failed_result_never_dismiss():
    gate = CompletionMotionGate()
    result = {'completed_ros_sec': 100.0}
    for t in (99.0, 99.25, 99.5, 99.75, 100.0):
        gate.observe(result, moving=True, stamp=t, now=t)
    assert not gate.dismissed(result)
    failed = {'completed_ros_sec': 100.0, 'failed': True}
    for i in range(10):
        t = 100.25 + i * .25
        gate.observe(failed, moving=True, stamp=t, now=t)
    assert not gate.dismissed(failed)


def test_arrival_summary_distinguishes_skip_progress_and_final_success():
    evidence = ArrivalEvidence()
    evidence.reset(IDENTITY, 2)
    evidence.goal(IDENTITY, 2, 23, 10, 100.0)
    evidence.observe(NODE, '[WP:23] threshold reached at 0.50 m', 20,
                     100.1, 100.2, NODE, IDENTITY)
    evidence.goal(IDENTITY, 3, 24, 11, 100.3)
    evidence.observe(NODE, '[WP:24] Skipping failed waypoint and continuing to next waypoint (stop_on_failure=false)',
                     30, 100.4, 100.5, NODE, IDENTITY)
    evidence.goal(IDENTITY, 4, 25, 12, 100.6)
    assert evidence.summary(IDENTITY).reached == 1
    assert not evidence.summary(IDENTITY).exact
    final = evidence.summary(IDENTITY, complete=True, final_index=4)
    assert final.reached == 2 and final.exact


def test_arrival_late_duplicate_other_node_and_missing_logs():
    evidence = ArrivalEvidence()
    evidence.reset(IDENTITY, 0)
    evidence.goal(IDENTITY, 0, 11, 10, 100.0)
    evidence.goal(IDENTITY, 1, 12, 11, 100.5)
    for _ in range(2):
        evidence.observe(NODE, '[WP:11] reached by Nav2', 20,
                         100.4, 100.6, NODE, IDENTITY)
    evidence.observe('other_node', '[WP:12] reached by Nav2', 20,
                     100.6, 100.7, NODE, IDENTITY)
    evidence.observe(NODE, '[WP:12] reached by Nav2', 20,
                     99.9, 100.7, NODE, IDENTITY)
    assert evidence.summary(IDENTITY).reached == 1
    assert not evidence.summary(IDENTITY, complete=True, final_index=4).exact
    evidence.reset(IDENTITY, 0)
    evidence.goal(IDENTITY, 0, 11, 12, 101.0)
    evidence.observe(NODE, '[WP:11] reached by Nav2', 20,
                     100.4, 101.1, NODE, IDENTITY)
    assert evidence.summary(IDENTITY).reached == 0
    assert evidence.summary(('b' * 64, 5)) is None


def test_arrival_clock_rewind_discards_previous_evidence():
    evidence = ArrivalEvidence()
    evidence.reset(IDENTITY, 0)
    evidence.goal(IDENTITY, 0, 1, 10, 100.0)
    evidence.observe(NODE, '[WP:1] reached by Nav2', 20,
                     100.1, 100.2, NODE, IDENTITY)
    evidence.goal(IDENTITY, 0, 1, 10, 90.0)
    assert evidence.summary(IDENTITY).reached == 0


def test_large_cards_share_layout_and_show_reached_not_skips(monkeypatch):
    texts = []
    put = cv2.putText

    def capture(frame, text, *args, **kwargs):
        texts.append(text)
        return put(frame, text, *args, **kwargs)

    monkeypatch.setattr(cv2, 'putText', capture)
    labels = []
    localized = rendering.draw_localized_label

    def capture_label(canvas, rectangle, japanese, fallback, *args):
        labels.append((japanese, fallback))
        return localized(canvas, rectangle, japanese, fallback, *args)

    monkeypatch.setattr(rendering, 'draw_localized_label', capture_label)
    rendering._result_card.cache_clear()
    image = np.zeros((480, 640, 3), np.uint8)
    mission = MissionDisplay(passed=5, total=5, reached=4, reached_exact=True,
                             odom_distance_m=12.5, elapsed_sec=48., finished=True)
    success = rendering.render_frame(image, [], 'NAVIGATION HOLD',
                                     navigation_status='ROUTE COMPLETE', mission_display=mission)
    assert '4 / 5 WP' in texts and '80%' in texts
    assert ('到達確認済み', 'CONFIRMED') not in labels
    assert 'WP PROGRESS  5 / 5 WP  |  100%' in texts
    assert '12.50 m' in texts and '00:48' in texts
    texts.clear()
    # Cache is independent of the input camera pixels.
    success2 = rendering.render_frame(image, [], 'NAVIGATION HOLD',
                                      navigation_status='ROUTE COMPLETE', mission_display=mission)
    assert np.array_equal(success, success2)
    assert '4 / 5 WP' not in texts
    failure = NavigationFailureDisplay('LOCALIZATION LOST', 100., 20., 44)
    live = replace(mission, passed=3, reached=2, reached_exact=False, finished=False,
                   next_number=99)
    texts.clear()
    red = rendering.render_frame(image, [], 'NAVIGATION HOLD', mission_display=live,
                                 navigation_failure_display=failure, robot_view_enabled=True,
                                 robot_view_expanded=True)
    assert '2 / 5 WP' in texts and '40%' in texts
    assert ('到達確認済み', 'CONFIRMED') in labels
    assert not any(text.startswith('>=') for text in texts)
    assert 'FAILED WP #44' in texts and 'FAILED WP #99' not in texts
    assert 'WP PROGRESS  3 / 5 WP  |  60%' in texts
    left, top, right, bottom = rendering._result_rect(image)
    assert red[top + 10, left + 10, 2] == 68  # result drawn above robot view
    assert bottom <= 349 and right <= 640
    warning = CostmapAlert('LETHAL', 'nearby', 'nearest_lethal_m=0.2')
    warned = rendering.render_frame(image, [], 'NAVIGATION HOLD', mission_display=live,
                                    navigation_failure_display=failure, costmap_alert=warning)
    assert np.array_equal(warned[210:310, 90:550], image[210:310, 90:550])
    rendering._result_card.cache_clear()


def test_compact_success_retains_arrival_and_progress(monkeypatch):
    renderer = OperatorUiRenderer()
    texts = []
    put = renderer._put

    def capture(card, text, *args, **kwargs):
        texts.append(text)
        return put(card, text, *args, **kwargs)

    monkeypatch.setattr(renderer, '_put', capture)
    from ar_path_viewer import operator_ui
    labels = []
    localized = operator_ui.draw_localized_label

    def capture_label(canvas, rectangle, japanese, fallback, *args):
        labels.append((japanese, fallback))
        return localized(canvas, rectangle, japanese, fallback, *args)

    monkeypatch.setattr(operator_ui, 'draw_localized_label', capture_label)
    frame = np.zeros((480, 640, 3), np.uint8)
    mission = MissionDisplay(passed=5, total=5, reached=4, reached_exact=False,
                             odom_distance_m=12.5, elapsed_sec=48., finished=True)
    renderer.draw_mission(frame, mission)
    assert ('到達確認済み', 'CONFIRMED WP') in labels
    assert '4 / 5 WP' in texts and '80%' in texts
    assert not any(text.startswith('>=') for text in texts)
    assert 'ROUTE COMPLETE | PROGRESS 100%' in texts
    assert 'ODOM 12.50 m' in texts and 'TIME 00:48' in texts
