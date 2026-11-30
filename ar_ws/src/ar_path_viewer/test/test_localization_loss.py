"""Positive localization loss evidence and the separate failure display."""
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest

from ar_path_viewer.localization_loss import LocalizationLossGate
from ar_path_viewer.localization_monitor import (
    AmclObservation, LocalizationStatus, LocalizationThresholds,
)
from ar_path_viewer.mission_failure import NavigationFailureDisplayGate
from ar_path_viewer.navigation_notice import NavigationNoticeGate
from ar_path_viewer.operator_ui import select_status
from ar_path_viewer.rendering import render_frame


CONTEXT = ('a' * 64, 253, 7, 11, 12)
OTHER = (*CONTEXT[:2], 8, 12, 13)
LIMITS = LocalizationThresholds()
GOOD = LocalizationStatus('LOCALIZATION OK', 'stable', True, 1)
BAD = LocalizationStatus('LOCALIZATION UNSTABLE',
                         'AMCL position uncertainty too high: sigma=1.4m', False, 2)
STALE = LocalizationStatus('LOCALIZATION UNSTABLE', 'AMCL reception stale: age=8s', False, 3)
START = ('GridBased plugin failed to plan from (2.00, 0.00) to (4.00, 0.00): '
         '"Start Coordinates of(2.000000, 0.000000) was outside bounds"')


def sample(gate, stamp, map_x, odom_x, status=BAD, *, context=CONTEXT,
           odom_epoch=1, skew=0.01, frame='map', valid_odom=True, now=None):
    pose = AmclObservation(map_x, 0., 0., (0.,) * 36, frame, stamp)
    odom = (stamp - skew, odom_x, 0., odom_epoch) if valid_odom else None
    gate.observe(context, pose, status, odom, stamp + .02 if now is None else now, LIMITS)


def loss_gate():
    gate = LocalizationLossGate()
    sample(gate, 100., 0., 0., GOOD)
    sample(gate, 101., 2., 0.)
    sample(gate, 102., 2.1, 0.)
    return gate


def test_fresh_disagreement_is_loss_not_merely_sustained_bad_quality():
    gate = LocalizationLossGate()
    sample(gate, 100., 0., 0., GOOD)
    for i in range(1, 40):
        sample(gate, 100. + i, 0., 0.)
    assert gate.snapshot(CONTEXT, 139.1) is None
    sample(gate, 140., 2., 0.)
    assert gate.snapshot(CONTEXT, 140.1) is None
    sample(gate, 141., 2.1, 0.)
    assert gate.snapshot(CONTEXT, 141.1).fresh
    assert select_status(('LOCALIZATION UNSTABLE', 'LOCALIZATION LOST')) == 'LOCALIZATION LOST'


@pytest.mark.parametrize('case', ['moving', 'no_odom', 'epoch', 'stale', 'frame', 'new_goal', 'startup'])
def test_disagreement_needs_current_independent_quality_and_motion_evidence(case):
    gate = LocalizationLossGate()
    if case != 'startup':
        sample(gate, 100., 0., 0., GOOD)
    kwargs = {}
    status = BAD
    if case == 'no_odom':
        kwargs['valid_odom'] = False
    if case == 'epoch':
        kwargs['odom_epoch'] = 2
    if case == 'frame':
        kwargs['frame'] = 'odom'
    if case == 'stale':
        status = STALE
    if case == 'new_goal':
        kwargs['context'] = OTHER
    for t, x in ((101., 2.), (102., 2.1)):
        sample(gate, t, x, x if case == 'moving' else 0., status, **kwargs)
    assert gate.snapshot(kwargs.get('context', CONTEXT), 102.1) is None


def test_planner_start_not_goal_and_not_reference_planner():
    gate = LocalizationLossGate()
    sample(gate, 100., 2., 0., GOOD)
    sample(gate, 101., 2., 0.)
    for name, msg in [('planner_server', START.replace('Start Coordinates', 'Goal Coordinates')),
                      ('ar_reference/planner_server', START),
                      ('planner_server', START.replace('2.000000', '8.000000'))]:
        gate.planner_start_outside(name, msg, 30, 101.1, 101.2, CONTEXT, LIMITS)
        assert gate.snapshot(CONTEXT, 101.2) is None
    gate.planner_start_outside('planner_server', START, 30, 101.1, 101.2, CONTEXT, LIMITS)
    assert gate.snapshot(CONTEXT, 101.2).fresh


def test_data_loss_and_recovery_are_distinct_and_no_old_goal_inheritance():
    gate = loss_gate()
    assert gate.snapshot(CONTEXT, 102.1).fresh
    assert not gate.snapshot(CONTEXT, 105.1).fresh
    sample(gate, 106., 2.1, 0.)
    assert not gate.snapshot(CONTEXT, 106.1).fresh
    sample(gate, 107., 0., 0., GOOD)
    assert gate.snapshot(CONTEXT, 107.1) is None
    gate = loss_gate()
    assert gate.snapshot(OTHER, 102.1) is None
    gate.reset(102.2)  # positive initial pose or map boundary
    sample(gate, 102.3, 10., 0.)
    sample(gate, 102.4, 20., 0.)
    assert gate.snapshot(CONTEXT, 102.5) is None


def test_late_sample_clock_reverse_and_malformed_planner_are_not_loss():
    gate = loss_gate()
    sample(gate, 101.9, 2.1, 0., now=102.3)
    assert not gate.snapshot(CONTEXT, 102.4).fresh
    assert gate.snapshot(CONTEXT, 90.) is None
    sample(gate, 91., 0., 0., GOOD)
    sample(gate, 92., 0., 0.)
    gate.planner_start_outside('planner_server', START.replace('2.000000', '-'),
                               30, 92.1, 92.2, CONTEXT, LIMITS)
    assert gate.snapshot(CONTEXT, 92.2) is None


def test_loss_only_refines_correlated_abort_and_preserves_independent_fault():
    gate = loss_gate()
    assert gate.related_failure(None, CONTEXT, 102.1) is None
    assert gate.related_failure((100., 'PLANNER FAILED', CONTEXT), CONTEXT, 102.1) is None
    assert gate.related_failure((102.1, 'CONTROLLER FAILED', CONTEXT), CONTEXT, 102.2) is None
    assert gate.related_failure((102.1, 'PLANNER FAILED', CONTEXT), CONTEXT, 102.2).fresh


def test_actual_viewer_production_path_reaches_large_loss_and_keeps_mission_live():
    # Same production methods as test_mission_failure.py; requires ROS on dev PC.
    from ar_path_viewer.viewer_node import ArPathViewerNode
    from ar_path_viewer.waypoint_progress import WaypointGoalView

    now = [102.2]
    view = WaypointGoalView(CONTEXT[0], 11, 12, 'to_pose', 7, now[0], 1, 253)
    progress = SimpleNamespace(timeout_sec=2.5, current_view=view)
    progress.failure_evidence = lambda t: (replace(view, stamp_sec=t), 'STOPPED')
    progress.wait_evidence = progress.failure_evidence
    notice = NavigationNoticeGate(clock=lambda: now[0])
    model = SimpleNamespace(
        _navigation_notice=notice, _handoff_notice=None, _operation_mode='autonomous',
        _route_completion=None, _mission_started_monotonic=1.,
        _autonomous_session_identity=CONTEXT[:2], _waypoint_progress_gate=progress,
        _ros_now_sec=lambda: now[0], _navigation_failure_display=NavigationFailureDisplayGate(),
        _stop_motion_gate=SimpleNamespace(stale_sec=.35, candidate_since=1.,
                                          is_stopped=lambda: True),
        _stop_last_stamp=now[0], _localization_loss=loss_gate(),
    )
    assert 'LOCALIZATION LOST' in ArPathViewerNode._navigation_status_for_frame(model)[1]
    assert ArPathViewerNode._navigation_failure_for_frame(model, True) is None
    notice.observe('koko_waypoint_follower', '[WP:12] Nav2 aborted the waypoint',
                   40, now[0], now[0], 'koko_waypoint_follower', CONTEXT, 102.)
    for i in range(41):
        now[0] = 102.2 + i * .5
        model._stop_last_stamp = now[0]
        if i:
            sample(model._localization_loss, now[0] - .02, 2.1, 0.)
        display = ArPathViewerNode._navigation_failure_for_frame(model, True)
        assert (display is not None) == (i == 40)
        assert model._route_completion is None
    assert display.reason == 'LOCALIZATION LOST'
    now[0] += .1
    model._stop_last_stamp = now[0]
    sample(model._localization_loss, now[0] - .02, 0., 0., GOOD)
    assert ArPathViewerNode._navigation_failure_for_frame(model, True).reason == 'NAVIGATION FAILED'
    notice.discard_failure()
    assert ArPathViewerNode._navigation_failure_for_frame(model, True) is None


def test_large_loss_render_removes_duplicate_but_preserves_danger():
    from ar_path_viewer.mission_failure import NavigationFailureDisplay
    from ar_path_viewer.costmap_alerts import CostmapAlert
    image = np.zeros((480, 640, 3), np.uint8)
    failure = NavigationFailureDisplay('LOCALIZATION LOST', 102., 20.)
    large = render_frame(image, [], 'LOCALIZATION UNSTABLE',
                         navigation_failure_display=failure,
                         operator_statuses=('LOCALIZATION LOST',), debug_overlay=False)
    hazard = render_frame(image, [], 'LOCALIZATION UNSTABLE',
                          navigation_failure_display=failure,
                          operator_statuses=('LOCALIZATION LOST',), debug_overlay=False,
                          costmap_alert=CostmapAlert('LETHAL', 'nearby', 'nearest_lethal_m=0.2'))
    assert np.count_nonzero(large[200:310, 90:550]) > 3000
    assert np.count_nonzero(hazard[104:203, 10:475]) > 3000
