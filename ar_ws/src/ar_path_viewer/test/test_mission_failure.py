"""A Nav2 abort is a bounded notice, never inferred terminal mission proof."""
from types import SimpleNamespace
import threading
import time

import numpy as np

from ar_path_viewer.costmap_alerts import CostmapAlert
from ar_path_viewer.mission_failure import (
    FailureResult,
    NavigationFailureDisplayGate,
)
from ar_path_viewer.navigation_notice import NavigationNoticeGate
from ar_path_viewer.odometry_distance import SessionOdomTravelDistanceMeter
from ar_path_viewer.operator_ui import MissionDisplay, STATUSES
from ar_path_viewer.rendering import render_frame
from ar_path_viewer.waypoint_progress import WaypointGoalView


NODE = 'koko_waypoint_follower'
ABORT = '[WP:12] Nav2 aborted the waypoint: error_code=208 error_msg='
SKIP = ('[WP:12] Skipping failed waypoint and continuing to next waypoint '
        '(stop_on_failure=false)')
VIEW = WaypointGoalView('a' * 64, 11, 12, 'to_pose', 7, 100., 1, 24)


def _log(name, text, level, stamp):
    sec = int(stamp)
    return SimpleNamespace(
        name=name, msg=text, level=level,
        stamp=SimpleNamespace(sec=sec, nanosec=int((stamp - sec) * 1e9)),
    )


def _model(clock):
    progress = SimpleNamespace(current_view=VIEW, timeout_sec=2.5)
    return SimpleNamespace(
        _navigation_notice=NavigationNoticeGate(clock=clock),
        _handoff_follower_name=NODE,
        _operation_mode='autonomous', _map_transition_pending=False,
        _route_completion=None, _mission_started_monotonic=1.,
        _autonomous_session_identity=(VIEW.route_sha256, VIEW.waypoint_count),
        _waypoint_progress_gate=progress, _handoff_notice=None,
        _crosswalk_wait=None, _last_verified_final_goal=None,
        _ros_now_sec=lambda: 100.2,
    )


def _viewer_class():
    from ar_path_viewer.viewer_node import ArPathViewerNode
    return ArPathViewerNode


def _emit(model, name, text, level, stamp):
    _viewer_class()._on_follower_log(model, _log(name, text, level, stamp))


def test_abort_cancel_then_process_exit_cannot_latch_terminal_result():
    now = [0.]
    model = _model(lambda: now[0])
    _emit(model, NODE, ABORT, 40, 100.1)
    assert _viewer_class()._navigation_status_for_frame(model)[1] == ('PLANNER FAILED',)
    _emit(model, 'bt_navigator', 'Goal canceled', 20, 100.2)
    # There is intentionally no process/node monitor.  A later SIGKILL has no
    # authenticated mission meaning and cannot freeze MISSION/ODOM/TIME.
    assert _viewer_class()._navigation_status_for_frame(model) == (None, ())
    assert model._route_completion is None


def test_abort_sigkill_without_terminal_contract_remains_bounded_notice():
    now = [0.]
    model = _model(lambda: now[0])
    _emit(model, NODE, ABORT, 40, 100.1)
    assert model._route_completion is None
    now[0] = 8.1
    assert _viewer_class()._navigation_status_for_frame(model) == (None, ())
    assert model._route_completion is None


def test_large_display_boundary_is_reversible_and_never_freezes_result():
    now = [0.]
    gate = NavigationFailureDisplayGate(clock=lambda: now[0])
    context = (VIEW.route_sha256, VIEW.waypoint_count, VIEW.goal_generation,
               VIEW.next_index, VIEW.next_number)
    evidence = (100.1, 'PLANNER FAILED', context)
    kwargs = dict(physically_stopped=True, follower_stopped=True)
    assert gate.update(evidence, context, **kwargs) is None
    now[0] = 19.999
    assert gate.update(evidence, context, **kwargs) is None
    now[0] = 20.0
    display = gate.update(evidence, context, **kwargs)
    assert display.reason == 'PLANNER FAILED'
    # Recovery/motion removes it immediately; it is not a latched result.
    assert gate.update(evidence, context, physically_stopped=False,
                       follower_stopped=True) is None
    now[0] = 40.0
    assert gate.update(evidence, context, **kwargs) is None


def test_large_display_resets_on_retry_cause_goal_data_loss_and_clock_reverse():
    now = [0.]
    gate = NavigationFailureDisplayGate(clock=lambda: now[0])
    context = (VIEW.route_sha256, VIEW.waypoint_count, VIEW.goal_generation,
               VIEW.next_index, VIEW.next_number)
    first = (100.1, 'PLANNER FAILED', context)
    valid = dict(physically_stopped=True, follower_stopped=True)
    gate.update(first, context, **valid)
    now[0] = 19.9
    assert gate.update(None, context, **valid) is None
    gate.update(first, context, **valid)
    now[0] = 39.8
    assert gate.update((101., 'CONTROLLER FAILED', context), context, **valid) is None
    now[0] = 59.7
    assert gate.update((101., 'CONTROLLER FAILED', context),
                       context, **valid) is None
    next_context = (*context[:2], context[2] + 1, context[3] + 1,
                    context[4] + 1)
    assert gate.update((101., 'CONTROLLER FAILED', context),
                       next_context, **valid) is None
    now[0] = 1.0  # monotonic/ROS playback reset: never inherit the timer.
    assert gate.update(first, context, **valid) is None


def test_large_display_excludes_normal_wait_recovery_and_unknown_stop():
    gate = NavigationFailureDisplayGate(clock=lambda: 100.)
    context = (VIEW.route_sha256, VIEW.waypoint_count, VIEW.goal_generation,
               VIEW.next_index, VIEW.next_number)
    evidence = (100.1, 'NAVIGATION FAILED', context)
    assert gate.update(evidence, context, physically_stopped=True,
                       follower_stopped=False, immediate=True) is None
    assert gate.update(evidence, context, physically_stopped=True,
                       follower_stopped=True, excluded=True,
                       immediate=True) is None


def test_transient_large_panel_does_not_require_finished_mission_or_hide_hazard():
    from ar_path_viewer.mission_failure import NavigationFailureDisplay
    display = NavigationFailureDisplay('CONTROLLER FAILED', 100.1, 20.)
    live_mission = MissionDisplay(
        passed=3, total=20, next_number=4, odom_distance_m=8.2,
        elapsed_sec=55., finished=False, failed=False,
    )
    image = np.zeros((480, 640, 3), np.uint8)
    large = render_frame(
        image, [], 'NAVIGATION HOLD', mission_display=live_mission,
        navigation_failure_display=display, debug_overlay=False,
    )
    assert np.count_nonzero(large[168:312, 90:550]) > 3000
    assert np.count_nonzero(large[400:478, 8:338]) > 1000
    warning = CostmapAlert('LETHAL', 'nearby', 'nearest_lethal_m=0.2')
    warned = render_frame(
        image, [], 'NAVIGATION HOLD', mission_display=live_mission,
        navigation_failure_display=display, costmap_alert=warning,
        debug_overlay=False,
    )
    assert np.array_equal(warned[210:312, 90:550], image[210:312, 90:550])


def test_abort_retry_and_skip_never_create_terminal_result():
    model = _model(lambda: 0.)
    _emit(model, NODE, ABORT, 40, 100.1)
    _emit(model, NODE, 'Section failed; retrying the next waypoint alone', 30, 100.2)
    assert _viewer_class()._navigation_status_for_frame(model) == (None, ())
    assert model._route_completion is None
    _emit(model, NODE, ABORT, 40, 100.3)
    _emit(model, NODE, SKIP, 30, 100.4)
    assert _viewer_class()._navigation_status_for_frame(model)[1] == ('WP SKIPPED',)
    assert model._route_completion is None


def test_failed_card_path_is_reserved_for_future_authenticated_contract():
    meter = SessionOdomTravelDistanceMeter()
    meter.observe(0., 0., 1.)
    meter.observe(.1, 0., 1.1)
    logs = []
    model = SimpleNamespace(
        _travel_session_lock=threading.RLock(), _route_completion=None,
        _map_transition_pending=False,
        _autonomous_session_identity=(VIEW.route_sha256, VIEW.waypoint_count),
        _mission_start_index=2, _mission_started_monotonic=time.monotonic() - 10.,
        _waypoint_progress_gate=SimpleNamespace(current_view=VIEW),
        _session_distance_meter=meter, _ros_now_sec=lambda: 100.1,
        _log_info=logs.append,
    )
    _viewer_class()._latch_mission_failure(
        model, FailureResult(VIEW, 'PLANNER FAILED', 100.1)
    )
    frozen = model._route_completion
    assert frozen['failed'] and frozen['waypoint_number'] == 12
    meter.observe(.2, 0., 1.2)
    assert meter.live_snapshot() == frozen['distance']
    assert logs[-1].startswith('route_failure_latched ')


def test_reserved_failed_card_remains_distinct_and_warning_safe():
    assert STATUSES['NAVIGATION FAILED'].level == 'red'
    mission = MissionDisplay(
        passed=11, total=24, next_number=12, odom_distance_m=405.8,
        elapsed_sec=1690., finished=True, failed=True,
        failure_reason='PLANNER FAILED',
    )
    image = np.zeros((480, 640, 3), np.uint8)
    kwargs = dict(
        navigation_status='NAVIGATION FAILED', mission_display=mission,
        debug_overlay=False,
    )
    large = render_frame(image, [], 'NAVIGATION HOLD', **kwargs)
    small = render_frame(
        image, [], 'NAVIGATION HOLD', route_completion_panel=False, **kwargs,
    )
    assert np.count_nonzero(large[170:310, 90:550]) > 3000
    assert np.array_equal(small[170:310, 90:550], image[170:310, 90:550])
    assert np.count_nonzero(small[400:478, 8:338]) > 1000
    warning = CostmapAlert('LETHAL', 'nearby', 'nearest_lethal_m=0.2')
    warned = render_frame(
        image, [], 'NAVIGATION HOLD', costmap_alert=warning, **kwargs,
    )
    assert np.array_equal(warned[210:310, 90:550], image[210:310, 90:550])
    assert np.array_equal(warned[400:478, 8:338], small[400:478, 8:338])
    mapping = render_frame(
        image, [], 'MAPPING READY', operation_mode='manual_mapping', **kwargs,
    )
    assert np.array_equal(mapping[170:310, 90:550], image[170:310, 90:550])


def test_ros_clock_stop_episode_and_gap_are_independent_of_banner_lifetime():
    context = (VIEW.route_sha256, VIEW.waypoint_count, VIEW.goal_generation,
               VIEW.next_index, VIEW.next_number)
    evidence = (100., 'PLANNER FAILED', context)
    gate = NavigationFailureDisplayGate()
    valid = dict(physically_stopped=True, follower_stopped=True,
                 stop_episode=5., max_gap_sec=.75, start_window_sec=8.)
    for tick in range(40):
        assert gate.update(evidence, context, now=100. + tick * .5, **valid) is None
    assert gate.update(evidence, context, now=119.999, **valid) is None
    # Same ROS time (paused playback) cannot advance the timer.
    assert gate.update(evidence, context, now=119.999, **valid) is None
    assert gate.update(evidence, context, now=120., **valid).reason == 'PLANNER FAILED'
    # The source stop episode changed while no camera frame was drawn.
    assert gate.update(evidence, context, now=120.1,
                       **dict(valid, stop_episode=7.)) is None
    assert gate.update(evidence, context, now=120.2, **valid) is None


def test_handoff_immediate_only_with_committed_fault_evidence():
    context = (VIEW.route_sha256, VIEW.waypoint_count, VIEW.goal_generation,
               VIEW.next_index, VIEW.next_number)
    valid = dict(physically_stopped=True, follower_stopped=True, immediate=True)
    for reason in ('MAP SWITCH FAILED', 'ELEVATOR FAULT'):
        gate = NavigationFailureDisplayGate()
        assert gate.update((100., reason, context), context, now=101., **valid).reason == reason
    gate = NavigationFailureDisplayGate()
    assert gate.update((100., 'CONTROLLER FAILED', context), context,
                       now=101., **valid) is None


def test_viewer_production_large_warning_keeps_mission_live_and_recovers():
    from dataclasses import replace
    now = [100.]
    model = _model(lambda: now[0])
    model._ros_now_sec = lambda: now[0]
    model._navigation_failure_display = NavigationFailureDisplayGate()
    model._stop_motion_gate = SimpleNamespace(stale_sec=.35, candidate_since=1.,
                                             is_stopped=lambda: True)
    model._waypoint_progress_gate.failure_evidence = lambda t: (
        replace(VIEW, stamp_sec=t), 'STOPPED')
    model._waypoint_progress_gate.wait_evidence = model._waypoint_progress_gate.failure_evidence
    _emit(model, NODE, ABORT, 40, 100.)
    assert model._navigation_notice.failure_snapshot((VIEW.route_sha256, 24, 7, 11, 12)) is not None
    for i in range(41):
        now[0] = 100. + .5 * i
        model._stop_last_stamp = now[0]
        display = _viewer_class()._navigation_failure_for_frame(model, True)
        assert (display is not None) == (i == 40)
        assert model._route_completion is None
    now[0] += .1
    model._stop_last_stamp = now[0]
    _emit(model, 'bt_navigator', 'Received goal preemption request', 20, now[0])
    assert _viewer_class()._navigation_failure_for_frame(model, True) is None
    assert model._route_completion is None


def test_viewer_bound_map_fault_can_use_positive_terminal_evidence_across_barrier():
    from ar_path_viewer.handoff_notice import HandoffNoticeGate
    from dataclasses import replace
    now = [100.]
    model = _model(lambda: now[0])
    model._ros_now_sec = lambda: now[0]
    model._navigation_failure_display = NavigationFailureDisplayGate()
    model._handoff_notice = HandoffNoticeGate(clock=lambda: now[0])
    model._stop_motion_gate = SimpleNamespace(stale_sec=.35, candidate_since=1.,
                                             is_stopped=lambda: True)
    context = (VIEW.route_sha256, 24, 7, 11, 12)
    model._waypoint_progress_gate.current_view = replace(VIEW, stamp_sec=100.)
    _emit(model, NODE, 'Stopped at map boundary; switching to atc4', 20, 100.)
    model._map_transition_pending = True
    model._map_failure_context = (context, 100.)
    model._waypoint_progress_gate.current_view = None
    now[0] = 137.
    _emit(model, NODE, 'Map switch failed: timeout. Navigation is held stopped; '
          'check the map/localization and restart waypoint following.', 40, 137.)
    token = model._handoff_notice.snapshot()
    model._handoff_notice.mark_drawn(token, token[1])
    model._stop_last_stamp = 137.
    assert _viewer_class()._navigation_failure_for_frame(model, True) is None
    now[0] = 139.
    model._stop_last_stamp = 139.
    assert model._handoff_notice.snapshot() is None
    display = _viewer_class()._navigation_failure_for_frame(model, True)
    assert display is not None and display.reason == 'MAP SWITCH FAILED'
    assert model._route_completion is None
    model._map_transition_pending = False
    assert _viewer_class()._navigation_failure_for_frame(model, True) is None
