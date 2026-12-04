"""Dec. 4 terminal evidence and pixel regressions; no robot interfaces."""
import threading
import time
from types import SimpleNamespace

from ar_path_viewer.costmap_alerts import CostmapAlert, CostmapAlertHistory
from ar_path_viewer.handoff_notice import HandoffNoticeGate
from ar_path_viewer.localization_monitor import LocalizationWarning
from ar_path_viewer.mission_failure import FailureResult, NavigationFailureDisplayGate
from ar_path_viewer.navigation_notice import NavigationNoticeGate
from ar_path_viewer.odometry_distance import SessionOdomTravelDistanceMeter
from ar_path_viewer.operator_ui import MissionDisplay, StopDisplay
from ar_path_viewer.rendering import render_frame
from ar_path_viewer.viewer_node import ArPathViewerNode
from ar_path_viewer.waypoint_progress import WaypointGoalView

import numpy as np

import pytest

NODE = 'koko_waypoint_follower'
MISSING = ('Start the elevator node with the waypoint profile first; '
           'no next waypoint will be sent')
VIEW = WaypointGoalView('a' * 64, 9, 10, 'to_pose', 7, 100., 1, 10)
CONTEXT = (VIEW.route_sha256, 10, 7, 9, 10)


def test_missing_elevator_server_exact_bound_terminal_contract():
    """Bind the exact service-unavailable terminal log to its preceding request."""
    now = [0.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    gate.observe(NODE, '[WP:10] waiting for elevator cycle', 20,
                 100., 100., NODE, CONTEXT, 99.9)
    assert gate.snapshot() is None
    gate.observe(NODE, MISSING, 40, 108.05, 108.05, NODE, CONTEXT, 108.)
    token = gate.snapshot()
    assert token is not None and token[1] == 'ELEVATOR FAULT'
    gate.mark_drawn(token, token[1])
    now[0] = 2.
    assert gate.snapshot() is None
    assert gate.failure_snapshot(CONTEXT) == (108.05, 'ELEVATOR FAULT', CONTEXT)


@pytest.mark.parametrize('name,stamp,context', [
    ('other', 108.05, CONTEXT), (NODE, 99., CONTEXT),
    (NODE, 108.05, (*CONTEXT[:2], 8, 9, 10)),
])
def test_missing_server_cannot_bind_wrong_source_old_or_other_goal(name, stamp, context):
    """Reject a missing-server log without coherent source, age and goal."""
    now = [0.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    gate.observe(NODE, '[WP:10] waiting for elevator cycle', 20,
                 100., 100., NODE, CONTEXT, 99.9)
    gate.observe(name, MISSING, 40, stamp, 108.05, NODE, context, 108.)
    token = gate.snapshot()
    if token:
        gate.mark_drawn(token, token[1])
    now[0] = 3.
    gate.snapshot()
    assert gate.failure_snapshot(CONTEXT) is None


def test_failed_result_pixels_ignore_running_warnings_and_panel_dismissal():
    """Keep identical result pixels across 120 alternating live/history warnings."""
    image = np.full((480, 640, 3), 35, np.uint8)
    mission = MissionDisplay(passed=8, total=9, next_number=10,
                             odom_distance_m=24.3, elapsed_sec=180.,
                             finished=True, failed=True, failure_reason='ELEVATOR FAULT',
                             reached=8, reached_exact=True)
    kwargs = {'navigation_status': 'NAVIGATION FAILED', 'mission_display': mission,
              'stop_display': StopDisplay(4., 24.3), 'debug_overlay': False}
    expected = render_frame(image, [], 'NAVIGATION HOLD', **kwargs)
    for index in range(120):
        state = ('PATH STALE', 'REPLANNING', 'NAVIGATION HOLD', 'FRAME SYNC WAIT')[index % 4]
        alert = CostmapAlert('LETHAL', 'nearby', 'nearest_lethal_m=0.2')
        actual = render_frame(
            image, [((30, 450), (300, 300))], state, **kwargs,
            route_completion_panel=False,
            costmap_alert=alert if index % 2 else None,
            costmap_alert_history=CostmapAlertHistory(alert, .2, 'UNCONFIRMED'),
            localization_warning=LocalizationWarning('active', 'AMCL UPDATE STALE', ''),
            operator_statuses=('PATH STALE', 'ELEVATOR FAULT', 'LOCALIZATION UNSTABLE'),
            person_search_active=True,
        )
        np.testing.assert_array_equal(actual, expected)


def test_failure_latch_is_idempotent_and_new_verified_run_resets():
    """Freeze once and reset only on an accepted new active generation."""
    meter = SessionOdomTravelDistanceMeter()
    meter.observe(0., 0., 1.)
    meter.observe(.1, 0., 1.1)
    logs = []
    model = SimpleNamespace(
        _travel_session_lock=threading.Lock(), _route_completion=None,
        _map_transition_pending=False, _autonomous_session_identity=CONTEXT[:2],
        _mission_start_index=1, _mission_started_monotonic=time.monotonic() - 30.,
        _waypoint_progress_gate=SimpleNamespace(current_view=VIEW),
        _session_distance_meter=meter, _ros_now_sec=lambda: 108.05,
        _log_info=logs.append,
    )
    ArPathViewerNode._latch_mission_failure(model, FailureResult(VIEW, 'ELEVATOR FAULT', 108.05))
    frozen = dict(model._route_completion)
    meter.observe(.2, 0., 1.2)
    ArPathViewerNode._latch_mission_failure(model, FailureResult(VIEW, 'OTHER', 200.))
    assert model._route_completion == frozen
    assert all('route_completion_latched' not in line for line in logs)
    message = SimpleNamespace(route_sha256=VIEW.route_sha256, waypoint_count=10,
                              goal_generation=8, next_waypoint_index=0)
    ArPathViewerNode._update_autonomous_travel_session(model, message)
    assert model._route_completion is None


@pytest.mark.parametrize('fault', [
    MISSING, 'Elevator cycle failed: NG_SAFETY_STOP; no next waypoint will be sent',
])
def test_formal_fault_latches_without_waiting_for_obscured_banner(fault):
    """Do not infer failure during 90 seconds of waiting; consume positive proof."""
    from test_viewer_runtime_regression import make_viewer, reference_follower_message

    now = [100.]
    model = make_viewer()
    model._ros_now_sec = lambda: now[0]
    active = reference_follower_message(index=7, number=10, generation=10)
    ArPathViewerNode._on_reference_follower_state(model, active)
    model._session_distance_meter.observe(0., 0., 1.)
    model._session_distance_meter.observe(.1, 0., 1.1)
    model._handoff_notice = HandoffNoticeGate(clock=lambda: now[0])
    model._navigation_notice = NavigationNoticeGate(clock=lambda: now[0])
    model._navigation_failure_display = NavigationFailureDisplayGate()
    model._stop_motion_gate = SimpleNamespace(
        stale_sec=.75, is_stopped=lambda: True, candidate_since=99.,
    )
    model._stop_last_stamp = now[0]
    context = ('a' * 64, 8, 10, 7, 10)
    model._handoff_notice.observe(NODE, '[WP:10] waiting for elevator cycle', 20,
                                  100., 100., NODE, context, 100.)
    # Long normal wait, no fault: neither elapsed time nor missing server is proof.
    for step in range(91):
        now[0] = 100. + step
        stopped = reference_follower_message(
            stamp=now[0], index=7, number=10, generation=10, activity=8, allowed=False,
        )
        ArPathViewerNode._on_reference_follower_state(model, stopped)
        model._stop_last_stamp = now[0]
        ArPathViewerNode._navigation_failure_for_frame(model, True)
        assert model._route_completion is None
    model._handoff_notice.observe(NODE, fault, 40, now[0], now[0], NODE, context, now[0])
    # No mark_drawn: a Costmap/localization banner may have occupied the slot.
    ArPathViewerNode._navigation_failure_for_frame(model, True, excluded=True)
    assert model._route_completion['failure_reason'] == 'ELEVATOR FAULT'
    frozen = dict(model._route_completion)
    model._session_distance_meter.observe(.2, 0., 1.2)
    now[0] += 100.
    ArPathViewerNode._navigation_failure_for_frame(model, False)
    assert model._route_completion == frozen
    assert ArPathViewerNode._frozen_failure_render_args(model)['mission_display'].finished


def test_terminal_evidence_expires_and_cannot_cross_goal_generation():
    """Do not attach an old terminal event to a new run."""
    now = [100.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    gate.observe(NODE, '[WP:10] waiting for elevator cycle', 20,
                 100., 100., NODE, CONTEXT, 100.)
    now[0] = 101.
    gate.observe(NODE, MISSING, 40, 101., 101., NODE, CONTEXT, 101.)
    assert gate.terminal_snapshot(CONTEXT) is not None
    assert gate.terminal_snapshot((*CONTEXT[:2], 8, 9, 10)) is None
    now[0] = 109.
    assert gate.terminal_snapshot(CONTEXT) is None


@pytest.mark.parametrize('preview', [False, True])
def test_terminal_result_survives_real_tick_and_recording(preview, monkeypatch):
    """Exercise actual tick/render/record under normal and unsynchronized input."""
    from ar_path_viewer.costmap_overlay import CostmapCameraSyncSettings
    from ar_path_viewer.perception_frame_delay import PerceptionFrameDelay
    from ar_path_viewer import viewer_node
    from test_viewer_runtime_regression import make_viewer, reference_follower_message

    model = make_viewer()
    ArPathViewerNode._on_reference_follower_state(
        model, reference_follower_message(index=7, number=10, generation=10),
    )
    view = model._waypoint_progress_gate.current_view
    ArPathViewerNode._latch_mission_failure(model, FailureResult(view, 'ELEVATOR FAULT', 100.))
    frozen = dict(model._route_completion)
    if preview:
        model._image_input_kind = 'camera_timestamped'
        model._costmap_camera_sync_settings = CostmapCameraSyncSettings()
        model._perception_frame_delay = PerceptionFrameDelay(delay_sec=.12, max_age_sec=.3)
    model._completion_motion = SimpleNamespace(dismissed=lambda _: True)
    actual_render = viewer_node.render_frame
    missions = []

    def render(*args, **kwargs):
        missions.append(kwargs.get('mission_display'))
        return actual_render(*args, **kwargs)

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    for index in range(30):
        ArPathViewerNode._on_reference_follower_state(
            model, reference_follower_message(index=7, number=10, generation=10,
                                              activity=8, allowed=False),
        )
        model._image_source.image[:] = 20 + index
        model._session_distance_meter.observe(index * .1, 0., 2. + index * .1)
        ArPathViewerNode._tick(model)
        assert model._route_completion == frozen
        assert missions[-1].finished and missions[-1].failed
        assert missions[-1] == missions[0]
    assert len(model._writer.frames) == 30
    assert not np.array_equal(model._writer.frames[0], model._writer.frames[-1])
    assert all(np.count_nonzero(frame[170:310, 90:550]) > 3000
               for frame in model._writer.frames)


def test_failed_result_does_not_authorize_automatic_compression(tmp_path):
    """Leave failed recordings outside the normal-completion compression gate."""
    import importlib.machinery
    import importlib.util
    from pathlib import Path

    path = (Path(__file__).resolve().parents[2] / 'ar_reference_planner' /
            'scripts' / 'run_kokochan_navi_desktop_session')
    # Use the production eligibility checker without launching any process.
    loader = importlib.machinery.SourceFileLoader('dec4_analysis', str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    video = tmp_path / 'kokochan_navi_20261204_185006_30fps.mp4'
    video.touch()
    video.with_suffix('.log').write_text(
        'autonomous_odom_session_started route=a\n'
        'route_failure_latched route=a reason=ELEVATOR FAULT\n'
        'Video writer shutdown status: finalized backend=ffmpeg verified=True frames=60\n'
    )
    assert not module.completed_session(video)


@pytest.mark.parametrize('source_offset', [0., .2])
def test_fast_verified_restart_retires_old_terminal_banner_and_keeps_new_notice(
        monkeypatch, source_offset):
    """Run the real Follower callback and tick within the eight-second notice TTL."""
    from ar_path_viewer import viewer_node
    from test_viewer_runtime_regression import make_viewer, reference_follower_message

    now = [100.]
    model = make_viewer()
    model._ros_now_sec = lambda: now[0]
    gate = model._handoff_notice = HandoffNoticeGate(clock=lambda: now[0])
    model._navigation_notice = NavigationNoticeGate(clock=lambda: now[0])
    model._navigation_failure_display = NavigationFailureDisplayGate()
    active = reference_follower_message(index=7, number=10, generation=10)
    ArPathViewerNode._on_reference_follower_state(model, active)
    context = ('a' * 64, 8, 10, 7, 10)
    gate.observe(NODE, '[WP:10] waiting for elevator cycle', 20,
                 100., 100., NODE, context, 100.)
    now[0] = 100.1
    ArPathViewerNode._on_reference_follower_state(
        model, reference_follower_message(stamp=now[0], index=7, number=10,
                                          generation=10, activity=8, allowed=False),
    )
    model._stop_motion_gate = SimpleNamespace(
        stale_sec=.75, is_stopped=lambda: True, candidate_since=99.,
    )
    model._stop_last_stamp = now[0]
    gate.observe(NODE, MISSING, 40, now[0] + source_offset, now[0], NODE, context, now[0])
    ArPathViewerNode._navigation_failure_for_frame(model, True)
    assert model._route_completion['failed']
    model._stop_motion_gate = None
    ArPathViewerNode._tick(model)
    assert gate.snapshot()[1] == 'ELEVATOR FAULT'  # hidden, not drawn or expired

    now[0] = 100.5
    # STOPPED alone, even with a higher generation, is not an accepted new run.
    ArPathViewerNode._on_reference_follower_state(
        model, reference_follower_message(stamp=now[0], index=1, generation=11,
                                          activity=8, allowed=False),
    )
    assert model._route_completion is not None
    assert gate.snapshot()[1] == 'ELEVATOR FAULT'
    now[0] = 100.6
    ArPathViewerNode._on_reference_follower_state(
        model, reference_follower_message(stamp=now[0], index=1, generation=11),
    )
    assert model._route_completion is None
    real_render = viewer_node.render_frame
    output = []

    def render(*args, **kwargs):
        actual = real_render(*args, **kwargs)
        clean = dict(kwargs)
        clean['operator_statuses'] = tuple(
            s for s in kwargs.get('operator_statuses', ()) if s != 'ELEVATOR FAULT'
        )
        output.append((kwargs, actual, real_render(*args, **clean)))
        return actual

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    ArPathViewerNode._tick(model)
    kwargs, actual, clean = output[-1]
    assert kwargs.get('navigation_status') != 'NAVIGATION FAILED'
    np.testing.assert_array_equal(actual, clean)
    assert 'ELEVATOR FAULT' not in kwargs.get('operator_statuses', ())
    assert gate.snapshot() is None

    # A new, legitimate handoff result must still reach the rendering path.
    now[0] = 100.7
    new_context = ('a' * 64, 8, 11, 1, 21)
    gate.observe(NODE, 'Elevator destination map ready; starting arrival waypoints',
                 20, now[0], now[0], NODE, new_context, now[0])
    ArPathViewerNode._tick(model)
    assert 'MAP SWITCH COMPLETE' in output[-1][0]['operator_statuses']
    token = gate.snapshot()
    gate.mark_drawn(token, token[1])
    now[0] += 2.01
    assert gate.snapshot()[1] == 'ELEVATOR COMPLETE'


@pytest.mark.parametrize('message,keys', [
    ('Elevator destination map ready; starting arrival waypoints',
     ('MAP SWITCH COMPLETE', 'ELEVATOR COMPLETE')),
    ('Map floor2 ready; restarting at waypoint 1', ('MAP SWITCH COMPLETE',)),
])
def test_restart_notice_filter_preserves_success_and_queued_completion(message, keys):
    """Do not erase successful map/elevator result notices, even before the cutoff."""
    now = [100.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    gate.observe(NODE, message, 20, 100., 100., NODE, CONTEXT, 100.)
    gate.discard_failure(notice_through=101.)
    for key in keys:
        token = gate.snapshot()
        assert token is not None and token[1] == key
        gate.mark_drawn(token, key)
        now[0] += 2.01
    assert gate.snapshot() is None


def test_ordinary_evidence_retirement_and_restart_preserve_newer_fault_notice():
    """Leave ordinary retirement unchanged and never erase a post-result event."""
    gate = HandoffNoticeGate(clock=lambda: 101.)
    gate.observe(NODE, '[WP:10] waiting for elevator cycle', 20,
                 100., 100., NODE, CONTEXT, 100.)
    gate.observe(NODE, MISSING, 40, 101., 101., NODE, CONTEXT, 101.)
    expected = gate.snapshot()
    assert expected[1] == 'ELEVATOR FAULT'
    gate.discard_failure()
    assert gate.snapshot() == expected
    gate.discard_failure(notice_through=100.5)
    assert gate.snapshot() == expected
