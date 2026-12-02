"""Actual onboard log contracts; no inference from missing or reference paths."""
import pytest
import numpy as np
from types import SimpleNamespace

from ar_path_viewer.navigation_notice import NavigationNoticeGate
from ar_path_viewer.operator_ui import select_status
from ar_path_viewer.rendering import render_frame
from ar_path_viewer.waypoint_progress import WaypointGoalView

NODE = 'koko_waypoint_follower'
PLAN = '[compute_path_to_pose] [ActionServer] Aborting handle.'
CONTROL = '[follow_path] [ActionServer] Aborting handle.'
SKIP = '[WP:1] Skipping failed waypoint and continuing to next waypoint (stop_on_failure=false)'
MISSION = ('a' * 64, 24, 7, 0, 1)
VIEW = WaypointGoalView('a' * 64, 0, 1, 'to_pose', 7, 99., 1, 24)


def emit(gate, name, message, level=30, stamp=100., now=None,
         mission=MISSION, mission_stamp=99.):
    gate.observe(name, message, level, stamp, stamp if now is None else now, NODE,
                 mission, mission_stamp)


def status(gate, mission=MISSION):
    token, recovery = gate.snapshot(mission)
    return (token[1] if token else None, recovery)


@pytest.mark.parametrize('name,msg,level,key', [
    ('planner_server', PLAN, 30, 'PLANNER FAILED'),
    ('planner_server', PLAN.replace('to_pose', 'through_poses'), 30, 'PLANNER FAILED'),
    ('controller_server', CONTROL, 30, 'CONTROLLER FAILED'),
    (NODE, '[WP:1] Nav2 aborted the waypoint: error_code=103 error_msg=', 40, 'CONTROLLER FAILED'),
    (NODE, '[WP:1] Nav2 aborted the waypoint: error_code=104 error_msg=', 40, 'CONTROLLER FAILED'),
    (NODE, '[WP:1] Nav2 aborted the waypoint: error_code=208 error_msg=', 40, 'PLANNER FAILED'),
    (NODE, '[WP:1] Nav2 aborted the waypoint: error_code=0 error_msg=', 40, 'NAVIGATION FAILED'),
    (NODE, '[WP:1] Nav2 aborted the waypoint', 40, 'NAVIGATION FAILED'),
    (NODE, SKIP, 30, 'WP SKIPPED'),
])
def test_explicit_event(name, msg, level, key):
    gate = NavigationNoticeGate()
    emit(gate, name, msg, level)
    assert status(gate) == (key, False)


@pytest.mark.parametrize('name,msg,level', [
    ('ar_reference.planner_server', PLAN, 30),
    ('ar_reference/planner_server', PLAN, 30),
    ('other.planner_server', PLAN, 30),
    ('controller_server', 'Optimizer fail to compute path', 30),
    ('controller_server', 'Resulting plan has 0 poses in it.', 40),
    ('planner_server', 'GridBased plugin failed to plan', 30),
    ('planner_server', PLAN, 20),
    ('other_follower', SKIP, 30),
    (NODE, SKIP, 20),
    ('bt_navigator', 'Goal failed', 40),
    ('ar_reference.behavior_server', 'Running wait', 20),
    ('behavior_server', 'Running unrelated_action', 20),
])
def test_not_confirmed_event(name, msg, level):
    gate = NavigationNoticeGate()
    emit(gate, name, msg, level)
    assert status(gate) == (None, False)


def test_failure_notice_requires_current_fresh_mission_identity():
    gate = NavigationNoticeGate()
    emit(gate, 'planner_server', PLAN, mission=None, mission_stamp=None)
    assert status(gate) == (None, False)
    emit(gate, 'planner_server', PLAN, stamp=100., mission=MISSION,
         mission_stamp=100.5)
    assert status(gate) == (None, False)
    emit(gate, 'planner_server', PLAN, stamp=101., mission=MISSION,
         mission_stamp=100.5)
    assert status(gate, mission=('a' * 64, 24, 8, 0, 1)) == (None, False)


def test_goal_cancel_and_retry_clear_bounded_failure_notice():
    gate = NavigationNoticeGate()
    emit(gate, NODE, '[WP:1] Nav2 aborted the waypoint: error_code=208 error_msg=',
         40, 100.)
    emit(gate, 'bt_navigator', 'Goal canceled', 20, 101., mission=None,
         mission_stamp=None)
    assert status(gate) == (None, False)
    assert gate.failure_snapshot(MISSION) is None
    emit(gate, NODE, '[WP:1] Nav2 aborted the waypoint: error_code=208 error_msg=',
         40, 102.)
    emit(gate, NODE, 'Section failed; retrying the next waypoint alone', 30, 103.)
    assert status(gate) == (None, False)
    assert gate.failure_snapshot(MISSION) is None


def test_failure_evidence_outlives_banner_but_positive_recovery_clears_it():
    clock = [0.]
    gate = NavigationNoticeGate(clock=lambda: clock[0])
    emit(gate, NODE, '[WP:1] Nav2 aborted the waypoint', 40, 100.)
    assert gate.failure_snapshot(MISSION)[1] == 'NAVIGATION FAILED'
    clock[0] = 8.1
    assert status(gate) == (None, False)
    assert gate.failure_snapshot(MISSION)[1] == 'NAVIGATION FAILED'
    emit(gate, 'behavior_server', 'Running backup', 20, 101.)
    assert gate.failure_snapshot(MISSION) is None


def test_new_plan_clears_planner_failure_after_banner_already_expired():
    clock = [0.]
    gate = NavigationNoticeGate(clock=lambda: clock[0])
    emit(gate, NODE, '[WP:1] Nav2 aborted the waypoint: error_code=208 error_msg=', 40, 100.)
    clock[0] = 8.1
    assert status(gate) == (None, False)
    assert gate.failure_snapshot(MISSION) is not None
    gate.plan_accepted(101., 101., MISSION)
    assert gate.failure_snapshot(MISSION) is None


def test_timestamp_barrier_and_pending_visible_expiry():
    clock = [0.]
    gate = NavigationNoticeGate(clock=lambda: clock[0])
    emit(gate, 'planner_server', PLAN, now=102.)
    emit(gate, 'planner_server', PLAN, now=99.)
    assert status(gate) == (None, False)
    emit(gate, 'planner_server', PLAN)
    token = gate.snapshot(MISSION)[0]
    clock[0] = 4.
    gate.mark_drawn(token, 'LOCALIZATION LOST')
    assert status(gate)[0] == 'PLANNER FAILED'
    gate.mark_drawn(token, token[1])
    clock[0] = 6.9
    emit(gate, 'planner_server', PLAN)  # replay cannot extend
    assert status(gate)[0] == 'PLANNER FAILED'
    clock[0] = 7.
    assert status(gate) == (None, False)
    emit(gate, 'planner_server', PLAN, stamp=101.)
    clock[0] = 15.
    assert status(gate) == (None, False)
    gate.clear(110.)
    emit(gate, 'planner_server', PLAN, stamp=109.9, now=110.)
    assert status(gate) == (None, False)


def test_plan_recovery_clears_only_planner_and_rejects_delayed_abort():
    gate = NavigationNoticeGate()
    gate.plan_accepted(101., 101., MISSION)
    emit(gate, 'planner_server', PLAN, stamp=100.5, now=101.)
    assert status(gate) == (None, False)
    emit(gate, 'planner_server', PLAN, stamp=102.)
    gate.plan_accepted(101.5, 102., MISSION)
    gate.plan_accepted(103., 105., MISSION)  # stale
    assert status(gate)[0] == 'PLANNER FAILED'
    gate.plan_accepted(103., 103., MISSION)
    assert status(gate) == (None, False)
    emit(gate, 'controller_server', CONTROL, stamp=104.)
    gate.plan_accepted(105., 105., MISSION)
    assert status(gate)[0] == 'CONTROLLER FAILED'
    emit(gate, 'controller_server', 'Received a goal, begin computing control effort.', 20, 106.)
    assert status(gate) == (None, False)


@pytest.mark.parametrize('kind,end,level', [
    ('wait', 'wait completed successfully', 20),
    ('backup', 'backup completed successfully', 20),
    ('backup', 'backup failed', 30),
    ('backup', '[backup] [ActionServer] Aborting handle.', 30),
])
def test_recovery_begin_end(kind, end, level):
    gate = NavigationNoticeGate()
    emit(gate, 'behavior_server', 'Running ' + kind, 20)
    assert status(gate) == (None, True)
    emit(gate, 'behavior_server', end, level, 101.)
    assert status(gate) == (None, False)


def test_recovery_timeout_and_new_goal_and_skip_notice():
    clock = [0.]
    gate = NavigationNoticeGate(clock=lambda: clock[0])
    emit(gate, 'behavior_server', 'Running wait', 20)
    clock[0] = 8.
    assert status(gate) == (None, False)
    emit(gate, 'behavior_server', 'Running backup', 20, 101.)
    emit(gate, NODE, SKIP, 30, 102.)
    assert status(gate) == ('WP SKIPPED', False)
    emit(gate, 'bt_navigator', 'Received goal preemption request', 20, 103.)
    assert status(gate) == ('WP SKIPPED', False)
    emit(gate, NODE, 'Loaded 253 waypoints', 20, 104.)
    assert status(gate) == (None, False)


@pytest.mark.parametrize('key', ['PLANNER FAILED', 'CONTROLLER FAILED',
                                 'WP SKIPPED', 'RECOVERY ACTIVE'])
def test_render_and_existing_warning_priority(key):
    frame = np.zeros((480, 640, 3), np.uint8)
    drawn = []
    render_frame(frame, (), 'ACTIVE', operator_statuses=[key], operator_status_drawn=drawn.append)
    assert drawn == [key]
    assert select_status([key, 'LOCALIZATION LOST']) == 'LOCALIZATION LOST'
    assert select_status([key, 'ELEVATOR FAULT']) == 'ELEVATOR FAULT'
    drawn.clear()
    render_frame(frame, (), 'MAPPING READY', operator_statuses=[key],
                 operation_mode='manual_mapping', operator_status_drawn=drawn.append)
    assert not drawn


def test_viewer_frame_gate_omits_map_transition_completion_and_manual_mode():
    from ar_path_viewer.viewer_node import ArPathViewerNode
    gate = NavigationNoticeGate()
    emit(gate, 'planner_server', PLAN)
    node = SimpleNamespace(_navigation_notice=gate, _operation_mode='autonomous',
                           _route_completion=None, _map_transition_pending=False,
                           _mission_started_monotonic=1.,
                           _autonomous_session_identity=(VIEW.route_sha256, 24),
                           _waypoint_progress_gate=SimpleNamespace(
                               current_view=VIEW, timeout_sec=2.5),
                           _ros_now_sec=lambda: 100.)
    assert ArPathViewerNode._navigation_status_for_frame(node)[1] == ('PLANNER FAILED',)
    for field, value in [('_map_transition_pending', True), ('_route_completion', {}),
                         ('_operation_mode', 'manual_mapping')]:
        old = getattr(node, field)
        setattr(node, field, value)
        assert ArPathViewerNode._navigation_status_for_frame(node) == (None, ())
        setattr(node, field, old)


@pytest.mark.parametrize('key', ['WP SKIPPED', 'RECOVERY ACTIVE'])
def test_explicit_task_beats_only_path_absence_not_tf(key):
    assert select_status([key, 'NO PATH']) == key
    assert select_status([key, 'PATH STALE']) == key
    assert select_status([key, 'TF UNAVAILABLE']) == 'TF UNAVAILABLE'
    assert select_status([key, 'MAP SWITCH FAILED']) == 'MAP SWITCH FAILED'
    assert select_status([key, 'CONTROLLER FAILED']) == 'CONTROLLER FAILED'


def test_ros_delivery_to_navigation_callback():
    """Real DDS delivery of Log to the production callback, no robot services."""
    import time
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rcl_interfaces.msg import Log
    from ar_path_viewer.viewer_node import ArPathViewerNode

    context = Context()
    rclpy.init(context=context)
    sender = receiver = executor = None
    try:
        sender = Node('koko_notice_audit_sender', context=context, enable_rosout=False)
        receiver = Node('koko_notice_audit_receiver', context=context, enable_rosout=False)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(receiver)
        gate = NavigationNoticeGate()
        model = SimpleNamespace(
            _navigation_notice=gate, _handoff_follower_name=NODE,
            _operation_mode='autonomous', _map_transition_pending=False,
            _route_completion=None, _mission_started_monotonic=1.,
            _autonomous_session_identity=('a' * 64, 24),
            _waypoint_progress_gate=SimpleNamespace(
                current_view=None, timeout_sec=2.5),
            _handoff_notice=None, _crosswalk_wait=None,
            _last_verified_final_goal=None,
            _ros_now_sec=lambda: receiver.get_clock().now().nanoseconds / 1e9,
        )
        topic = '/koko_navigation_notice_audit_only'
        sub = receiver.create_subscription(
            Log, topic, lambda msg: ArPathViewerNode._on_follower_log(model, msg), 100)
        pub = sender.create_publisher(Log, topic, 100)
        deadline = time.monotonic() + 5.
        while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.05)
        assert pub.get_subscription_count() > 0
        msg = Log()
        msg.name, msg.msg, msg.level = 'planner_server', PLAN, 30
        msg.stamp = sender.get_clock().now().to_msg()
        stamp = float(msg.stamp.sec) + 1e-9 * float(msg.stamp.nanosec)
        model._waypoint_progress_gate.current_view = WaypointGoalView(
            'a' * 64, 0, 1, 'to_pose', 7, stamp, 1, 24,
        )
        pub.publish(msg)
        deadline = time.monotonic() + 3.
        while status(gate)[0] is None and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.05)
        assert status(gate) == ('PLANNER FAILED', False)
        assert ArPathViewerNode._navigation_status_for_frame(model)[1] == ('PLANNER FAILED',)
        receiver.destroy_subscription(sub)
    finally:
        if executor is not None:
            executor.shutdown()
        if receiver is not None:
            receiver.destroy_node()
        if sender is not None:
            sender.destroy_node()
        if context.ok():
            rclpy.shutdown(context=context)


def test_internal_nav2_abort_is_not_large_warning_evidence_and_wrong_wp_rejected():
    gate = NavigationNoticeGate()
    emit(gate, 'planner_server', PLAN)
    assert status(gate) == ('PLANNER FAILED', False)
    assert gate.failure_snapshot(MISSION) is None
    emit(gate, NODE, '[WP:2] Nav2 aborted the waypoint', 40, 101.)
    assert gate.failure_snapshot(MISSION) is None
    emit(gate, NODE, '[WP:1] Nav2 aborted the waypoint', 40, 102.)
    assert gate.failure_snapshot(MISSION)[1] == 'NAVIGATION FAILED'
    emit(gate, 'controller_server', 'Received a goal, begin computing control effort.', 20, 103.)
    assert gate.failure_snapshot(MISSION) is None


def test_audit_skip_survives_only_immediate_successor_and_original_deadline():
    clock = [0.0]
    gate = NavigationNoticeGate(clock=lambda: clock[0])
    emit(gate, NODE, SKIP, 30)
    token, _ = gate.snapshot(MISSION)
    successor = (MISSION[0], MISSION[1], MISSION[2] + 1, MISSION[3] + 1, 2)
    clock[0] = .1
    assert gate.snapshot(successor)[0] == token
    gate.mark_drawn(token, 'WP SKIPPED')
    clock[0] = 3.2
    assert gate.snapshot(successor) == (None, False)


@pytest.mark.parametrize('context', [None, ('b' * 64, 24, 8, 1, 2),
                                    ('a' * 64, 24, 9, 2, 3)])
def test_audit_skip_does_not_cross_unverified_or_unrelated_context(context):
    gate = NavigationNoticeGate()
    emit(gate, NODE, SKIP, 30)
    assert gate.snapshot(context) == (None, False)
