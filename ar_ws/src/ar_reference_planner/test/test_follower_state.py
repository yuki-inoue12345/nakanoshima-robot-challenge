"""Validate the typed follower-to-reference-planner safety contract."""

from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from ar_reference_planner.follower_state import FollowerSnapshot, validate_snapshot
from ar_reference_planner.request_node import ReferencePathRequestNode
from ar_reference_planner.route import load_route, select_horizon_by_index
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMessage
from robotbase_waypoint_interfaces.msg import WaypointFollowerState
import yaml


NOW_NS = 20_000_000_000


def route_file(tmp_path: Path) -> Path:
    path = tmp_path / 'route.yaml'
    points = [
        {'number': index + 10, 'x': float(index * 2), 'y': 0.0,
         'angle_radians': 0.0}
        for index in range(8)
    ]
    path.write_text(yaml.safe_dump({'waypoints': points}), encoding='utf-8')
    return path


def state_for(route, *, mode='to_pose', index=1, generation=3):
    message = WaypointFollowerState()
    message.header.stamp.sec = NOW_NS // 1_000_000_000
    message.header.frame_id = 'map'
    message.schema_version = WaypointFollowerState.SCHEMA_VERSION
    message.route_sha256 = route.sha256
    message.next_waypoint_index = index
    message.next_waypoint_number = route.waypoints[index].number
    message.navigation_mode = mode
    message.goal_generation = generation
    message.activity = WaypointFollowerState.ACTIVITY_NAVIGATING
    message.reference_allowed = True
    message.safe_section_end_index = 7
    message.waypoint_count = len(route.waypoints)
    return message


def test_to_pose_and_through_poses_states_are_accepted(tmp_path):
    route = load_route(str(route_file(tmp_path)))
    for mode in ('to_pose', 'through_poses'):
        snapshot = FollowerSnapshot.from_message(state_for(route, mode=mode))

        assert validate_snapshot(snapshot, route, 'map', NOW_NS, 2.5) == ''


def test_index_and_generation_change_request_identity(tmp_path):
    route = load_route(str(route_file(tmp_path)))
    first = FollowerSnapshot.from_message(state_for(route, index=1, generation=3))
    advanced = FollowerSnapshot.from_message(state_for(route, index=2, generation=3))
    regenerated = FollowerSnapshot.from_message(state_for(route, index=1, generation=4))

    assert first.identity != advanced.identity
    assert first.identity != regenerated.identity
    assert select_horizon_by_index(route, 1, 7, 11.0).waypoint_numbers == (
        11, 12, 13, 14, 15, 16)
    assert select_horizon_by_index(route, 2, 7, 11.0).waypoint_numbers == (
        12, 13, 14, 15, 16, 17)


def test_route_change_stale_state_and_bad_boundary_are_rejected(tmp_path):
    route = load_route(str(route_file(tmp_path)))

    wrong_hash = state_for(route)
    wrong_hash.route_sha256 = 'f' * 64
    assert validate_snapshot(
        FollowerSnapshot.from_message(wrong_hash), route, 'map', NOW_NS, 2.5
    ) == 'route_hash_mismatch'

    stale = FollowerSnapshot.from_message(state_for(route))
    assert validate_snapshot(
        stale, route, 'map', NOW_NS + 3_000_000_000, 2.5
    ).startswith('stale_state')

    bad_end = state_for(route, index=2)
    bad_end.safe_section_end_index = 1
    assert validate_snapshot(
        FollowerSnapshot.from_message(bad_end), route, 'map', NOW_NS, 2.5
    ) == 'safe_section_end_index_out_of_range'


def test_pause_and_person_search_cannot_be_marked_reference_allowed(tmp_path):
    route = load_route(str(route_file(tmp_path)))
    for activity in (
            WaypointFollowerState.ACTIVITY_MANUAL_PAUSED,
            WaypointFollowerState.ACTIVITY_PERSON_SEARCH_WAITING,
            WaypointFollowerState.ACTIVITY_TASK_WAITING):
        message = state_for(route)
        message.activity = activity
        message.reference_allowed = False
        snapshot = FollowerSnapshot.from_message(message)

        assert validate_snapshot(
            snapshot, route, 'map', NOW_NS, 2.5
        ).startswith('reference_disallowed')


def test_late_result_from_old_goal_generation_is_never_adopted():
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 8
    node._active_state_identity = ('route', 1, 2)
    node._state_identity = ('route', 1, 3)
    node._follower_state = None
    node._request_started = monotonic()
    events = []
    node._invalidate = lambda reason: events.append(('invalidate', reason))
    node._finish_cycle = lambda _now, immediate=False: events.append(
        ('finish', immediate))
    future = SimpleNamespace(result=lambda: SimpleNamespace(result=object()))

    node._result(future, 8)

    assert events[0][0] == 'invalidate'
    assert 'outdated_result_rejected' in events[0][1]
    assert events[1] == ('finish', True)


def test_late_result_is_rejected_after_keepout_environment_is_lost():
    """Never adopt a successful action result after its map gate changed."""
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 8
    node._active_state_identity = ('route', 1, 2)
    node._state_identity = ('route', 1, 2)
    node._active_state_snapshot = object()
    node._follower_state = None
    node._request_started = monotonic()
    node._keepout_gate = SimpleNamespace(
        ready=False, reason='mask_content_mismatch')
    events = []
    node._invalidate = lambda reason: events.append(('invalidate', reason))
    node._finish_cycle = lambda _now, immediate=False: events.append(
        ('finish', immediate))
    future = SimpleNamespace(result=lambda: SimpleNamespace(result=object()))

    node._result(future, 8)

    assert 'outdated_environment_result_rejected' in events[0][1]
    assert 'mask_content_mismatch' in events[0][1]
    assert events[1] == ('finish', True)


def test_outdated_request_is_canceled_once_while_ownership_is_retained():
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._active_state_identity = ('old',)
    node._state_identity = ('new',)
    node._cancel_requested_generation = None
    calls = []
    node._goal_handle = SimpleNamespace(
        cancel_goal_async=lambda: calls.append('cancel'))

    node._cancel_outdated_request()
    node._cancel_outdated_request()

    assert calls == ['cancel']
    assert node._active_generation == 4


def test_timed_out_request_is_canceled_once_without_losing_ownership():
    """A slow planner goal must not become an untracked orphan action."""
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._request_started = 10.0
    node._result_timeout = 3.0
    node._request_timed_out = False
    node._cancel_requested_generation = None
    calls = []
    handle = SimpleNamespace(cancel_goal_async=lambda: calls.append('cancel'))
    node._goal_handle = handle
    reasons = []
    node._invalidate = reasons.append

    node._handle_request_timeout(13.1)
    node._handle_request_timeout(20.0)

    assert calls == ['cancel']
    assert reasons == ['planning_timeout generation=4']
    assert node._active_generation == 4
    assert node._goal_handle is handle
    assert node._request_timed_out


def test_tick_never_replaces_a_timed_out_goal_before_terminal_result():
    """The timer must not pile a new plan action on a canceling old action."""
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._request_started = monotonic() - 10.0
    node._result_timeout = 3.0
    node._request_timed_out = False
    node._cancel_requested_generation = None
    node._goal_handle = SimpleNamespace(cancel_goal_async=lambda: None)
    node._active_state_identity = ('route', 1, 2)
    node._state_identity = ('route', 1, 2)
    node._keepout_gate = SimpleNamespace(ready=True)
    node._follower_state = None
    node._query_planner_state = lambda _now: None
    node._query_keepout_states = lambda _now: None
    node._invalidate = lambda _reason: None
    sends = []
    node._send_request = lambda _now: sends.append('sent')

    node._tick()
    node._tick()

    assert sends == []
    assert node._active_generation == 4
    assert node._request_timed_out


def test_timeout_before_goal_ack_cancels_when_handle_arrives():
    """A late goal acknowledgement must still be canceled and tracked."""
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._request_timed_out = True
    node._cancel_requested_generation = None
    node._active_state_identity = ('route', 1, 2)
    node._state_identity = ('route', 1, 2)
    calls = []

    class ResultFuture:
        def add_done_callback(self, callback):
            calls.append(('result_callback', callback))

    handle = SimpleNamespace(
        accepted=True,
        cancel_goal_async=lambda: calls.append(('cancel', 4)),
        get_result_async=lambda: ResultFuture(),
    )
    future = SimpleNamespace(result=lambda: handle)

    node._goal_response(future, 4)

    assert calls[0][0] == 'result_callback'
    assert calls[1] == ('cancel', 4)
    assert node._active_generation == 4
    assert node._goal_handle is handle


def test_timed_out_result_is_never_published_as_current():
    """Even a late success cannot revive a request invalidated by timeout."""
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._active_state_identity = ('route', 1, 2)
    node._state_identity = ('route', 1, 2)
    node._active_state_snapshot = object()
    node._request_timed_out = True
    node._follower_state = None
    node._request_started = monotonic()
    events = []
    node._invalidate = lambda reason: events.append(('invalidate', reason))
    node._finish_cycle = lambda _now, immediate=False: events.append(
        ('finish', immediate))
    future = SimpleNamespace(result=lambda: SimpleNamespace(result=object()))

    node._result(future, 4)

    assert events == [
        ('invalidate', 'timed_out_result_rejected generation=4'),
        ('finish', False),
    ]


def test_reference_planning_can_resume_only_after_timed_out_goal_terminates():
    """A terminal cancel result releases the gate for a later valid cycle."""
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._active_state_identity = ('route', 1, 2)
    node._state_identity = ('route', 1, 2)
    node._active_state_snapshot = object()
    node._request_timed_out = True
    node._follower_state = object()
    node._request_started = monotonic()
    node._refresh_period = 0.1
    node._one_shot_finished = False
    node._goal_handle = object()
    node._cancel_requested_generation = 4
    node._invalidate = lambda _reason: None
    future = SimpleNamespace(result=lambda: SimpleNamespace(result=object()))

    node._result(future, 4)

    assert node._active_generation is None
    assert node._goal_handle is None
    assert node._cancel_requested_generation is None
    assert not node._request_timed_out

    sends = []
    node._next_request_at = 0.0
    node._horizon = object()
    node._planner_active = True
    node._available = False
    node._last_success_at = None
    node._validity = 6.5
    node._stale_cleared = False
    node._keepout_gate = SimpleNamespace(ready=True)
    node._query_planner_state = lambda _now: None
    node._query_keepout_states = lambda _now: None
    node._state_error = lambda _state: ''
    node._action = SimpleNamespace(server_is_ready=lambda: True)
    node._send_request = lambda _now: sends.append('sent')

    node._tick()

    assert sends == ['sent']


def test_stop_after_timeout_never_restarts_reference_planning():
    """Follower STOPPED keeps the planner idle after cancel completion."""
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._active_state_identity = ('route', 1, 2)
    node._state_identity = None
    node._active_state_snapshot = object()
    node._request_timed_out = True
    node._follower_state = None
    node._request_started = monotonic()
    node._refresh_period = 0.1
    node._one_shot_finished = False
    node._goal_handle = object()
    node._cancel_requested_generation = 4
    node._invalidate = lambda _reason: None
    future = SimpleNamespace(result=lambda: SimpleNamespace(result=object()))

    node._result(future, 4)

    sends = []
    node._next_request_at = 0.0
    node._horizon = None
    node._planner_active = True
    node._available = False
    node._last_success_at = None
    node._validity = 6.5
    node._stale_cleared = False
    node._keepout_gate = SimpleNamespace(ready=True)
    node._query_planner_state = lambda _now: None
    node._query_keepout_states = lambda _now: None
    node._action = SimpleNamespace(server_is_ready=lambda: True)
    node._send_request = lambda _now: sends.append('sent')

    node._tick()

    assert sends == []


def test_atomic_reference_message_binds_path_to_follower_identity(tmp_path):
    route = load_route(str(route_file(tmp_path)))
    snapshot = FollowerSnapshot.from_message(state_for(route, index=2, generation=9))
    path = PathMessage()
    path.header.frame_id = 'map'
    path.header.stamp.sec = 20
    for x in (1.0, 4.0, 7.0):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = x
        path.poses.append(pose)

    published = []
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._map_frame = 'map'
    node._route = route
    node._state_publisher = SimpleNamespace(
        publish=lambda message: published.append(message))
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=21, nanosec=0)))

    node._publish_state(
        valid=True,
        reason='',
        path=path,
        state=snapshot,
        planner_generation=12,
        path_length_m=6.0,
    )

    assert len(published) == 1
    message = published[0]
    assert message.valid
    assert message.path == path
    assert message.route_sha256 == route.sha256
    assert message.next_waypoint_index == 2
    assert message.goal_generation == 9
    assert message.planner_generation == 12
    assert message.path_length_m == 6.0
    assert message.follower_state_stamp.sec == 20
    assert message.final_waypoint_valid
    assert message.final_waypoint_number == route.waypoints[-1].number
    assert message.final_waypoint_position.x == route.waypoints[-1].x
    assert message.final_waypoint_position.y == route.waypoints[-1].y


def test_recovered_environment_does_not_revive_canceled_result():
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._active_state_identity = node._state_identity = ('same',)
    node._active_state_snapshot = object()
    node._request_started = monotonic()
    node._request_timed_out = False
    node._goal_handle = None
    node._follower_state = None
    node._keepout_gate = SimpleNamespace(ready=True)
    node._cancel_environment_request()  # invalidation before goal ACK
    events = []
    node._invalidate = lambda reason: events.append(reason)
    node._finish_cycle = lambda now, immediate=False: events.append(immediate)
    node._result(SimpleNamespace(result=lambda: SimpleNamespace(result=object())), 4)
    assert events == [
        'invalidated_result_rejected generation=4 reason=environment_changed',
        True,
    ]


def test_late_goal_ack_canceled_even_when_follower_identity_returns():
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 4
    node._active_state_identity = ('old',)
    node._state_identity = ('new',)
    node._request_timed_out = False
    node._goal_handle = None
    node._cancel_requested_generation = None
    node._cancel_outdated_request()
    node._state_identity = ('old',)
    calls = []
    handle = SimpleNamespace(
        accepted=True,
        cancel_goal_async=lambda: calls.append('cancel'),
        get_result_async=lambda: SimpleNamespace(add_done_callback=lambda cb: None),
    )
    node._goal_response(SimpleNamespace(result=lambda: handle), 4)
    assert calls == ['cancel']
    assert node._active_generation == 4
    assert node._request_invalidated == 'follower_changed'


def test_bad_then_good_map_between_ticks_cannot_revive_request():
    node = ReferencePathRequestNode.__new__(ReferencePathRequestNode)
    node._active_generation = 3
    node._goal_handle = None
    gate = SimpleNamespace(ready=True, reason='map_content_mismatch')
    gate.observe_map = lambda good: setattr(gate, 'ready', good)
    node._keepout_gate = gate
    reasons = []
    node._invalidate = reasons.append
    node._observe_map(False)
    node._observe_map(True)
    assert gate.ready
    assert node._active_generation == 3
    assert node._request_invalidated == 'environment_changed'
    assert reasons == ['keepout_not_ready reason=map_content_mismatch']


def test_audit_stage2_requester_rejects_reordered_goal_after_stop(tmp_path):
    route = load_route(str(route_file(tmp_path)))
    fake = SimpleNamespace(_follower_state=None, _state_identity=None,
                           _route=route, _target_length=11., _last_follower_source_ns=None)
    fake._state_error = lambda s: validate_snapshot(s, route, 'map', NOW_NS, 2.5)
    fake._invalidate = lambda _reason: None
    fake._cancel_outdated_request = lambda: None
    fake.get_logger = lambda: SimpleNamespace(info=lambda _message: None)
    fake._make_state_unavailable = (
        lambda reason: ReferencePathRequestNode._make_state_unavailable(
            fake, reason
        )
    )

    def emit(ns, index, generation, stopped=False):
        m = state_for(route, index=index, generation=generation)
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(ns, 1_000_000_000)
        if stopped:
            m.activity = WaypointFollowerState.ACTIVITY_HOLDING_STOP
            m.reference_allowed = False
        ReferencePathRequestNode._follower_state_callback(fake, m)
    emit(NOW_NS - 400_000_000, 1, 3)
    emit(NOW_NS - 300_000_000, 2, 4)
    emit(NOW_NS - 400_000_000, 1, 3)
    assert fake._follower_state.next_index == 2
    emit(NOW_NS - 200_000_000, 2, 4, stopped=True)
    emit(NOW_NS - 300_000_000, 2, 4)
    assert fake._follower_state is None
    emit(NOW_NS - 100_000_000, 3, 5)
    assert fake._follower_state.next_index == 3


def test_audit_stage2_supervisor_rejects_old_source_without_refreshing_receipt(tmp_path):
    from ar_reference_planner.auto_supervisor import ReferencePlannerAutoSupervisor
    route = load_route(str(route_file(tmp_path)))
    fake = SimpleNamespace(_follower=None, _follower_received_at=None,
                           _follower_timeout=2.5, _last_follower_source_ns=None)
    fake.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=NOW_NS))
    fake.get_parameter = lambda _name: SimpleNamespace(value='map')

    def clear(_reason):
        fake._follower = None
        fake._follower_received_at = None
    fake._clear_follower = clear

    def emit(ns, index, generation):
        m = state_for(route, index=index, generation=generation)
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(ns, 1_000_000_000)
        ReferencePlannerAutoSupervisor._follower_callback(fake, m)
    emit(NOW_NS - 400_000_000, 1, 3)
    emit(NOW_NS - 300_000_000, 2, 4)
    received = fake._follower_received_at
    emit(NOW_NS - 400_000_000, 1, 3)
    assert fake._follower.next_index == 2
    assert fake._follower_received_at == received
    emit(NOW_NS - 300_000_000, 2, 4)
    assert fake._follower_received_at == received
    clear('lost')
    emit(NOW_NS - 400_000_000, 1, 3)
    assert fake._follower is None
    emit(NOW_NS - 100_000_000, 3, 5)
    assert fake._follower.next_index == 3
