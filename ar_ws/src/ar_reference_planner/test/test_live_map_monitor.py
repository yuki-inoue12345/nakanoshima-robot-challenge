"""Actual /map changes must stop the old display-only Planner fail-closed."""

from array import array
from pathlib import Path
from types import SimpleNamespace

from ar_reference_planner.auto_supervisor import ReferencePlannerAutoSupervisor
from ar_reference_planner.keepout_config import MapSignature
from ar_reference_planner.keepout_gate import occupancy_data_sha256
from ar_reference_planner.live_map_monitor import LiveMapMonitor


def grid(width=3, height=2, data=None, origin=(-1.0, -2.0)):
    values = array('b', [0] * (width * height) if data is None else data)
    return SimpleNamespace(
        header=SimpleNamespace(frame_id='map'),
        info=SimpleNamespace(
            width=width, height=height, resolution=0.05,
            origin=SimpleNamespace(
                position=SimpleNamespace(x=origin[0], y=origin[1]),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
        ),
        data=values,
    )


def signature(message):
    return MapSignature(
        Path('/selected.yaml'), message.info.resolution,
        message.info.width, message.info.height,
        message.info.origin.position.x, message.info.origin.position.y, 0.0,
        occupancy_data_sha256(message.data),
    )


def test_live_map_hashes_buffer_once_and_detects_geometry_and_content():
    initial = grid()
    monitor = LiveMapMonitor()
    accepted, changed, _ = monitor.observe(initial)
    assert accepted and changed and monitor.generation == 1
    assert monitor.selection_reason(signature(initial)) == ''

    same = grid()
    assert monitor.observe(same)[:2] == (True, False)
    assert monitor.generation == 1

    changed_geometry = grid(width=2, height=3)
    monitor.observe(changed_geometry)
    assert monitor.selection_reason(signature(initial)).startswith(
        'live_map_geometry_mismatch '
    )

    changed_content = grid(data=[100, 0, 0, 0, 0, 0])
    monitor.observe(changed_content)
    assert monitor.selection_reason(signature(initial)) == (
        'live_map_content_mismatch'
    )


def test_invalid_grid_is_never_accepted_as_current_map():
    monitor = LiveMapMonitor()
    malformed = grid()
    malformed.data.pop()
    accepted, changed, reason = monitor.observe(malformed)
    assert not accepted and changed
    assert reason.startswith('live_map_data_size_mismatch ')
    assert monitor.identity is None


def test_live_map_change_invalidates_and_stops_only_owned_child():
    old = grid()
    new = grid(width=2, height=3)
    monitor = LiveMapMonitor()
    monitor.observe(old)
    expected = signature(old)
    events = []
    active = SimpleNamespace(
        map_selection=SimpleNamespace(
            keepout=SimpleNamespace(map_signature=expected)
        ),
        waypoint_selection=SimpleNamespace(
            route=SimpleNamespace(sha256='a' * 64)
        ),
    )
    fake = SimpleNamespace(
        _live_map_monitor=monitor,
        _active_selection=active,
        _active_follower_identity=('a' * 64, 4),
        _blocked_live_map_hash=None,
        _blocked_follower_identity=None,
        _blocked_route_sha256=None,
        _reconcile=lambda desired, reason: events.append((desired, reason)),
        get_logger=lambda: SimpleNamespace(info=lambda message: None),
    )

    ReferencePlannerAutoSupervisor._live_map_callback(fake, new)

    assert events and events[-1][0] is None
    assert events[-1][1].startswith('live_map_geometry_mismatch ')
    assert fake._blocked_follower_identity == ('a' * 64, 4)
    assert fake._blocked_live_map_hash == occupancy_data_sha256(new.data)


def test_new_map_waits_for_new_route_hash_then_recovers():
    live = grid(data=[100, 0, 0, 0, 0, 0])
    expected = signature(live)
    follower = SimpleNamespace(identity=('route', 3, 4))
    candidate = SimpleNamespace(
        map_selection=SimpleNamespace(
            identity=('new-map',),
            keepout=SimpleNamespace(map_signature=expected),
        ),
        waypoint_selection=SimpleNamespace(
            route=SimpleNamespace(sha256='a' * 64)
        ),
    )
    fake = SimpleNamespace(
        _active_selection=None,
        _active_follower_identity=None,
        _follower=follower,
        _blocked_live_map_hash=expected.data_sha256,
        _blocked_follower_identity=follower.identity,
        _blocked_map_identity=None,
        _blocked_route_sha256='a' * 64,
    )

    selected, reason = (
        ReferencePlannerAutoSupervisor._guard_map_route_transition(
            fake, candidate
        )
    )
    assert selected is None
    assert reason == 'waiting_for_follower_route_after_map_change'

    fake._follower = SimpleNamespace(identity=('route', 3, 5))
    candidate.waypoint_selection.route.sha256 = 'b' * 64
    selected, reason = (
        ReferencePlannerAutoSupervisor._guard_map_route_transition(
            fake, candidate
        )
    )
    assert selected is candidate
    assert reason == 'selection_verified'
    assert fake._blocked_live_map_hash is None


def test_child_state_subscription_is_unique_and_revocable():
    subscriptions, destroyed, relayed = [], [], []
    writer = object()

    def subscribe(message_type, topic, callback, qos):
        sub = SimpleNamespace(topic=topic, callback=callback)
        subscriptions.append(sub)
        return sub

    fake = SimpleNamespace(
        _state_publisher=writer,
        _child_state_token=None,
        _child_state_subscription=None,
        create_subscription=subscribe,
        destroy_subscription=destroyed.append,
        _relay_child_state=lambda message, token: relayed.append((message, token)),
    )
    fake._close_child_state = lambda: ReferencePlannerAutoSupervisor._close_child_state(fake)
    first = ReferencePlannerAutoSupervisor._open_child_state(fake)
    first_token = fake._child_state_token
    second = ReferencePlannerAutoSupervisor._open_child_state(fake)
    assert first != second
    assert destroyed == subscriptions[:1]
    assert fake._state_publisher is writer
    subscriptions[0].callback('old')
    assert relayed == [('old', first_token)]
    assert fake._child_state_token != first_token
    fake._close_child_state()
    assert fake._child_state_token is None
    assert destroyed == subscriptions


def test_second_map_change_while_child_is_absent_updates_hash_barrier():
    intermediate = grid(data=[100, 0, 0, 0, 0, 0])
    final = grid(data=[0, 100, 0, 0, 0, 0])
    monitor = LiveMapMonitor()
    monitor.observe(intermediate)
    fake = SimpleNamespace(
        _live_map_monitor=monitor,
        _active_selection=None,
        _blocked_live_map_hash=occupancy_data_sha256(intermediate.data),
        _blocked_route_sha256='a' * 64,
        _blocked_follower_identity=('old',),
        get_logger=lambda: SimpleNamespace(info=lambda message: None),
    )
    ReferencePlannerAutoSupervisor._live_map_callback(fake, final)
    assert fake._blocked_live_map_hash == occupancy_data_sha256(final.data)
    assert fake._blocked_route_sha256 == 'a' * 64


def test_follower_loss_does_not_release_unresolved_map_route_barrier():
    fake = SimpleNamespace(
        _follower=object(), _follower_received_at=10.0,
        _waypoint_status=None, _parameter_identity=('old',),
        _blocked_map_identity=('new-map',),
        _blocked_live_map_hash='b' * 64,
        _blocked_route_sha256='a' * 64,
        _blocked_follower_identity=('old',),
        _reconcile=lambda desired, reason: None,
    )
    ReferencePlannerAutoSupervisor._clear_follower(fake, 'heartbeat_lost')
    assert fake._follower is None
    assert fake._blocked_map_identity == ('new-map',)
    assert fake._blocked_live_map_hash == 'b' * 64
    assert fake._blocked_route_sha256 == 'a' * 64


def test_live_map_change_is_detected_when_previous_child_is_absent():
    old = grid()
    new = grid(width=2, height=3)
    monitor = LiveMapMonitor()
    monitor.observe(old)
    selected = SimpleNamespace(
        map_selection=SimpleNamespace(
            keepout=SimpleNamespace(map_signature=signature(old))
        ),
        waypoint_selection=SimpleNamespace(
            route=SimpleNamespace(sha256='a' * 64)
        ),
    )
    events = []
    fake = SimpleNamespace(
        _live_map_monitor=monitor,
        _active_selection=None,
        _last_verified_selection=selected,
        _active_follower_identity=None,
        _blocked_live_map_hash=None,
        _blocked_route_sha256=None,
        _reconcile=lambda desired, reason: events.append((desired, reason)),
        get_logger=lambda: SimpleNamespace(info=lambda message: None),
    )
    ReferencePlannerAutoSupervisor._live_map_callback(fake, new)
    assert fake._blocked_route_sha256 == 'a' * 64
    assert events[0][0] is None
    assert events[0][1].startswith('live_map_geometry_mismatch ')


def test_map_selection_publisher_does_not_require_planner_success():
    from builtin_interfaces.msg import Time

    sent = []
    monitor = LiveMapMonitor()
    monitor.observe(grid())
    route = SimpleNamespace(sha256='b' * 64, waypoints=(1, 2, 3))
    desired = SimpleNamespace(waypoint_selection=SimpleNamespace(route=route))
    fake = SimpleNamespace(
        _live_map_monitor=monitor,
        _last_map_selection_key=None,
        _map_selection_publisher=SimpleNamespace(publish=sent.append),
        _process=SimpleNamespace(running=False),
        get_parameter=lambda name: SimpleNamespace(value='map'),
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=1))
        ),
    )
    publish = ReferencePlannerAutoSupervisor._publish_map_selection
    publish(fake, None, 'live_map_content_mismatch')
    publish(fake, None, 'live_map_content_mismatch')
    assert len(sent) == 1 and not sent[0].valid
    publish(fake, desired, 'selection_verified')
    assert len(sent) == 2 and sent[1].valid
    assert sent[1].route_sha256 == route.sha256
    assert sent[1].waypoint_count == 3
    assert not sent[1].path.poses
    assert fake._last_verified_selection is desired
    publish(fake, desired, 'selection_verified')
    assert len(sent) == 2


def test_supervisor_invalidates_through_same_writer_even_while_child_runs():
    from builtin_interfaces.msg import Time

    paths, states = [], []
    writer = SimpleNamespace(publish=states.append)
    fake = SimpleNamespace(
        _state_publisher=writer,
        _last_invalid_reason=None,
        _process=SimpleNamespace(running=True),
        _path_publisher=SimpleNamespace(publish=paths.append),
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=1))
        ),
        get_logger=lambda: SimpleNamespace(warning=lambda message: None),
    )
    invalidate = ReferencePlannerAutoSupervisor._invalidate
    invalidate(fake, 'selection_change_in_progress')
    assert len(paths) == len(states) == 1 and not states[0].valid
    invalidate(fake, 'selection_change_in_progress')
    assert len(states) == 1
    fake._process.running = False
    invalidate(fake, 'reference_planner_exited')
    assert len(states) == 2 and not states[-1].valid
    assert fake._state_publisher is writer


def test_relay_rejects_old_session_and_unbound_valid_result(monkeypatch):
    from robotbase_waypoint_interfaces.msg import ReferencePathState
    import ar_reference_planner.auto_supervisor as module

    monkeypatch.setattr(module, 'monotonic', lambda: 10.0)
    states, paths = [], []
    route = SimpleNamespace(sha256='a' * 64, waypoints=(1, 2, 3))
    follower = SimpleNamespace(reference_allowed=True, identity=(
        route.sha256, 0, 1, 'through_poses', 7, 2,
    ))
    fake = SimpleNamespace(
        _child_state_token='new', _process=SimpleNamespace(running=True),
        _active_selection=SimpleNamespace(waypoint_selection=SimpleNamespace(route=route)),
        _follower=follower, _follower_received_at=9.0, _follower_timeout=2.5,
        _path_publisher=SimpleNamespace(publish=paths.append),
        _state_publisher=SimpleNamespace(publish=states.append),
        _last_invalid_reason='startup',
    )
    msg = ReferencePathState()
    msg.schema_version = ReferencePathState.SCHEMA_VERSION
    msg.valid = True
    msg.route_sha256 = route.sha256
    msg.waypoint_count = 3
    msg.next_waypoint_index = 0
    msg.next_waypoint_number = 1
    msg.navigation_mode = 'through_poses'
    msg.goal_generation = 7
    msg.safe_section_end_index = 2
    msg.header.stamp.sec = 8
    relay = ReferencePlannerAutoSupervisor._relay_child_state
    relay(fake, msg, 'old')
    assert not states
    fake._follower_received_at = 6.0
    relay(fake, msg, 'new')
    assert not states
    fake._follower_received_at = 9.0
    msg.goal_generation = 6
    relay(fake, msg, 'new')
    assert not states
    msg.goal_generation = 7
    relay(fake, msg, 'new')
    assert len(states) == len(paths) == 1
    assert states[0] is msg and msg.header.stamp.sec == 8
    assert fake._last_invalid_reason is None
    fake._process.running = False
    relay(fake, msg, 'new')
    assert len(states) == 1
