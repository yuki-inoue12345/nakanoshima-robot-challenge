"""Verify fail-closed interoperability with the Launcher2 legacy follower."""

from pathlib import Path
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

from action_msgs.msg import GoalStatus, GoalStatusArray
from ar_reference_planner import legacy_follower_bridge
from ar_reference_planner.follower_state import (
    FollowerSnapshot,
    validate_snapshot,
)
from ar_reference_planner.legacy_compatibility import (
    conservative_safe_end_index,
    resolve_legacy_progress,
    unique_waypoint_index,
)
from ar_reference_planner.legacy_completion import (
    LegacyCompletion,
    LegacyCompletionGate,
)
from ar_reference_planner.legacy_follower_bridge import LegacyFollowerBridge
from ar_reference_planner.route import load_route
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMessage
import pytest
from rcl_interfaces.msg import Log, ParameterType, ParameterValue
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from robotbase_waypoint_interfaces.msg import WaypointFollowerState
import yaml


def _route(tmp_path: Path, points=None):
    if points is None:
        points = [
            (1, 1.0, 0.0, {}),
            (2, 3.0, 0.0, {}),
            (3, 6.0, 1.0, {'person_area': True}),
            (4, 9.0, 1.0, {}),
        ]
    path = tmp_path / 'route.yaml'
    path.write_text(yaml.safe_dump({'waypoints': [
        {
            'number': number,
            'x': x,
            'y': y,
            'angle_radians': 0.0,
            **flags,
        }
        for number, x, y, flags in points
    ]}), encoding='utf-8')
    return load_route(str(path))


def test_to_pose_plan_endpoint_resolves_only_one_exact_route_goal(tmp_path):
    route = _route(tmp_path)

    progress = resolve_legacy_progress(
        route, 'to_pose', 3.04, -0.02, tolerance_m=0.40,
        separation_m=0.20,
    )

    assert progress.next_index == 1
    assert progress.endpoint_index == 1
    # The display-only reference may look ahead, but never beyond the first
    # explicit wait/person/stop boundary in the verified route.
    assert progress.safe_end_index == 2


def test_through_poses_requires_bound_remaining_count(tmp_path):
    route = _route(tmp_path)

    with pytest.raises(ValueError, match='feedback_required'):
        resolve_legacy_progress(route, 'through_poses', 6.0, 1.0)

    progress = resolve_legacy_progress(
        route, 'through_poses', 6.0, 1.0, poses_remaining=2
    )
    assert progress.next_index == 1
    assert progress.endpoint_index == 2
    assert progress.safe_end_index == 2


def test_ambiguous_or_off_route_plan_endpoint_is_rejected(tmp_path):
    route = _route(tmp_path, [
        (1, 1.0, 0.0, {}),
        (2, 1.1, 0.0, {}),
        (3, 4.0, 0.0, {}),
    ])

    with pytest.raises(ValueError, match='ambiguous'):
        unique_waypoint_index(
            route, 1.05, 0.0, tolerance_m=0.40, separation_m=0.20
        )
    with pytest.raises(ValueError, match='not_on_route'):
        unique_waypoint_index(
            route, 20.0, 20.0, tolerance_m=0.40, separation_m=0.20
        )


def test_safe_end_never_crosses_stop_wait_or_person_boundary(tmp_path):
    route = _route(tmp_path)

    assert conservative_safe_end_index(route, 0) == 2
    assert conservative_safe_end_index(route, 2) == 2
    assert conservative_safe_end_index(route, 3) == 3


def test_action_status_must_be_fresh_unique_and_single_mode():
    values = {
        'action_status_timeout_sec': 2.5,
    }

    class Fake:
        _navigation_mode = 'to_pose'
        _active_goals = {
            'to_pose': ('01' * 16,),
            'through_poses': (),
        }
        _status_received_at = {'to_pose': 10.0, 'through_poses': None}
        _to_pose_feedback = None
        _through_feedback = None

        @staticmethod
        def _feedback_liveness(mode, goal_uuid):
            return LegacyFollowerBridge._feedback_liveness(
                fake, mode, goal_uuid
            )

        @staticmethod
        def get_parameter(name):
            return type('Parameter', (), {'value': values[name]})()

    fake = Fake()
    goal, reason = LegacyFollowerBridge._active_goal(fake, 11.0)
    assert goal == '01' * 16
    assert reason == 'legacy_nav2_goal_active'

    fake._active_goals['through_poses'] = ('02' * 16,)
    assert LegacyFollowerBridge._active_goal(fake, 11.0) == (
        None, 'legacy_nav2_action_mode_ambiguous'
    )
    fake._active_goals['through_poses'] = ()
    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_action_status_stale'
    )


def test_matching_to_pose_feedback_bridges_status_heartbeat_gap():
    """Fresh feedback for the same known UUID prevents a false HOLD."""
    goal_uuid = '01' * 16
    values = {'action_status_timeout_sec': 2.5}
    fake = SimpleNamespace(
        _navigation_mode='to_pose',
        _active_goals={'to_pose': (goal_uuid,), 'through_poses': ()},
        _status_received_at={'to_pose': 10.0, 'through_poses': None},
        _to_pose_feedback=(goal_uuid, 12.8),
        _through_feedback=None,
        get_parameter=lambda name: SimpleNamespace(value=values[name]),
    )
    fake._feedback_liveness = lambda mode, goal: (
        LegacyFollowerBridge._feedback_liveness(fake, mode, goal)
    )

    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        goal_uuid, 'legacy_nav2_goal_active'
    )

    fake._to_pose_feedback = ('02' * 16, 12.9)
    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_action_status_stale'
    )


def test_feedback_never_creates_goal_without_status_identity():
    """Feedback is liveness only; it cannot authorize an unknown goal."""
    goal_uuid = '01' * 16
    fake = SimpleNamespace(
        _navigation_mode='to_pose',
        _active_goals={'to_pose': (), 'through_poses': ()},
        _status_received_at={'to_pose': None, 'through_poses': None},
        _to_pose_feedback=(goal_uuid, 12.9),
        _through_feedback=None,
        get_parameter=lambda _name: SimpleNamespace(value=2.5),
    )
    fake._feedback_liveness = lambda mode, goal: (
        LegacyFollowerBridge._feedback_liveness(fake, mode, goal)
    )

    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_action_status_stale'
    )
    # Even an observed empty selected-mode array cannot override an
    # active goal in the other action mode.
    fake._status_received_at['to_pose'] = 12.9
    fake._active_goals['through_poses'] = ('02' * 16,)
    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_nav2_action_mode_ambiguous'
    )
    fake._active_goals['through_poses'] = ()
    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_inactive_goal_unverified'
    )
    fake._goal_uuid = goal_uuid
    fake._last_goal_statuses = {
        'to_pose': {'02' * 16: GoalStatus.STATUS_ABORTED},
        'through_poses': {},
    }
    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_inactive_goal_unverified'
    )
    fake._last_goal_statuses['to_pose'][goal_uuid] = GoalStatus.STATUS_ABORTED
    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_nav2_goal_inactive'
    )
    fake._last_goal_statuses['through_poses']['03' * 16] = GoalStatus.STATUS_CANCELING
    assert LegacyFollowerBridge._active_goal(fake, 13.0) == (
        None, 'legacy_inactive_goal_unverified'
    )


def test_old_plan_is_rejected_after_goal_generation_change(tmp_path):
    route = _route(tmp_path)
    values = {
        'plan_timeout_sec': 6.5,
        'action_status_timeout_sec': 2.5,
        'endpoint_tolerance_m': 0.40,
        'endpoint_separation_m': 0.20,
    }

    class Fake:
        _goal_uuid = '01' * 16
        _plan_endpoint = (3.0, 0.0, 7)
        _minimum_plan_sequence = 8
        _plan_received_at = 10.0
        _navigation_mode = 'to_pose'
        _through_feedback = None
        _route = route

        @staticmethod
        def _active_goal(_now):
            return '01' * 16, 'legacy_nav2_goal_active'

        @staticmethod
        def get_parameter(name):
            return type('Parameter', (), {'value': values[name]})()

    fake = Fake()
    progress, reason = LegacyFollowerBridge._resolve_progress(fake, 10.5)
    assert progress is None
    assert reason == 'waiting_for_plan_after_nav2_goal_change'

    fake._plan_endpoint = (3.0, 0.0, 8)
    progress, reason = LegacyFollowerBridge._resolve_progress(fake, 10.5)
    assert progress.next_index == 1
    assert reason == 'legacy_progress_verified'


def test_goal_change_immediately_invalidates_previous_verified_progress(monkeypatch):
    monkeypatch.setattr(legacy_follower_bridge, 'monotonic_ns', lambda: 50)
    status = GoalStatus()
    status.status = GoalStatus.STATUS_EXECUTING
    status.goal_info.goal_id.uuid = [2] * 16
    message = GoalStatusArray(status_list=[status])
    invalidations = []
    reasons = []
    fake = SimpleNamespace(
        _navigation_mode='to_pose',
        _active_goals={'to_pose': (), 'through_poses': ()},
        _status_received_at={'to_pose': None, 'through_poses': None},
        _goal_uuid='01' * 16,
        _goal_generation=4,
        _plan_endpoint=(3.0, 0.0, 7),
        _plan_received_at=10.0,
        _to_pose_feedback=None,
        _through_feedback=None,
        _last_progress='verified-old-progress',
        _minimum_plan_sequence=7,
        _plan_sequence=7,
        _publish_state=lambda progress, activity, allowed: invalidations.append(
            (progress, activity, allowed)
        ),
        _log_reason=reasons.append,
    )

    LegacyFollowerBridge._on_status(fake, 'to_pose', message)

    assert fake._goal_generation == 50
    assert fake._last_progress is None
    assert invalidations == [(
        'verified-old-progress',
        WaypointFollowerState.ACTIVITY_TRANSITIONING,
        False,
    )]
    assert reasons == ['waiting_for_plan_after_nav2_goal_change']


def test_action_status_subscriptions_use_ros_action_qos():
    """Late bridge startup must receive Nav2's transient-local status."""
    package_source = (
        Path(__file__).parents[1]
        / 'ar_reference_planner'
        / 'legacy_follower_bridge.py'
    )
    text = package_source.read_text(encoding='utf-8')

    assert text.count('qos_profile_action_status_default') >= 3


def test_verified_legacy_state_is_accepted_by_strict_planner_contract(tmp_path):
    route = _route(tmp_path)
    progress = resolve_legacy_progress(route, 'to_pose', 3.0, 0.0)
    published = []

    class ClockValue:
        @staticmethod
        def to_msg():
            return Time(sec=20, nanosec=0)

    fake = SimpleNamespace(
        _publisher=SimpleNamespace(publish=published.append),
        _route=route,
        _map_frame='map',
        _navigation_mode='to_pose',
        _goal_generation=7,
        get_clock=lambda: SimpleNamespace(now=lambda: ClockValue()),
    )
    LegacyFollowerBridge._publish_state(
        fake,
        progress,
        WaypointFollowerState.ACTIVITY_NAVIGATING,
        True,
    )

    snapshot = FollowerSnapshot.from_message(published[-1])
    assert validate_snapshot(
        snapshot, route, 'map', 20_500_000_000, 2.5
    ) == ''
    assert snapshot.next_index == 1
    assert snapshot.goal_generation == 7
    assert snapshot.safe_end_index == 2


def test_finished_publisher_uses_terminal_index_and_disallows_reference(tmp_path):
    route = _route(tmp_path)
    published = []

    class ClockValue:
        @staticmethod
        def to_msg():
            return Time(sec=30, nanosec=0)

    fake = SimpleNamespace(
        _publisher=SimpleNamespace(publish=published.append),
        _route=route, _map_frame='map', _navigation_mode='to_pose',
        get_clock=lambda: SimpleNamespace(now=lambda: ClockValue()),
    )
    completion = LegacyCompletion(
        route.sha256, 8, '01' * 16, len(route.waypoints) - 1,
        route.waypoints[-1].number, len(route.waypoints),
    )
    LegacyFollowerBridge._publish_finished_state(fake, completion)

    message = published[-1]
    assert message.activity == WaypointFollowerState.ACTIVITY_FINISHED
    assert message.next_waypoint_index == len(route.waypoints)
    assert message.next_waypoint_number == route.waypoints[-1].number
    assert message.reference_allowed is False


def test_terminal_follower_log_publishes_completion_without_timer_delay(tmp_path):
    route = _route(tmp_path)
    published = []
    reasons = []
    gate = LegacyCompletionGate('koko_waypoint_follower', 2.0)
    goal_uuid = '01' * 16
    gate.bind_final_goal(
        route_sha256=route.sha256,
        goal_generation=8,
        goal_uuid=goal_uuid,
        final_index=len(route.waypoints) - 1,
        final_number=route.waypoints[-1].number,
        waypoint_count=len(route.waypoints),
    )
    gate.observe_status(goal_uuid, GoalStatus.STATUS_SUCCEEDED, monotonic())

    class ClockValue:
        @staticmethod
        def to_msg():
            return Time(sec=30, nanosec=0)

    fake = SimpleNamespace(
        _completion_gate=gate,
        _publisher=SimpleNamespace(publish=published.append),
        _route=route,
        _map_frame='map',
        _navigation_mode='to_pose',
        get_clock=lambda: SimpleNamespace(now=lambda: ClockValue()),
        _log_reason=reasons.append,
    )
    first = Log(name='koko_waypoint_follower')
    first.stamp = Time(sec=30, nanosec=10_000_000)
    first.msg = f'[WP:{route.waypoints[-1].number}] reached by Nav2'
    second = Log(name='koko_waypoint_follower')
    second.stamp = Time(sec=30, nanosec=20_000_000)
    second.msg = 'All waypoints completed'

    LegacyFollowerBridge._on_follower_log(fake, first)
    assert published == []
    LegacyFollowerBridge._on_follower_log(fake, second)
    assert published[-1].activity == WaypointFollowerState.ACTIVITY_FINISHED
    assert reasons[-1] == 'legacy_route_completion_verified'


def test_threshold_cancel_terminal_log_publishes_finished_state(tmp_path):
    """Bridge supports the Follower's confirmed threshold-arrival contract."""
    route = _route(tmp_path)
    published = []
    reasons = []
    gate = LegacyCompletionGate('koko_waypoint_follower', 2.0, 120.0)
    goal_uuid = '02' * 16
    gate.bind_final_goal(
        route_sha256=route.sha256,
        goal_generation=9,
        goal_uuid=goal_uuid,
        final_index=len(route.waypoints) - 1,
        final_number=route.waypoints[-1].number,
        waypoint_count=len(route.waypoints),
    )

    class ClockValue:
        @staticmethod
        def to_msg():
            return Time(sec=31, nanosec=0)

    fake = SimpleNamespace(
        _completion_gate=gate,
        _publisher=SimpleNamespace(publish=published.append),
        _route=route,
        _map_frame='map',
        _navigation_mode='to_pose',
        get_clock=lambda: SimpleNamespace(now=lambda: ClockValue()),
        _log_reason=reasons.append,
    )
    threshold = Log(name='koko_waypoint_follower')
    threshold.stamp = Time(sec=31, nanosec=10_000_000)
    threshold.msg = (
        f'[WP:{route.waypoints[-1].number}] threshold reached at 0.33 m'
    )
    terminal = Log(name='koko_waypoint_follower')
    terminal.stamp = Time(sec=31, nanosec=20_000_000)
    terminal.msg = 'All waypoints completed'

    LegacyFollowerBridge._on_follower_log(fake, threshold)
    gate.observe_status(goal_uuid, GoalStatus.STATUS_CANCELED, monotonic())
    assert published == []
    LegacyFollowerBridge._on_follower_log(fake, terminal)

    assert published[-1].activity == WaypointFollowerState.ACTIVITY_FINISHED
    assert published[-1].goal_generation == 9
    assert published[-1].next_waypoint_index == len(route.waypoints)
    assert reasons[-1] == 'legacy_route_completion_verified'


def test_modern_follower_parameter_disables_compatibility_publisher():
    class Future:
        @staticmethod
        def result():
            return SimpleNamespace(result=SimpleNamespace(
                names=['reference_state_topic'],
            ))

    future = Future()
    removed = []
    reasons = []
    fake = SimpleNamespace(
        _parameter_future=future,
        _follower_parameters_available=False,
        _legacy_verified=True,
        _modern_follower=False,
        _remove_publisher=lambda: removed.append(True),
        _log_reason=reasons.append,
    )

    LegacyFollowerBridge._on_parameter_list(fake, future)

    assert fake._modern_follower is True
    assert fake._legacy_verified is False
    assert fake._follower_parameters_available is True
    assert removed == [True]
    assert reasons == ['modern_follower_native_state']


def test_legacy_parameter_list_requests_only_declared_required_names():
    callbacks = []

    class ParameterFuture:
        @staticmethod
        def add_done_callback(callback):
            callbacks.append(callback)

    parameter_future = ParameterFuture()
    requested = []
    list_future = SimpleNamespace(
        result=lambda: SimpleNamespace(
            result=SimpleNamespace(names=['waypoint_file', 'map_frame']),
        ),
    )
    fake = SimpleNamespace(
        _parameter_future=list_future,
        _on_parameters=lambda future: None,
        _parameter_client=SimpleNamespace(
            get_parameters=lambda names: (
                requested.append(tuple(names)) or parameter_future
            ),
        ),
        _modern_follower=True,
        _parameter_transport_failed=lambda reason: pytest.fail(reason),
    )

    LegacyFollowerBridge._on_parameter_list(fake, list_future)

    assert fake._modern_follower is False
    assert requested == [(
        'waypoint_file', 'navigation_mode', 'map_frame',
    )]
    assert fake._parameter_future is parameter_future
    assert callbacks == [fake._on_parameters]


def test_legacy_follower_parameters_load_exact_route_without_manual_selection(
    tmp_path,
):
    route = _route(tmp_path)
    values = [
        ParameterValue(
            type=ParameterType.PARAMETER_STRING,
            string_value=str(route.path),
        ),
        ParameterValue(
            type=ParameterType.PARAMETER_STRING,
            string_value='to_pose',
        ),
        ParameterValue(
            type=ParameterType.PARAMETER_STRING,
            string_value='map',
        ),
    ]

    class Future:
        @staticmethod
        def result():
            return SimpleNamespace(values=values)

    future = Future()
    events = []
    fake = SimpleNamespace(
        _parameter_future=future,
        _follower_parameters_available=False,
        _legacy_verified=False,
        _modern_follower=False,
        _route=None,
        _navigation_mode=None,
        _map_frame='map',
        _ensure_publisher=lambda: events.append('publisher'),
        _reset_goal_binding=lambda reason: events.append(('reset', reason)),
        _log_reason=lambda reason: events.append(('reason', reason)),
    )

    LegacyFollowerBridge._on_parameters(fake, future)

    assert fake._legacy_verified is True
    assert fake._modern_follower is False
    assert fake._follower_parameters_available is True
    assert fake._route.sha256 == route.sha256
    assert fake._navigation_mode == 'to_pose'
    assert events[0] == 'publisher'
    assert events[1] == ('reset', 'legacy_follower_configuration_changed')
    assert events[2][0] == 'reason'
    assert events[2][1].startswith('legacy_follower_verified route=')


def test_verified_arrival_commit_switches_legacy_route_without_public_param(
    tmp_path, monkeypatch,
):
    base_dir = tmp_path / 'base'
    arrival_dir = tmp_path / 'arrival'
    base_dir.mkdir()
    arrival_dir.mkdir()
    base = _route(base_dir)
    arrival = _route(arrival_dir, [
        (1, 20.0, 0.0, {}), (2, 22.0, 0.0, {}),
    ])
    arrival_map = tmp_path / 'arrival_map.yaml'
    arrival_map.write_text('image: arrival.pgm\n', encoding='utf-8')
    names = (
        'waypoint_file', 'navigation_mode', 'map_frame',
        'elevator_arrival_map_file', 'elevator_arrival_waypoint_file',
    )
    values = [ParameterValue(
        type=ParameterType.PARAMETER_STRING, string_value=value,
    ) for value in (
        str(base.path), 'to_pose', 'map', str(arrival_map), str(arrival.path),
    )]

    class Future:
        @staticmethod
        def result():
            return SimpleNamespace(values=values)

    now = [100.0]
    resets = []
    fake = SimpleNamespace(
        _parameter_future=Future(), _follower_parameters_available=False,
        _legacy_verified=False, _modern_follower=False, _route=None,
        _base_route=None, _arrival_selected=False,
        _navigation_mode=None, _map_frame='map',
        _ensure_publisher=lambda: None,
        _reset_goal_binding=resets.append,
        _log_reason=lambda reason: None,
        _log_info=lambda message: None,
        _completion_gate=SimpleNamespace(observe_log=lambda *a, **kw: None),
        _follower_log_node_name='koko_waypoint_follower',
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(
            nanoseconds=int(now[0] * 1e9))),
    )
    fake._select_arrival_route = lambda stamp: (
        LegacyFollowerBridge._select_arrival_route(fake, stamp)
    )
    monkeypatch.setattr(LegacyFollowerBridge, '_publish_completion_if_verified',
                        lambda self, now: False)

    def load():
        fake._parameter_future = Future()
        LegacyFollowerBridge._on_parameters(fake, fake._parameter_future, names)

    def emit(text, stamp, level=20, node='koko_waypoint_follower'):
        message = Log(name=node, level=level, msg=text)
        message.stamp = Time(sec=int(stamp), nanosec=0)
        LegacyFollowerBridge._on_follower_log(fake, message)

    ready = legacy_follower_bridge._ARRIVAL_READY_LOG
    start = f'[WP:{base.waypoints[-1].number}] waiting for elevator cycle'
    load()
    assert fake._route.sha256 == base.sha256
    emit(ready, 98)  # stale
    emit(ready, 100, node='other')
    emit(ready, 100, level=30)
    emit(ready, 100)  # fresh but no bound handoff
    assert fake._route.sha256 == base.sha256
    now[0] = 101
    emit(start, 101)
    assert fake._arrival_start is not None
    now[0] = 210  # real recorded wait was about 109 s; no timeout guess
    emit(ready, 210)
    assert fake._route.sha256 == arrival.sha256
    assert fake._arrival_map_path == arrival_map
    assert resets == ['legacy_follower_configuration_changed',
                      'legacy_elevator_arrival_route_verified']
    emit(ready, 210)  # duplicate must not reset goal or renew commitment
    assert len(resets) == 2
    load()  # same parameter snapshot retains the verified arrival route
    assert fake._route.sha256 == arrival.sha256
    assert fake._legacy_verified

    # A different optional route cannot inherit a prior commitment.
    changed_dir = tmp_path / 'changed'
    changed_dir.mkdir()
    changed = _route(changed_dir, [
        (1, 40.0, 0.0, {}), (2, 42.0, 0.0, {}),
    ])
    values[-1].string_value = str(changed.path)
    load()
    assert not fake._legacy_verified
    assert fake._route.sha256 == arrival.sha256

    # Fresh explicit route load invalidates the old handoff. Delayed old
    # success cannot adopt the new optional parameter values.
    now[0] = 211
    emit(f'Loaded {len(base.waypoints)} waypoints from {base.path}', 211)
    emit(ready, 210)
    load()
    assert not fake._arrival_selected
    assert fake._route.sha256 == base.sha256
    # A parameter change between the start and the commit revokes the start.
    now[0] = 212
    emit(start, 212)
    assert fake._arrival_start is not None
    values[-1].string_value = str(arrival.path)
    load()
    assert fake._arrival_start is None
    now[0] = 213
    emit(ready, 213)
    assert fake._route.sha256 == base.sha256


@pytest.mark.parametrize('outcome', ['success', 'failed', 'reload', 'elevator'])
def test_normal_map_handoff_requires_commit_and_new_goal(tmp_path, monkeypatch, outcome):
    """Exercise real Bridge callbacks with the public YAML unchanged."""
    routes = tmp_path / 'waypoints'
    maps = tmp_path / 'maps'
    routes.mkdir()
    maps.mkdir()

    def route(name, offset, destination=''):
        result = _route(routes, [
            (1, offset, 0., {}), (2, offset + 3., 0., {'change_map': destination}),
        ])
        return load_route(str(result.path.rename(routes / f'{name}.yaml')))

    base = route('base', 1., 'floor_b')
    floor_b = route('floor_b', 10., 'floor_c')
    floor_c = route('floor_c', 20.)
    for name in ('floor_b', 'floor_c'):
        (maps / f'{name}.yaml').touch()  # Supervisor verifies full signature separately.

    now = [100]
    names = ('waypoint_file', 'navigation_mode', 'map_frame', 'maps_dir',
             'elevator_arrival_map_file', 'elevator_arrival_waypoint_file')
    values = [ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=v)
              for v in (str(base.path), 'to_pose', 'map', str(maps),
                        str(maps / 'floor_c.yaml'), str(floor_c.path))]
    rclpy.init()
    bridge = LegacyFollowerBridge()
    try:
        monkeypatch.setattr(bridge, 'get_clock', lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(nanoseconds=now[0] * 10**9),
        ))
        monkeypatch.setattr(bridge, '_ensure_publisher', lambda: None)

        def poll():
            future = SimpleNamespace(result=lambda: SimpleNamespace(values=values))
            bridge._parameter_future = future
            bridge._on_parameters(future, names)

        def emit(text, stamp, level=20, node='koko_waypoint_follower'):
            bridge._on_follower_log(Log(name=node, level=level, msg=text, stamp=Time(sec=stamp)))

        def goal(byte, stamp):
            from action_msgs.msg import GoalStatus

            status = GoalStatus(status=GoalStatus.STATUS_EXECUTING)
            status.goal_info.goal_id.uuid = [byte] * 16
            status.goal_info.stamp = Time(sec=stamp)
            bridge._on_status('to_pose', GoalStatusArray(status_list=[status]))

        def plan(x, stamp):
            pose = PoseStamped()
            pose.pose.position.x = x
            msg = PathMessage(poses=[pose])
            msg.header.frame_id = 'map'
            msg.header.stamp = Time(sec=stamp)
            bridge._on_plan(msg)

        poll()
        goal(1, 100)
        plan(4., 100)
        assert bridge._resolve_progress(monotonic())[0].next_index == 1
        emit('Map floor_b ready; restarting at waypoint 1', 100, node='other')
        assert bridge._route == base
        now[0] = 101
        emit('Stopped at map boundary; switching to floor_b', 101)
        assert bridge._normal_handoff.blocked
        now[0] = 102
        if outcome == 'failed':
            emit('Map switch failed: timeout. Navigation is held stopped; '
                 'check the map/localization and restart waypoint following.', 102, level=40)
        elif outcome == 'reload':
            emit(f"Loaded 2 waypoints from '{base.path}', start=1", 102)
        now[0] = 103
        rejected = outcome in ('failed', 'reload')
        emit('Map floor_b ready; restarting at waypoint 1', 102 if rejected else 103)
        if rejected:
            assert bridge._normal_handoff.committed is None
            assert bridge._route == base
            assert bridge._normal_handoff.blocked == (outcome == 'failed')
            if outcome == 'reload':
                assert not bridge._legacy_verified
                poll()
                assert bridge._legacy_verified
                goal(1, 100)
                plan(4., 103)
                assert bridge._resolve_progress(monotonic())[0] is None
                goal(2, 103)
                plan(1., 103)
                assert bridge._resolve_progress(monotonic())[0].next_index == 0
            return

        assert bridge._route == floor_b
        poll()
        assert bridge._route == floor_b
        goal(1, 100)  # delayed /status cannot renew the old goal
        plan(10., 104)
        assert bridge._resolve_progress(monotonic())[1] == 'legacy_goal_precedes_normal_map_commit'
        goal(2, 104)
        plan(10., 102)  # even an exact matching endpoint is invalid before the handoff
        assert bridge._resolve_progress(monotonic())[0] is None
        plan(10., 104)
        assert bridge._resolve_progress(monotonic())[0].next_index == 0
        now[0] = 105
        if outcome == 'elevator':
            # The normal handoff changed the departure route internally.
            # The elevator start must bind to B although waypoint_file is A.
            emit('[WP:2] waiting for elevator cycle', 105)
            now[0] = 106
            emit(legacy_follower_bridge._ARRIVAL_READY_LOG, 106)
            assert bridge._route == floor_c
            assert bridge._normal_handoff.committed is None
            poll()
            assert bridge._route == floor_c
            return
        emit('Stopped at map boundary; switching to floor_c', 105)
        now[0] = 107
        goal(3, 107)  # action status is delivered before the Follower log
        emit('Map floor_c ready; restarting at waypoint 1', 106)
        assert bridge._route == floor_c
        plan(20., 107)
        assert bridge._resolve_progress(monotonic())[0].next_index == 0
        emit('Map floor_b ready; restarting at waypoint 1', 106)
        assert bridge._route == floor_c
    finally:
        bridge.destroy_node()
        rclpy.shutdown()


def test_parameter_service_loss_republishes_disallowed_wait():
    progress = SimpleNamespace(next_index=1, safe_end_index=2)
    published = []
    fake = SimpleNamespace(
        _legacy_verified=True,
        _modern_follower=False,
        _follower_parameters_available=False,
        _last_progress=progress,
        _query_parameters=lambda now: None,
        _publish_state=lambda item, activity, allowed: published.append(
            (item, activity, allowed)
        ),
    )

    LegacyFollowerBridge._tick(fake)

    assert published == [(
        progress,
        WaypointFollowerState.ACTIVITY_STARTING,
        False,
    )]


def test_disappearing_parameter_service_marks_transport_unavailable():
    reasons = []
    fake = SimpleNamespace(
        _parameter_future=None,
        _next_parameter_query=0.0,
        _parameter_client=SimpleNamespace(
            services_are_ready=lambda: False,
        ),
        _follower_parameters_available=True,
        get_parameter=lambda name: SimpleNamespace(value=2.0),
        _log_reason=reasons.append,
    )

    LegacyFollowerBridge._query_parameters(fake, 10.0)

    assert fake._next_parameter_query == 12.0
    assert fake._follower_parameters_available is False
    assert reasons == ['follower_parameter_service_unavailable']


def test_parameter_service_recovery_restores_verified_navigation():
    progress = SimpleNamespace(next_index=1, safe_end_index=2)
    published = []
    reasons = []
    fake = SimpleNamespace(
        _legacy_verified=True,
        _modern_follower=False,
        _follower_parameters_available=True,
        _last_progress=progress,
        _query_parameters=lambda now: None,
        _resolve_progress=lambda now: (progress, 'legacy_progress_verified'),
        _publish_state=lambda item, activity, allowed: published.append(
            (item, activity, allowed)
        ),
        _log_reason=reasons.append,
    )

    LegacyFollowerBridge._tick(fake)

    assert published == [(
        progress,
        WaypointFollowerState.ACTIVITY_NAVIGATING,
        True,
    )]
    assert reasons == ['legacy_progress_verified']


def test_parameter_query_failure_preserves_route_for_safe_hold():
    class Future:
        @staticmethod
        def result():
            raise RuntimeError('service disconnected')

    future = Future()
    reasons = []
    fake = SimpleNamespace(
        _parameter_future=future,
        _follower_parameters_available=True,
        _legacy_verified=True,
        _parameter_transport_failed=lambda reason: (
            setattr(fake, '_follower_parameters_available', False),
            reasons.append(reason),
        ),
        _log_reason=reasons.append,
    )

    LegacyFollowerBridge._on_parameters(fake, future)

    assert fake._follower_parameters_available is False
    assert fake._legacy_verified is True
    assert reasons == [
        'follower_parameter_query_failed service disconnected'
    ]


def test_empty_parameter_response_is_diagnostic_and_fail_closed():
    class Future:
        @staticmethod
        def result():
            return SimpleNamespace(values=[])

    future = Future()
    reasons = []
    fake = SimpleNamespace(
        _parameter_future=future,
        _follower_parameters_available=True,
        _legacy_verified=True,
        _parameter_transport_failed=lambda reason: (
            setattr(fake, '_follower_parameters_available', False),
            reasons.append(reason),
        ),
    )

    LegacyFollowerBridge._on_parameters(fake, future)

    assert fake._legacy_verified is True
    assert fake._follower_parameters_available is False
    assert reasons == [
        'follower_parameter_response_incomplete expected=3 actual=0'
    ]


def test_real_jazzy_parameter_service_recovers_after_legacy_follower_start(
    tmp_path, monkeypatch,
):
    route = _route(tmp_path)
    log_dir = tmp_path / 'ros-log'
    log_dir.mkdir()
    monkeypatch.setenv('ROS_LOG_DIR', str(log_dir))
    rclpy.init(args=[
        '--ros-args',
        '-p', 'follower_node_name:=/legacy_parameter_test_follower',
        '-p', 'parameter_poll_sec:=0.05',
        '-p', 'publish_period_sec:=0.05',
    ])
    bridge = LegacyFollowerBridge()
    follower = None
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(bridge)
    try:
        unavailable_deadline = monotonic() + 0.25
        while monotonic() < unavailable_deadline:
            executor.spin_once(timeout_sec=0.05)
        assert bridge._follower_parameters_available is False
        assert bridge._publisher is None

        follower = Node('legacy_parameter_test_follower')
        follower.declare_parameter('waypoint_file', str(route.path))
        follower.declare_parameter('navigation_mode', 'to_pose')
        follower.declare_parameter('map_frame', 'map')
        executor.add_node(follower)

        ready_deadline = monotonic() + 3.0
        while (
            (not bridge._legacy_verified or bridge._publisher is None)
            and monotonic() < ready_deadline
        ):
            executor.spin_once(timeout_sec=0.05)

        assert bridge._legacy_verified is True
        assert bridge._follower_parameters_available is True
        assert bridge._modern_follower is False
        assert bridge._route.sha256 == route.sha256
        assert bridge._publisher is not None
        assert bridge.count_publishers(
            '/waypoint_follower/reference_state'
        ) == 1
    finally:
        for timer in bridge.timers:
            timer.cancel()
        drain_deadline = monotonic() + 1.0
        while (
            bridge._parameter_future is not None
            and monotonic() < drain_deadline
        ):
            executor.spin_once(timeout_sec=0.05)
        for _ in range(4):
            executor.spin_once(timeout_sec=0.05)
        executor.remove_node(bridge)
        if follower is not None:
            executor.remove_node(follower)
        executor.shutdown()
        bridge.destroy_node()
        if follower is not None:
            follower.destroy_node()
        rclpy.try_shutdown()


def test_dedicated_launch_starts_bridge_without_control_interfaces():
    package = Path(__file__).parents[1]
    launch = (
        package / 'launch' / 'launcher2_reference_ar.launch.py'
    ).read_text(encoding='utf-8')
    bridge = (
        package / 'ar_reference_planner' / 'legacy_follower_bridge.py'
    ).read_text(encoding='utf-8')

    assert "executable='legacy_follower_reference_bridge'" in launch
    assert "'plan_topic': '/plan'" in launch
    assert 'ActionClient' not in bridge
    assert 'cmd_vel' not in bridge
    assert 'send_goal' not in bridge
    assert "'reference_state_topic'" in bridge
    assert 'modern_follower_native_state' in bridge


def test_scoped_follower_list_service_skips_unrelated_parameter_services():
    # The bridge needs only read-only ListParameters, not set services.
    from types import SimpleNamespace
    requests = []

    class Future:
        def add_done_callback(self, callback):
            self.callback = callback

    future = Future()
    scoped = SimpleNamespace(
        service_is_ready=lambda: True,
        call_async=lambda req: requests.append(req) or future,
    )
    fake = SimpleNamespace(
        _parameter_future=None, _next_parameter_query=0.0,
        _parameter_list_service=scoped,
        _parameter_client=SimpleNamespace(
            services_are_ready=lambda: False,
        ),
        _follower_parameters_available=False,
        get_parameter=lambda name: SimpleNamespace(value=1.0),
        _log_reason=lambda reason: None,
        _on_parameter_list=lambda result: None,
    )
    LegacyFollowerBridge._query_parameters(fake, 10.0)
    assert len(requests) == 1
    assert requests[0].prefixes == [
        'reference_state_topic',
        'elevator_arrival_map_file',
        'elevator_arrival_waypoint_file',
        'maps_dir',
    ]
    assert requests[0].depth == 1
    assert fake._parameter_future is future


def test_scoped_follower_get_service_preserves_legacy_parameter_names():
    from types import SimpleNamespace
    requested = []

    class Future:
        def add_done_callback(self, callback):
            self.callback = callback

    list_future = SimpleNamespace(
        result=lambda: SimpleNamespace(result=SimpleNamespace(names=[]))
    )
    get_future = Future()
    fake = SimpleNamespace(
        _parameter_future=list_future,
        _parameter_get_service=SimpleNamespace(
            service_is_ready=lambda: True,
            call_async=lambda req: requested.append(list(req.names)) or get_future,
        ),
        _parameter_client=SimpleNamespace(
            get_parameters=lambda names: (_ for _ in ()).throw(
                AssertionError('legacy generic client was incorrectly used')
            ),
        ),
        _modern_follower=True,
        _on_parameters=lambda result: None,
        _parameter_transport_failed=lambda reason: (_ for _ in ()).throw(
            AssertionError(reason)
        ),
    )
    LegacyFollowerBridge._on_parameter_list(fake, list_future)
    assert requested == [['waypoint_file', 'navigation_mode', 'map_frame']]
    assert fake._parameter_future is get_future


def test_goal_generation_increases_across_bridge_restart(monkeypatch):
    """New bridge instance starts at zero but cannot reuse a prior epoch."""
    times = iter((1000, 1100, 1200, 1200))
    monkeypatch.setattr(legacy_follower_bridge, 'monotonic_ns', lambda: next(times))
    allocate = legacy_follower_bridge.next_goal_generation
    old_configuration = allocate(0)
    old_goal = allocate(old_configuration)
    restarted = allocate(0)
    new_goal = allocate(restarted)
    assert old_configuration < old_goal < restarted < new_goal
    # uint64 fields must carry the large boot-local identifier without loss.
    state = WaypointFollowerState()
    state.goal_generation = new_goal
    assert state.goal_generation == new_goal


def test_generation_is_monotonic_in_separate_bridge_processes():
    """Exercise the real clock across two independently started processes."""
    code = ('from ar_reference_planner.legacy_follower_bridge import '
            'next_goal_generation; print(next_goal_generation(0))')
    old = int(subprocess.check_output(
        [sys.executable, '-c', code], text=True, timeout=10).strip())
    restarted = int(subprocess.check_output(
        [sys.executable, '-c', code], text=True, timeout=10).strip())
    assert 0 < old < restarted < 2**64
