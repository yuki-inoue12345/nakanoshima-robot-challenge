"""
Read-only compatibility bridge for the Launcher2 legacy follower.

The bridge publishes the existing typed state contract only after it has
verified the legacy follower parameters, an active Nav2 goal UUID, and a new
plan endpoint that uniquely matches the selected route.  It remains silent
when the modern follower's native ``reference_state_topic`` parameter exists.
"""

import math
from pathlib import Path
import re
from time import monotonic, monotonic_ns

from action_msgs.msg import GoalStatus, GoalStatusArray
from nav2_msgs.action import NavigateThroughPoses, NavigateToPose
from nav_msgs.msg import Path as PathMessage
from rcl_interfaces.msg import Log, ParameterType
from rcl_interfaces.srv import GetParameters, ListParameters
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import (
    DurabilityPolicy,
    qos_profile_action_status_default,
    QoSProfile,
    ReliabilityPolicy,
)
from robotbase_waypoint_interfaces.msg import WaypointFollowerState

from .legacy_compatibility import resolve_legacy_progress
from .legacy_completion import LegacyCompletionGate
from .route import load_route
from .runtime_selection import follower_maps_directory, NormalMapHandoff


_ACTIVE_STATUSES = {
    GoalStatus.STATUS_ACCEPTED,
    GoalStatus.STATUS_EXECUTING,
}

_ARRIVAL_READY_LOG = (
    'Elevator destination map ready; starting arrival waypoints'
)
_ARRIVAL_START_LOG = re.compile(r'\[WP:(\d+)\] waiting for elevator cycle')
_ROUTE_LOADED_LOG = re.compile(r'Loaded \d+ waypoints from .+')
_BASE_PARAMETER_NAMES = ('waypoint_file', 'navigation_mode', 'map_frame')
_ARRIVAL_PARAMETER_NAMES = (
    'elevator_arrival_map_file', 'elevator_arrival_waypoint_file',
)
_OPTIONAL_PARAMETER_NAMES = (*_ARRIVAL_PARAMETER_NAMES, 'maps_dir')


def next_goal_generation(previous: int) -> int:
    """
    Allocate a boot-local uint64 generation across bridge restarts.

    On the production host the monotonic clock is shared by processes. Use
    its nanosecond value on every verified binding change, not just startup.
    A host reboot restarts Viewer/Supervisor as well. No file, ROS contract,
    robot controller or action client is changed.
    """
    return max(int(previous) + 1, monotonic_ns())


def _goal_uuid(goal_info) -> str:
    values = bytes(int(value) & 0xff for value in goal_info.goal_id.uuid)
    return values.hex()


def _ros_stamp_seconds(stamp) -> float | None:
    """Return a valid ROS source timestamp, excluding the unknown zero stamp."""
    try:
        sec = int(stamp.sec)
        nanosec = int(stamp.nanosec)
    except (AttributeError, TypeError, ValueError):
        return None
    if sec < 0 or not 0 <= nanosec < 1_000_000_000:
        return None
    value = float(sec) + float(nanosec) * 1e-9
    return value if value > 0.0 and math.isfinite(value) else None


class LegacyFollowerBridge(Node):
    """Convert only independently verifiable legacy observations to state."""

    def __init__(self) -> None:
        super().__init__('legacy_follower_reference_bridge')
        defaults = {
            'follower_node_name': '/koko_waypoint_follower',
            'output_topic': '/waypoint_follower/reference_state',
            'plan_topic': '/plan',
            'parameter_poll_sec': 1.0,
            'publish_period_sec': 0.20,
            'action_status_timeout_sec': 2.5,
            'plan_timeout_sec': 6.5,
            'endpoint_tolerance_m': 0.40,
            'endpoint_separation_m': 0.20,
            'completion_evidence_window_sec': 2.0,
            'completion_followup_window_sec': 120.0,
            'follower_log_node_name': 'koko_waypoint_follower',
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self._validate_parameters()
        follower_name = str(self.get_parameter('follower_node_name').value).rstrip('/')
        # Probe ONLY services actually required by this read-only bridge.
        # AsyncParameterClient.services_are_ready() checks unrelated parameter
        # mutation services too, which can strand the bridge at startup.
        self._parameter_client = AsyncParameterClient(self, follower_name)
        self._parameter_list_service = self.create_client(
            ListParameters, follower_name + '/list_parameters'
        )
        self._parameter_get_service = self.create_client(
            GetParameters, follower_name + '/get_parameters'
        )
        self._parameter_future = None
        self._parameter_future_since = None
        self._next_parameter_query = monotonic()
        self._legacy_verified = False
        self._modern_follower = False
        self._follower_parameters_available = False
        self._route = None
        self._base_route = None
        self._base_route_path = None
        self._normal_handoff = NormalMapHandoff()
        self._normal_map_directory = None
        self._arrival_route = None
        self._arrival_map_path = None
        self._arrival_selected = False
        self._arrival_ready_stamp = None
        self._arrival_event_stamp = -math.inf
        self._arrival_configuration = None
        self._arrival_start = None
        self._arrival_commit_configuration = None
        self._navigation_mode = None
        self._map_frame = 'map'
        self._publisher = None
        self._active_goals = {'to_pose': (), 'through_poses': ()}
        self._status_received_at = {'to_pose': None, 'through_poses': None}
        self._last_goal_statuses = {'to_pose': {}, 'through_poses': {}}
        self._goal_start_stamps = {'to_pose': {}, 'through_poses': {}}
        self._goal_uuid = None
        self._goal_generation = 0
        self._plan_sequence = 0
        self._minimum_plan_sequence = 1
        self._plan_endpoint = None
        self._plan_received_at = None
        self._to_pose_feedback = None
        self._through_feedback = None
        self._last_progress = None
        self._last_reason = None
        self._follower_log_node_name = str(
            self.get_parameter('follower_log_node_name').value
        )
        self._completion_gate = LegacyCompletionGate(
            self._follower_log_node_name,
            float(self.get_parameter('completion_evidence_window_sec').value),
            float(self.get_parameter('completion_followup_window_sec').value),
        )

        self.create_subscription(
            PathMessage,
            str(self.get_parameter('plan_topic').value),
            self._on_plan,
            10,
        )
        self.create_subscription(
            GoalStatusArray,
            '/navigate_to_pose/_action/status',
            lambda message: self._on_status('to_pose', message),
            qos_profile_action_status_default,
        )
        self.create_subscription(
            GoalStatusArray,
            '/navigate_through_poses/_action/status',
            lambda message: self._on_status('through_poses', message),
            qos_profile_action_status_default,
        )
        self.create_subscription(
            NavigateToPose.Impl.FeedbackMessage,
            '/navigate_to_pose/_action/feedback',
            self._on_to_pose_feedback,
            10,
        )
        self.create_subscription(
            NavigateThroughPoses.Impl.FeedbackMessage,
            '/navigate_through_poses/_action/feedback',
            self._on_through_feedback,
            10,
        )
        self.create_subscription(Log, '/rosout', self._on_follower_log, 100)
        period = float(self.get_parameter('publish_period_sec').value)
        self.create_timer(period, self._tick)
        self.get_logger().info(
            'legacy_follower_bridge_started mode=read_only fail_closed=true'
        )

    def _validate_parameters(self) -> None:
        for name in (
            'parameter_poll_sec',
            'publish_period_sec',
            'action_status_timeout_sec',
            'plan_timeout_sec',
            'endpoint_tolerance_m',
            'completion_evidence_window_sec',
            'completion_followup_window_sec',
        ):
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} must be finite and positive')
        separation = float(self.get_parameter('endpoint_separation_m').value)
        if not math.isfinite(separation) or separation < 0.0:
            raise ValueError(
                'endpoint_separation_m must be finite and non-negative'
            )
        if float(self.get_parameter('completion_followup_window_sec').value) < float(
            self.get_parameter('completion_evidence_window_sec').value
        ):
            raise ValueError(
                'completion_followup_window_sec must not be shorter than '
                'completion_evidence_window_sec'
            )

    def _state_qos(self) -> QoSProfile:
        return QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

    def _ensure_publisher(self) -> None:
        if self._publisher is None:
            topic = str(self.get_parameter('output_topic').value)
            self._publisher = self.create_publisher(
                WaypointFollowerState,
                topic,
                self._state_qos(),
            )
            self._log_info(
                f'legacy_follower_state_publisher_created topic={topic}'
            )

    def _remove_publisher(self) -> None:
        if self._publisher is not None:
            self.destroy_publisher(self._publisher)
            self._publisher = None

    def _reset_goal_binding(self, reason: str) -> None:
        """Invalidate all observations that belonged to an earlier route."""
        self._goal_uuid = None
        self._goal_generation = next_goal_generation(self._goal_generation)
        self._plan_endpoint = None
        self._plan_received_at = None
        self._to_pose_feedback = None
        self._through_feedback = None
        self._last_progress = None
        completion_gate = getattr(self, '_completion_gate', None)
        if completion_gate is not None:
            completion_gate.reset(reason)
        self._minimum_plan_sequence = self._plan_sequence + 1
        self._log_reason(reason)

    def _query_parameters(self, now: float) -> None:
        if self._parameter_future is not None:
            started = getattr(self, '_parameter_future_since', None)
            if started is None or now - started < 2.5:
                return
            # An RPC can remain unresolved if the Follower restarts between
            # readiness and call_async. Discard the stale future and retry.
            self._parameter_future = None
            self._follower_parameters_available = False
            self._log_reason('follower_parameter_response_timeout')
        if now < self._next_parameter_query:
            return
        poll = float(self.get_parameter('parameter_poll_sec').value)
        self._next_parameter_query = now + poll
        list_service = getattr(self, '_parameter_list_service', None)
        ready = (
            list_service.service_is_ready()
            if list_service is not None
            else self._parameter_client.services_are_ready()
        )
        if not ready:
            self._follower_parameters_available = False
            self._log_reason(
                'follower_parameter_list_service_unavailable'
                if list_service is not None else 'follower_parameter_service_unavailable'
            )
            return
        # Do not include the optional modern-only reference_state_topic in a
        # GetParameters request.  Jazzy's rclpy parameter service returns an
        # empty value array when any requested name is undeclared, which made
        # all three valid legacy parameters appear missing.  Listing the exact
        # optional name first works for both declared and undeclared cases.
        if list_service is None:
            future = self._parameter_client.list_parameters(
                prefixes=[
                    'reference_state_topic', *_OPTIONAL_PARAMETER_NAMES,
                ],
                depth=1,
            )
        else:
            request = ListParameters.Request()
            request.prefixes = [
                'reference_state_topic', *_OPTIONAL_PARAMETER_NAMES,
            ]
            request.depth = 1
            future = list_service.call_async(request)
        self._parameter_future = future
        self._parameter_future_since = now
        future.add_done_callback(self._on_parameter_list)

    def _parameter_transport_failed(self, reason: str) -> None:
        """Keep a known route fail-closed while its parameter link is down."""
        self._follower_parameters_available = False
        self._log_reason(reason)

    def _on_parameter_list(self, future) -> None:
        if future is not self._parameter_future:
            return  # Ignore a timed-out RPC after the next retry started.
        self._parameter_future = None
        try:
            names = tuple(str(name) for name in future.result().result.names)
        except Exception as error:  # noqa: BLE001 - ROS service transport
            self._parameter_transport_failed(
                f'follower_parameter_list_failed {error}'
            )
            return
        if 'reference_state_topic' in names:
            self._follower_parameters_available = True
            self._modern_follower = True
            self._legacy_verified = False
            self._remove_publisher()
            self._log_reason('modern_follower_native_state')
            return

        self._modern_follower = False
        request_names = list(_BASE_PARAMETER_NAMES)
        request_names.extend(
            name for name in _OPTIONAL_PARAMETER_NAMES if name in names
        )
        try:
            get_service = getattr(self, '_parameter_get_service', None)
            if get_service is None:
                parameter_future = self._parameter_client.get_parameters(
                    request_names
                )
            else:
                if not get_service.service_is_ready():
                    self._parameter_transport_failed(
                        'follower_parameter_get_service_unavailable'
                    )
                    return
                request = GetParameters.Request()
                request.names = request_names
                parameter_future = get_service.call_async(request)
        except Exception as error:  # noqa: BLE001 - ROS service transport
            self._parameter_transport_failed(
                f'follower_parameter_query_start_failed {error}'
            )
            return
        self._parameter_future = parameter_future
        self._parameter_future_since = monotonic()
        self._parameter_request_names = tuple(request_names)
        parameter_future.add_done_callback(self._on_parameters)

    def _on_parameters(self, future, requested_names=None) -> None:
        if future is not self._parameter_future:
            return
        if requested_names is None:
            requested_names = getattr(
                self, '_parameter_request_names', _BASE_PARAMETER_NAMES
            )
        self._parameter_future = None
        try:
            values = list(future.result().values)
        except Exception as error:  # noqa: BLE001 - ROS service transport
            # Keep the last verified route identity so the timer can continue
            # publishing a disallowed waiting-for-navigation snapshot. Clearing it
            # here would let the last NAVIGATING heartbeat age out and could
            # briefly expose path-derived UI again after a subscriber restart.
            self._parameter_transport_failed(
                f'follower_parameter_query_failed {error}'
            )
            return
        if len(values) != len(requested_names):
            self._parameter_transport_failed(
                'follower_parameter_response_incomplete '
                f'expected={len(requested_names)} actual={len(values)}'
            )
            return
        self._follower_parameters_available = True
        if (
            values[0].type != ParameterType.PARAMETER_STRING
            or values[1].type != ParameterType.PARAMETER_STRING
        ):
            self._legacy_verified = False
            self._log_reason('legacy_follower_required_parameter_missing')
            return
        parameters = dict(zip(requested_names, values))
        route_path = Path(parameters['waypoint_file'].string_value).expanduser()
        mode = parameters['navigation_mode'].string_value
        frame = (
            parameters['map_frame'].string_value
            if parameters['map_frame'].type == ParameterType.PARAMETER_STRING
            else 'map'
        )
        try:
            route = load_route(str(route_path))
            if mode not in ('to_pose', 'through_poses'):
                raise ValueError(f'invalid navigation_mode={mode!r}')
            if not route_path.is_absolute():
                raise ValueError('waypoint_file is not absolute')
        except (OSError, ValueError) as error:
            self._legacy_verified = False
            self._log_reason(f'legacy_follower_configuration_invalid {error}')
            return
        arrival_route = None
        arrival_map_path = None
        arrival_map_value = parameters.get('elevator_arrival_map_file')
        arrival_route_value = parameters.get('elevator_arrival_waypoint_file')
        try:
            if (
                arrival_map_value is not None
                and arrival_route_value is not None
                and arrival_map_value.type == ParameterType.PARAMETER_STRING
                and arrival_route_value.type == ParameterType.PARAMETER_STRING
                and arrival_map_value.string_value.strip()
                and arrival_route_value.string_value.strip()
            ):
                arrival_map_path = Path(
                    arrival_map_value.string_value
                ).expanduser()
                arrival_route_path = Path(
                    arrival_route_value.string_value
                ).expanduser()
                if not arrival_map_path.is_absolute():
                    raise ValueError('elevator_arrival_map_file is not absolute')
                if not arrival_route_path.is_absolute():
                    raise ValueError(
                        'elevator_arrival_waypoint_file is not absolute'
                    )
                if not arrival_map_path.is_file():
                    raise FileNotFoundError(arrival_map_path)
                arrival_route = load_route(str(arrival_route_path))
        except (OSError, ValueError) as error:
            # Optional handoff data is never allowed to invalidate the normal
            # route.  It only disables the elevator-arrival recovery path.
            arrival_route = None
            arrival_map_path = None
            self._log_reason(
                f'legacy_elevator_arrival_configuration_invalid {error}'
            )
        base_changed = (
            getattr(self, '_base_route', None) is not None
            and (self._base_route.sha256 != route.sha256
                 or self._base_route.path != route.path
                 or self._navigation_mode != mode or self._map_frame != frame)
        )
        if base_changed:
            self._arrival_selected = False
            self._arrival_ready_stamp = None
            self._arrival_start = None
            self._arrival_commit_configuration = None
        normal = getattr(self, '_normal_handoff', None)
        if normal is not None:
            directory = follower_maps_directory(parameters, route.path)
            if (base_changed or (self._normal_map_directory is not None
                                 and self._normal_map_directory != directory)):
                normal.blocked = normal.blocked or normal.committed is not None
                normal.pending = normal.committed = None
            self._normal_map_directory = directory
        configuration = None if arrival_route is None else (
            route.path, route.sha256, mode, frame,
            arrival_route.path, arrival_route.sha256,
            arrival_map_path.resolve(),
        )
        # An old commitment cannot authorize a different optional parameter
        # snapshot, including an arrival YAML modified in place.
        if configuration != getattr(self, '_arrival_configuration', None):
            self._arrival_start = None
        self._arrival_configuration = configuration
        self._base_route = route
        self._base_route_path = route_path
        self._arrival_route = arrival_route
        self._arrival_map_path = arrival_map_path
        if getattr(self, '_arrival_selected', False) and (
            configuration is None or configuration != getattr(
                self, '_arrival_commit_configuration', None
            )
        ):
            self._legacy_verified = False
            self._log_reason('legacy_elevator_arrival_commit_configuration_changed')
            return
        selected_route = (
            arrival_route
            if getattr(self, '_arrival_selected', False)
            and arrival_route is not None
            else route
        )
        if normal is not None and normal.committed is not None:
            selected_route = normal.committed.route
        identity = (selected_route.sha256, mode, frame)
        previous = None if self._route is None else (
            self._route.sha256,
            self._navigation_mode,
            self._map_frame,
        )
        self._route = selected_route
        self._navigation_mode = mode
        self._map_frame = frame
        self._legacy_verified = True
        self._ensure_publisher()
        if identity != previous:
            self._reset_goal_binding('legacy_follower_configuration_changed')
        self._log_reason(
            'legacy_follower_verified '
            f'route={selected_route.sha256[:12]} mode={mode}'
        )

    def _select_arrival_route(self, source_stamp: float) -> bool:
        """Adopt only the route the Follower explicitly committed to run."""
        route = getattr(self, '_arrival_route', None)
        map_path = getattr(self, '_arrival_map_path', None)
        configuration = getattr(self, '_arrival_configuration', None)
        start = getattr(self, '_arrival_start', None)
        if (route is None or map_path is None or configuration is None
                or start is None or start[1] != configuration
                or source_stamp <= start[0]
                or not getattr(self, '_legacy_verified', False)
                or not getattr(self, '_follower_parameters_available', False)):
            self._log_reason('legacy_elevator_arrival_commit_unbound')
            return False
        # Consume the observed start once; never associate this log with a
        # later, unknown parameter response. Long elevator waits are valid.
        self._arrival_start = None
        self._arrival_selected = True
        self._arrival_ready_stamp = source_stamp
        self._arrival_commit_configuration = configuration
        self._route = route
        self._reset_goal_binding('legacy_elevator_arrival_route_verified')
        # Cross-topic DDS ordering can deliver the new action status before
        # this rosout message. Rebind only a unique fresh goal whose source
        # start timestamp proves that it began after the commitment. The plan
        # cache remains empty and still needs a new matching endpoint.
        mode = self._navigation_mode
        active = getattr(self, '_active_goals', {}).get(mode, ())
        if len(active) == 1:
            started = getattr(self, '_goal_start_stamps', {}).get(
                mode, {}
            ).get(active[0])
            if started is not None and started >= source_stamp:
                goal, _reason = self._active_goal(monotonic())
                if goal == active[0]:
                    self._goal_uuid = goal
        self._log_info(
            'legacy_elevator_arrival_route_selected '
            f'route={route.sha256[:12]} map={map_path}'
        )
        return True

    def _on_status(self, mode: str, message: GoalStatusArray) -> None:
        completion_gate = getattr(self, '_completion_gate', None)
        if completion_gate is not None and mode == self._navigation_mode:
            now = monotonic()
            for item in message.status_list:
                completion_gate.observe_status(
                    _goal_uuid(item.goal_info), int(item.status), now,
                )
        if not hasattr(self, '_goal_start_stamps'):
            self._goal_start_stamps = {'to_pose': {}, 'through_poses': {}}
        self._goal_start_stamps[mode] = {
            _goal_uuid(item.goal_info): _ros_stamp_seconds(item.goal_info.stamp)
            for item in message.status_list
        }
        active = tuple(
            sorted(
                _goal_uuid(item.goal_info)
                for item in message.status_list
                if int(item.status) in _ACTIVE_STATUSES
            )
        )
        self._active_goals[mode] = active
        # Action status is event-driven, not a periodic heartbeat. Retain
        # the exact terminal UUID observation, never infer it from an empty
        # cache or a disappearance from the status list.
        if not hasattr(self, '_last_goal_statuses'):
            self._last_goal_statuses = {'to_pose': {}, 'through_poses': {}}
        self._last_goal_statuses[mode] = {
            _goal_uuid(item.goal_info): int(item.status)
            for item in message.status_list
        }
        self._status_received_at[mode] = monotonic()
        if mode != self._navigation_mode:
            return
        if len(active) == 1 and active[0] != self._goal_uuid:
            previous_progress = self._last_progress
            self._goal_uuid = active[0]
            self._goal_generation = next_goal_generation(self._goal_generation)
            self._plan_endpoint = None
            self._plan_received_at = None
            self._to_pose_feedback = None
            self._through_feedback = None
            self._last_progress = None
            if completion_gate is not None:
                completion_gate.reset('nav2_goal_changed')
            self._minimum_plan_sequence = self._plan_sequence + 1
            if previous_progress is not None:
                # Invalidate the old goal immediately.  Keeping its verified
                # index in a disallowed transition snapshot is safer than
                # leaving the preceding navigating heartbeat valid until its
                # timeout while the replacement plan is being generated.
                self._publish_state(
                    previous_progress,
                    WaypointFollowerState.ACTIVITY_TRANSITIONING,
                    False,
                )
            self._log_reason('waiting_for_plan_after_nav2_goal_change')

    def _on_plan(self, message: PathMessage) -> None:
        self._plan_sequence += 1
        boundary = LegacyFollowerBridge._normal_goal_boundary(self)
        if boundary:
            stamp = getattr(message.header, 'stamp', None)
            ns = 0 if stamp is None else stamp.sec * 10**9 + stamp.nanosec
            goal_stamp = self._goal_start_stamps.get(self._navigation_mode, {}).get(
                self._goal_uuid
            )
            if (ns <= boundary or goal_stamp is None
                    or ns < round(goal_stamp * 1e9)):
                return
        if not message.poses or str(message.header.frame_id) != self._map_frame:
            self._plan_endpoint = None
            self._plan_received_at = None
            return
        position = message.poses[-1].pose.position
        x, y = float(position.x), float(position.y)
        if not math.isfinite(x) or not math.isfinite(y):
            self._plan_endpoint = None
            self._plan_received_at = None
            return
        self._plan_endpoint = (x, y, self._plan_sequence)
        self._plan_received_at = monotonic()

    def _on_through_feedback(self, message) -> None:
        try:
            goal_uuid = bytes(int(value) & 0xff for value in message.goal_id.uuid).hex()
            remaining = int(message.feedback.number_of_poses_remaining)
        except (AttributeError, TypeError, ValueError):
            return
        self._through_feedback = (goal_uuid, remaining, monotonic())

    def _on_to_pose_feedback(self, message) -> None:
        """Record only the UUID and receipt time as positive goal liveness."""
        try:
            goal_uuid = bytes(
                int(value) & 0xff for value in message.goal_id.uuid
            ).hex()
        except (AttributeError, TypeError, ValueError):
            return
        self._to_pose_feedback = (goal_uuid, monotonic())

    def _on_follower_log(self, message: Log) -> None:
        """Collect completion evidence only from the configured Follower."""
        gate = getattr(self, '_completion_gate', None)
        if gate is None:
            return
        now = monotonic()
        source_stamp = _ros_stamp_seconds(message.stamp)
        expected_name = getattr(self, '_follower_log_node_name', None)
        if expected_name is None:
            try:
                expected_name = self.get_parameter(
                    'follower_log_node_name'
                ).value
            except AttributeError:
                expected_name = None
        expected_name = (
            None if expected_name is None else str(expected_name).lstrip('/')
        )
        ros_now = None
        if expected_name is not None:
            clock_value = self.get_clock().now()
            nanoseconds = getattr(clock_value, 'nanoseconds', None)
            ros_now = (
                None if nanoseconds is None else nanoseconds * 1e-9
            )
        fresh_follower_log = (
            source_stamp is not None
            and expected_name is not None and ros_now is not None
            and str(message.name).lstrip('/') == expected_name
            and -0.25 <= ros_now - source_stamp <= 1.5
        )
        text = str(message.msg).strip()
        if fresh_follower_log:
            normal = getattr(self, '_normal_handoff', None)
            event = '' if normal is None else normal.observe(
                message, nanoseconds, expected_name, self._route,
                getattr(self, '_normal_map_directory', None),
            )
            if event == 'blocked':
                if self._last_progress is not None:
                    self._publish_state(
                        self._last_progress, WaypointFollowerState.ACTIVITY_TRANSITIONING, False,
                    )
                self._reset_goal_binding('legacy_normal_map_waiting')
            elif event == 'ready':
                self._arrival_selected = False
                self._arrival_start = None
                self._route = normal.committed.route
                self._reset_goal_binding('legacy_normal_map_route_verified')
                goal, _reason = self._active_goal(now)
                if goal is not None:
                    self._goal_uuid = goal  # Also covers status delivered before rosout.
            elif event == 'reload':
                self._legacy_verified = False
                self._follower_parameters_available = False
                self._parameter_future = None
                self._next_parameter_query = now
                self._reset_goal_binding('legacy_normal_map_follower_reloaded')
            level = int(message.level)
            start = _ARRIVAL_START_LOG.fullmatch(text) if level == 20 else None
            loaded = level == 20 and _ROUTE_LOADED_LOG.fullmatch(text)
            ready = level == 20 and text == _ARRIVAL_READY_LOG
            fault = level == 40 and text.endswith('; no next waypoint will be sent')
            if ((start or loaded or ready or fault)
                    and source_stamp > getattr(self, '_arrival_event_stamp', -math.inf)):
                self._arrival_event_stamp = source_stamp
                if loaded:
                    # An observed Follower route load/restart revokes the old
                    # handoff even when the public route hash is unchanged.
                    self._arrival_selected = False
                    self._arrival_ready_stamp = None
                    self._arrival_start = None
                    self._arrival_commit_configuration = None
                    base = getattr(self, '_base_route', None)
                    if base is not None and (
                            self._route is None or self._route.sha256 != base.sha256):
                        self._route = base
                        self._reset_goal_binding('legacy_follower_new_route_loaded')
                elif fault:
                    self._arrival_start = None
                elif start:
                    configuration = getattr(self, '_arrival_configuration', None)
                    base = getattr(self, '_base_route', None)
                    departure = (normal.committed.route if normal is not None
                                 and normal.committed is not None else base)
                    if (configuration is not None and departure is not None
                            and self._route is not None
                            and self._route.sha256 == departure.sha256
                            and not (normal is not None and normal.blocked)
                            and not getattr(self, '_arrival_selected', False)
                            and getattr(self, '_legacy_verified', False)
                            and getattr(self, '_follower_parameters_available', False)
                            and any(w.number == int(start.group(1))
                                    for w in departure.waypoints)):
                        self._arrival_start = (source_stamp, configuration)
                    else:
                        self._arrival_start = None
                elif ready:
                    if self._select_arrival_route(source_stamp) and normal is not None:
                        normal.committed = None
        gate.observe_log(
            message.name,
            message.msg,
            now,
            # An unavailable source stamp must not be silently relabeled with
            # receipt time: that could join a delayed old terminal line to a
            # current threshold/cancel pair.
            source_stamp=(float('nan') if source_stamp is None else source_stamp),
        )
        # Do not wait up to one 200 ms bridge timer period after the explicit
        # terminal log. Publish the immutable result at the callback that
        # completed the evidence set; subsequent timer heartbeats are harmless.
        LegacyFollowerBridge._publish_completion_if_verified(self, now)

    def _feedback_liveness(self, mode: str, goal_uuid: str) -> float | None:
        """Return a matching feedback receipt time without inventing a goal."""
        if mode == 'to_pose':
            feedback = self._to_pose_feedback
            if feedback is None or feedback[0] != goal_uuid:
                return None
            return feedback[1]
        feedback = self._through_feedback
        if feedback is None or feedback[0] != goal_uuid:
            return None
        return feedback[2]

    def _active_goal(self, now: float) -> tuple[str | None, str]:
        mode = self._navigation_mode
        if mode not in self._active_goals:
            return None, 'legacy_navigation_mode_unavailable'
        received = self._status_received_at[mode]
        timeout = float(self.get_parameter('action_status_timeout_sec').value)
        active = self._active_goals[mode]
        # An empty local cache is not an observed inactive Nav2 action.
        # Check the other action mode even when the selected mode is empty.
        other_mode = (
            'through_poses' if mode == 'to_pose' else 'to_pose'
        )
        if self._active_goals[other_mode]:
            return None, 'legacy_nav2_action_mode_ambiguous'
        if received is None:
            return None, 'legacy_action_status_stale'
        if len(active) == 0:
            statuses = getattr(self, '_last_goal_statuses', {})
            terminal = {GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_CANCELED,
                        GoalStatus.STATUS_ABORTED}
            if (statuses.get(mode, {}).get(getattr(self, '_goal_uuid', None))
                    not in terminal or any(
                        status not in terminal
                        for action_mode in (mode, other_mode)
                        for status in statuses.get(action_mode, {}).values())):
                return None, 'legacy_inactive_goal_unverified'
            return None, 'legacy_nav2_goal_inactive'
        if len(active) != 1:
            return None, 'legacy_nav2_goal_ambiguous'
        feedback_received = self._feedback_liveness(mode, active[0])
        latest_liveness = max(
            received,
            feedback_received if feedback_received is not None else received,
        )
        if now - latest_liveness > timeout:
            return None, 'legacy_action_status_stale'
        return active[0], 'legacy_nav2_goal_active'

    def _resolve_progress(self, now: float):
        goal_uuid, reason = self._active_goal(now)
        if goal_uuid is None:
            return None, reason
        if goal_uuid != self._goal_uuid:
            return None, 'waiting_for_goal_binding'
        boundary = LegacyFollowerBridge._normal_goal_boundary(self)
        if boundary:
            goal_stamp = self._goal_start_stamps.get(self._navigation_mode, {}).get(goal_uuid)
            if goal_stamp is None or round(goal_stamp * 1e9) <= boundary:
                return None, 'legacy_goal_precedes_normal_map_commit'
        endpoint = self._plan_endpoint
        if endpoint is None or endpoint[2] < self._minimum_plan_sequence:
            return None, 'waiting_for_plan_after_nav2_goal_change'
        timeout = float(self.get_parameter('plan_timeout_sec').value)
        if self._plan_received_at is None or now - self._plan_received_at > timeout:
            return None, 'legacy_plan_stale'
        remaining = None
        if self._navigation_mode == 'through_poses':
            feedback = self._through_feedback
            if feedback is None or feedback[0] != goal_uuid:
                return None, 'through_poses_feedback_required'
            if now - feedback[2] > float(
                self.get_parameter('action_status_timeout_sec').value
            ):
                return None, 'through_poses_feedback_stale'
            remaining = feedback[1]
        try:
            progress = resolve_legacy_progress(
                self._route,
                self._navigation_mode,
                endpoint[0],
                endpoint[1],
                poses_remaining=remaining,
                tolerance_m=float(
                    self.get_parameter('endpoint_tolerance_m').value
                ),
                separation_m=float(
                    self.get_parameter('endpoint_separation_m').value
                ),
            )
        except ValueError as error:
            return None, str(error)
        return progress, 'legacy_progress_verified'

    def _normal_goal_boundary(self) -> int:
        """Require new goals after a normal handoff or its Follower reload."""
        handoff = getattr(self, '_normal_handoff', None)
        if handoff is None:
            return 0
        return handoff.reload_ns if handoff.committed is None else handoff.committed.ready_ns

    def _publish_state(self, progress, activity: int, allowed: bool) -> None:
        if self._publisher is None or self._route is None or progress is None:
            return
        message = WaypointFollowerState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self._map_frame
        message.schema_version = WaypointFollowerState.SCHEMA_VERSION
        message.route_sha256 = self._route.sha256
        message.next_waypoint_index = progress.next_index
        message.next_waypoint_number = self._route.waypoints[
            progress.next_index
        ].number
        message.navigation_mode = self._navigation_mode
        message.goal_generation = self._goal_generation
        message.activity = activity
        message.reference_allowed = bool(allowed)
        message.safe_section_end_index = progress.safe_end_index
        message.waypoint_count = len(self._route.waypoints)
        self._publisher.publish(message)

    def _publish_finished_state(self, completion) -> None:
        """Publish FINISHED only after the strict evidence gate succeeds."""
        if self._publisher is None or self._route is None:
            return
        message = WaypointFollowerState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self._map_frame
        message.schema_version = WaypointFollowerState.SCHEMA_VERSION
        message.route_sha256 = completion.route_sha256
        message.next_waypoint_index = completion.waypoint_count
        message.next_waypoint_number = completion.final_number
        message.navigation_mode = self._navigation_mode
        message.goal_generation = completion.goal_generation
        message.activity = WaypointFollowerState.ACTIVITY_FINISHED
        message.reference_allowed = False
        message.safe_section_end_index = completion.final_index
        message.waypoint_count = completion.waypoint_count
        self._publisher.publish(message)

    def _publish_completion_if_verified(self, now: float) -> bool:
        """Publish a verified terminal state without converting plain STOPPED."""
        completion_gate = getattr(self, '_completion_gate', None)
        completion = (
            None if completion_gate is None
            else completion_gate.completion(now)
        )
        if completion is None:
            return False
        LegacyFollowerBridge._publish_finished_state(self, completion)
        self._log_reason('legacy_route_completion_verified')
        return True

    def _tick(self) -> None:
        now = monotonic()
        self._query_parameters(now)
        if not self._legacy_verified or self._modern_follower:
            return
        normal = getattr(self, '_normal_handoff', None)
        if normal is not None and normal.blocked:
            return
        completion_gate = getattr(self, '_completion_gate', None)
        if LegacyFollowerBridge._publish_completion_if_verified(self, now):
            return
        if not self._follower_parameters_available:
            if self._last_progress is not None:
                # STARTING means waiting for verified navigation. Both paths
                # and route-scoped distance remain disallowed; TRANSITIONING
                # can otherwise enable the legacy route distance meter.
                self._publish_state(
                    self._last_progress,
                    WaypointFollowerState.ACTIVITY_STARTING,
                    False,
                )
            return
        progress, reason = self._resolve_progress(now)
        if progress is not None:
            self._last_progress = progress
            if (
                completion_gate is not None
                and self._navigation_mode == 'to_pose'
                and self._goal_uuid is not None
                and progress.next_index == len(self._route.waypoints) - 1
            ):
                completion_gate.bind_final_goal(
                    route_sha256=self._route.sha256,
                    goal_generation=self._goal_generation,
                    goal_uuid=self._goal_uuid,
                    final_index=progress.next_index,
                    final_number=self._route.waypoints[progress.next_index].number,
                    waypoint_count=len(self._route.waypoints),
                    goal_started_stamp=getattr(
                        self, '_goal_start_stamps', {}
                    ).get(
                        self._navigation_mode, {}
                    ).get(self._goal_uuid),
                )
            self._publish_state(
                progress,
                WaypointFollowerState.ACTIVITY_NAVIGATING,
                True,
            )
            self._log_reason(reason)
            return
        # An inactive/cancelled goal is a confirmed stop.  Other failures are
        # transitions or uncertainty; both suppress all path-derived UI.
        if self._last_progress is not None:
            if reason == 'legacy_nav2_goal_inactive':
                activity = WaypointFollowerState.ACTIVITY_HOLDING_STOP
            elif not self._active_goals.get(self._navigation_mode):
                # An empty or unverified goal observation is not a real stop
                # and must not enable the legacy route distance meter either.
                activity = WaypointFollowerState.ACTIVITY_STARTING
            else:
                activity = WaypointFollowerState.ACTIVITY_TRANSITIONING
            self._publish_state(self._last_progress, activity, False)
        self._log_reason(reason)

    def _log_reason(self, reason: str) -> None:
        if reason == self._last_reason:
            return
        self._last_reason = reason
        message = f'legacy_follower_compatibility reason={reason}'
        if not (
            reason.startswith('legacy_progress_verified')
            or reason.startswith('legacy_follower_verified')
            or reason == 'modern_follower_native_state'
        ):
            self._log_warning(message)
            return
        self._log_info(message)

    def _log_info(self, message: str) -> None:
        """Log INFO from a severity-stable rclpy caller location."""
        self.get_logger().info(message)

    def _log_warning(self, message: str) -> None:
        """Log WARNING from a severity-stable rclpy caller location."""
        self.get_logger().warning(message)


def main(args=None) -> None:
    """Run the compatibility bridge without any control-side interfaces."""
    rclpy.init(args=args)
    node = LegacyFollowerBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except (KeyboardInterrupt, ExternalShutdownException):
            # ros2 launch can forward another SIGINT while rclpy is already
            # tearing down parameter clients. The bridge owns no robot-side
            # resource or control operation that needs a second cleanup pass.
            pass
        try:
            rclpy.try_shutdown()
        except KeyboardInterrupt:
            pass
