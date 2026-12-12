"""
Supervise the display-only Planner from Launcher2 and Follower state.

The supervisor never sends navigation goals or velocity commands.  It starts
the already-isolated reference Planner only after both existing selections are
verified, invalidates the Viewer contract before every stop/change, and stops
the child when the live Follower heartbeat disappears.
"""

import math
import os
from pathlib import Path as FilePath
import shutil
from time import monotonic
from uuid import uuid4

from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import OccupancyGrid
from nav_msgs.msg import Path
from rcl_interfaces.msg import Log, ParameterType
from rcl_interfaces.srv import GetParameters, ListParameters
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from robotbase_waypoint_interfaces.msg import (
    ReferencePathState,
    WaypointFollowerState,
)

from .follower_state import FollowerSnapshot, validate_snapshot
from .keepout_config import resolve_keepout_selection
from .live_map_monitor import LiveMapMonitor
from .process_group import ReferencePlannerProcess
from .runtime_selection import (
    default_launcher_map_state_path,
    follower_maps_directory,
    LauncherMapStateReader,
    MapSelection,
    NormalMapHandoff,
    resolve_follower_waypoint,
    runtime_transition,
    RuntimeSelection,
    SelectionStatus,
    WaypointSelection,
)


_BASE_PARAMETER_NAMES = ('waypoint_file',)
_ARRIVAL_PARAMETER_NAMES = (
    'elevator_arrival_map_file', 'elevator_arrival_waypoint_file',
)
_OPTIONAL_PARAMETER_NAMES = (*_ARRIVAL_PARAMETER_NAMES, 'maps_dir')


def reference_state_qos() -> QoSProfile:
    """Return the Follower's reliable transient-local snapshot contract."""
    return QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )


def reference_output_qos() -> QoSProfile:
    """Match the existing request node's volatile output contract."""
    return QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )


def make_reference_process_command(
    selection: RuntimeSelection,
    *,
    namespace: str,
    robot_base_frame: str,
    use_sim_time: bool,
    params_file: str = '',
    ros2_executable: str = 'ros2',
    child_state_topic: str = '',
) -> list[str]:
    """Build one argument-safe planning-only launch command."""
    command = [
        ros2_executable,
        'launch',
        'ar_reference_planner',
        'reference_planner.launch.py',
        f'namespace:={namespace}',
        f'use_sim_time:={str(bool(use_sim_time)).lower()}',
        f'map:={selection.map_selection.map_yaml}',
        f'waypoint_file:={selection.waypoint_selection.waypoint_yaml}',
        f'robot_base_frame:={robot_base_frame}',
    ]
    if child_state_topic:
        command.extend([
            f'reference_path_state_topic:={child_state_topic}',
            f'reference_path_topic:={child_state_topic}_path',
        ])
    if params_file:
        command.append(f'params_file:={params_file}')
    return command


class ReferencePlannerAutoSupervisor(Node):
    """Bind Launcher2/Follower selections to the isolated Planner lifecycle."""

    def __init__(self) -> None:
        super().__init__('reference_planner_auto_supervisor')
        default_prefix = os.environ.get('ROBOTBASE_TF_PREFIX', 'robot')
        defaults = {
            'launcher_map_state_file': '',
            'map_state_max_initial_age_sec': 86400.0,
            'follower_node_name': '/koko_waypoint_follower',
            'follower_state_topic': '/waypoint_follower/reference_state',
            'map_topic': '/map',
            'map_frame': 'map',
            'follower_state_timeout_sec': 2.5,
            # Process-only grace, never extends path/heartbeat validity.
            'follower_process_grace_sec': 5.0,
            'planner_activation_timeout_sec': 20.0,
            'reference_path_topic': '/ar/reference_path',
            'reference_path_state_topic': '/ar/reference_path_state',
            'reference_namespace': 'ar_reference',
            'robot_base_frame': f'{default_prefix}/base_footprint',
            'reference_params_file': '',
            'use_sim_time': False,
            'poll_period_sec': 0.25,
            'parameter_retry_sec': 1.0,
            'process_retry_sec': 3.0,
        }
        for name, value in defaults.items():
            if not self.has_parameter(name):
                self.declare_parameter(name, value)

        self._follower_timeout = self._positive_parameter(
            'follower_state_timeout_sec'
        )
        self._follower_process_grace = self._positive_parameter(
            'follower_process_grace_sec'
        )
        self._planner_activation_timeout = self._positive_parameter(
            'planner_activation_timeout_sec'
        )
        poll_period = self._positive_parameter('poll_period_sec')
        self._parameter_retry = self._positive_parameter('parameter_retry_sec')
        self._process_retry = self._positive_parameter('process_retry_sec')
        state_path_value = str(
            self.get_parameter('launcher_map_state_file').value
        ).strip()
        state_path = (
            FilePath(state_path_value).expanduser()
            if state_path_value else default_launcher_map_state_path()
        )
        maximum_state_age = float(
            self.get_parameter('map_state_max_initial_age_sec').value
        )
        if not math.isfinite(maximum_state_age) or maximum_state_age < 0.0:
            raise ValueError(
                'map_state_max_initial_age_sec must be finite and non-negative'
            )
        self._map_reader = LauncherMapStateReader(
            state_path,
            maximum_initial_age_sec=maximum_state_age,
        )
        self._follower_node_name = str(
            self.get_parameter('follower_node_name').value
        )
        self._parameter_client = AsyncParameterClient(
            self, self._follower_node_name
        )
        # Only read-only parameter services are required here.
        self._parameter_list_service = self.create_client(
            ListParameters,
            self._follower_node_name.rstrip('/') + '/list_parameters',
        )
        self._parameter_get_service = self.create_client(
            GetParameters,
            self._follower_node_name.rstrip('/') + '/get_parameters',
        )
        # Observe only the isolated reference Planner's lifecycle.
        namespace = str(self.get_parameter('reference_namespace').value)
        planner_name = '/' + namespace.strip('/') + '/planner_server'
        self._planner_state_client = self.create_client(
            GetState, planner_name + '/get_state'
        )
        self._follower_subscription = self.create_subscription(
            WaypointFollowerState,
            str(self.get_parameter('follower_state_topic').value),
            self._follower_callback,
            reference_state_qos(),
        )
        self._live_map_monitor = LiveMapMonitor(
            str(self.get_parameter('map_frame').value)
        )
        self._map_subscription = self.create_subscription(
            OccupancyGrid,
            str(self.get_parameter('map_topic').value),
            self._live_map_callback,
            reference_state_qos(),
        )
        output_qos = reference_output_qos()
        self._path_publisher = self.create_publisher(
            Path,
            str(self.get_parameter('reference_path_topic').value),
            output_qos,
        )
        self._state_topic = str(
            self.get_parameter('reference_path_state_topic').value
        )
        self._state_publisher = self.create_publisher(
            ReferencePathState, self._state_topic, reference_state_qos()
        )
        # This topic is owned by the Supervisor for its whole lifetime.
        # ReferencePathState is reused as a stamped selection envelope on a
        # DISTINCT topic: valid means map/route selection verified, not Path.
        self._map_selection_publisher = self.create_publisher(
            ReferencePathState, '/ar/map_selection_state', reference_state_qos()
        )
        self._last_map_selection_key = None
        self._last_verified_selection = None
        self._child_state_subscription = None
        self._child_state_token = None
        self._process = ReferencePlannerProcess()
        self._follower = None
        self._follower_received_at = None
        self._last_follower_source_ns = None
        self._waypoint_status = SelectionStatus(
            None, 'waiting_for_follower_waypoint_parameter'
        )
        self._parameter_future = None
        self._parameter_identity = None
        self._parameter_request_names = _BASE_PARAMETER_NAMES
        self._map_override_status = None
        self._normal_handoff = NormalMapHandoff()
        self._normal_map_directory = None
        self._normal_map_selection = None
        self._normal_handoff_verified = False
        self._map_switch_log_subscription = self.create_subscription(
            Log, '/rosout', self._on_map_switch_log, 100,
        )
        self._next_parameter_query_at = monotonic()
        self._next_process_retry_at = monotonic()
        self._planner_started_at = None
        self._planner_active_seen = False
        self._planner_state_future = None
        self._planner_query_started_at = None
        self._planner_last_query_at = float('-inf')
        self._planner_epoch = 0
        self._active_selection = None
        self._blocked_map_identity = None
        self._blocked_live_map_hash = None
        self._blocked_route_sha256 = None
        self._active_follower_identity = None
        self._blocked_follower_identity = None
        self._last_invalid_reason = None
        self._timer = self.create_timer(poll_period, self._tick)
        self._invalidate('auto_selection_startup')
        self.get_logger().info(
            'reference_auto_supervisor_started '
            f'map_state_file={state_path} '
            f'follower_node={self._follower_node_name!r} '
            'manual_map_or_waypoint_arguments=false'
        )

    def _live_map_callback(self, message: OccupancyGrid) -> None:
        """Invalidate an owned old-map Planner as soon as /map changes."""
        accepted, changed, observation_reason = self._live_map_monitor.observe(
            message
        )
        active = self._active_selection or getattr(
            self, '_last_verified_selection', None
        )
        if not accepted:
            # Do not invent a new route boundary from a malformed sample.
            # Keep the last verified selection for the next valid /map.
            self._reconcile(None, f'live_map_invalid_sample {observation_reason}')
            return
        identity = self._live_map_monitor.identity
        if not changed or identity is None:
            return
        geometry = (
            identity.width, identity.height, identity.resolution,
            identity.origin_x, identity.origin_y, identity.origin_yaw,
        )
        self.get_logger().info(
            'live_map_generation_changed '
            f'generation={self._live_map_monitor.generation} '
            f'geometry={geometry} '
            f'data_sha256={identity.data_sha256}'
        )
        if (active is None
                or getattr(self, '_blocked_live_map_hash', None) is not None):
            # A second real map can arrive while the old child is already
            # stopped. Compare the next selection with the newest live map,
            # not with an obsolete intermediate map hash. Keep the route
            # barrier until a verified replacement route is available.
            if getattr(self, '_blocked_live_map_hash', None) is not None:
                self._blocked_live_map_hash = identity.data_sha256
            return
        reason = identity.match_reason(
            active.map_selection.keepout.map_signature
        )
        if not reason:
            return
        # A live map boundary separates route generations.  Remember the
        # exact Follower identity which authorized the old child so an
        # unchanged stale route cannot restart on the new map.
        self._blocked_live_map_hash = identity.data_sha256
        self._blocked_follower_identity = self._active_follower_identity
        if getattr(self, '_blocked_route_sha256', None) is None:
            self._blocked_route_sha256 = active.waypoint_selection.route.sha256
        self._reconcile(None, reason)

    def _positive_parameter(self, name: str) -> float:
        value = float(self.get_parameter(name).value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f'{name} must be finite and positive')
        return value

    def _on_map_switch_log(self, message: Log) -> None:
        """Bind a normal Renya LoadMap handoff independently of Launcher2."""
        handoff = getattr(self, '_normal_handoff', None)
        if handoff is None:
            self._normal_handoff = handoff = NormalMapHandoff()
        previous = self._last_verified_selection or self._active_selection
        now_ns = self.get_clock().now().nanoseconds
        event = handoff.observe(
            message, now_ns, self._follower_node_name,
            None if previous is None else previous.waypoint_selection.route,
            self._normal_map_directory,
        )
        if not event:
            return
        self._normal_map_selection = None
        self._normal_handoff_verified = False
        if event == 'ready':
            try:
                keepout = resolve_keepout_selection(handoff.committed.map_yaml)
                self._normal_map_selection = MapSelection(
                    self._map_reader.state_path.resolve(), keepout,
                )
            except (OSError, ValueError) as error:
                self.get_logger().warning(f'normal_map_selection_invalid {error}')
        elif event == 'reload':
            self._next_parameter_query_at = monotonic()
            self._clear_follower('waiting_for_follower_route_after_map_change')
        else:
            self._reconcile(None, 'waiting_for_follower_route_after_map_change')

    def _follower_callback(self, message: WaypointFollowerState) -> None:
        try:
            snapshot = FollowerSnapshot.from_message(message)
        except ValueError as error:
            self._clear_follower(f'invalid_follower_state {error}')
            return
        previous_stamp = getattr(self, '_last_follower_source_ns', None)
        if previous_stamp is not None and snapshot.stamp_ns < previous_stamp:
            return  # A delayed heartbeat must not change route or refresh age.
        now_ns = self.get_clock().now().nanoseconds
        age_ns = now_ns - snapshot.stamp_ns
        if (snapshot.frame_id != str(self.get_parameter('map_frame').value)
                or snapshot.stamp_ns <= 0 or age_ns < -500_000_000
                or age_ns > int(self._follower_timeout * 1e9)):
            self._clear_follower('follower_source_time_or_frame_invalid')
            return
        self._last_follower_source_ns = snapshot.stamp_ns
        changed = self._follower is None or (
            snapshot.route_sha256 != self._follower.route_sha256
            or snapshot.waypoint_count != self._follower.waypoint_count
        )
        self._follower = snapshot
        if previous_stamp != snapshot.stamp_ns or self._follower_received_at is None:
            self._follower_received_at = monotonic()
        if changed:
            self._waypoint_status = SelectionStatus(
                None, 'waiting_for_follower_waypoint_parameter'
            )
            self._parameter_identity = None
            # Do not let an old route's in-flight read delay the new route.
            self._parameter_future = None
            self._parameter_future_started_at = None
            self._map_override_status = None
            self._next_parameter_query_at = monotonic()

    def _clear_follower(self, reason: str) -> None:
        self._follower = None
        self._follower_received_at = None
        self._waypoint_status = SelectionStatus(None, reason)
        self._parameter_identity = None
        self._parameter_future = None
        self._parameter_future_started_at = None
        self._map_override_status = None
        # A missing or malformed heartbeat does not prove that a route
        # belongs to a new map. Keep an existing map/route barrier across
        # Follower outages; the verified selection guard alone releases it.
        self._reconcile(None, reason)

    def _request_waypoint_parameter(self, now: float) -> None:
        if self._follower is None:
            return
        if self._parameter_future is not None:
            started = getattr(self, '_parameter_future_started_at', None)
            if started is None or now - started < 2.5:
                return
            # Discard an RPC stranded by a Follower restart; never reuse it.
            self._parameter_future = None
            self._waypoint_status = SelectionStatus(
                None, 'follower_waypoint_parameter_timeout'
            )
        if now < self._next_parameter_query_at:
            return
        identity = (
            self._follower.route_sha256,
            self._follower.waypoint_count,
        )
        list_service = getattr(self, '_parameter_list_service', None)
        if list_service is not None:
            if not list_service.service_is_ready():
                self._next_parameter_query_at = now + self._parameter_retry
                self._waypoint_status = SelectionStatus(
                    None, 'follower_parameter_list_service_unavailable'
                )
                return
            request = ListParameters.Request()
            request.prefixes = list(_OPTIONAL_PARAMETER_NAMES)
            request.depth = 1
            future = list_service.call_async(request)
            self._parameter_future = future
            self._parameter_future_started_at = now
            self._parameter_identity = identity
            future.add_done_callback(
                lambda completed, expected=identity:
                self._parameter_list_result(completed, expected)
            )
            return
        ReferencePlannerAutoSupervisor._start_parameter_get(
            self, identity, _BASE_PARAMETER_NAMES
        )

    def _parameter_list_result(self, future, expected_identity: tuple) -> None:
        """Discover optional arrival parameters before one atomic read."""
        if future is not self._parameter_future:
            return
        self._parameter_future = None
        follower = self._follower
        current_identity = None if follower is None else (
            follower.route_sha256, follower.waypoint_count,
        )
        if current_identity != expected_identity:
            return
        try:
            names = tuple(str(name) for name in future.result().result.names)
        except Exception as error:  # noqa: BLE001 - ROS service transport
            self._waypoint_status = SelectionStatus(
                None, f'follower_parameter_list_failed {error}'
            )
            self._next_parameter_query_at = monotonic() + self._parameter_retry
            return
        requested = list(_BASE_PARAMETER_NAMES)
        requested.extend(
            name for name in _OPTIONAL_PARAMETER_NAMES if name in names
        )
        ReferencePlannerAutoSupervisor._start_parameter_get(
            self, expected_identity, tuple(requested)
        )

    def _start_parameter_get(
        self, expected_identity: tuple, requested_names: tuple
    ) -> None:
        """Start one bounded read of the exact discovered parameter set."""
        get_service = getattr(self, '_parameter_get_service', None)
        ready = (
            get_service.service_is_ready()
            if get_service is not None
            else self._parameter_client.services_are_ready()
        )
        if not ready:
            self._next_parameter_query_at = monotonic() + self._parameter_retry
            self._waypoint_status = SelectionStatus(
                None, 'follower_parameter_get_service_unavailable'
            )
            return
        if get_service is None:
            future = self._parameter_client.get_parameters(list(requested_names))
        else:
            request = GetParameters.Request()
            request.names = list(requested_names)
            future = get_service.call_async(request)
        self._parameter_future = future
        self._parameter_future_started_at = monotonic()
        self._parameter_identity = expected_identity
        self._parameter_request_names = requested_names
        future.add_done_callback(
            lambda completed, expected=expected_identity:
            self._parameter_result(completed, expected)
        )

    def _parameter_result(
        self, future, expected_identity: tuple,
        requested_names=None,
    ) -> None:
        if future is not self._parameter_future:
            return  # Timed-out, superseded response: do not revive stale route.
        if requested_names is None:
            requested_names = getattr(
                self, '_parameter_request_names', _BASE_PARAMETER_NAMES
            )
        self._parameter_future = None
        self._next_parameter_query_at = monotonic() + self._parameter_retry
        follower = self._follower
        current_identity = None if follower is None else (
            follower.route_sha256,
            follower.waypoint_count,
        )
        if current_identity != expected_identity:
            return
        try:
            response = future.result()
            values = list(response.values)
        except Exception as error:  # noqa: BLE001 - ROS service transport
            self._waypoint_status = SelectionStatus(
                None, f'follower_parameter_query_failed {error}'
            )
            return
        if (len(values) != len(requested_names)
                or not values
                or values[0].type != ParameterType.PARAMETER_STRING):
            self._waypoint_status = SelectionStatus(
                None, 'follower_waypoint_parameter_not_string'
            )
            return
        parameters = dict(zip(requested_names, values))
        waypoint_file = FilePath(parameters['waypoint_file'].string_value).expanduser()
        if waypoint_file.is_absolute():
            self._normal_map_directory = follower_maps_directory(parameters, waypoint_file)
        normal = resolve_follower_waypoint(
            parameters['waypoint_file'].string_value, follower
        )
        self._map_override_status = None
        if normal.valid:
            self._waypoint_status = normal
            return
        arrival_map = parameters.get('elevator_arrival_map_file')
        arrival_route = parameters.get('elevator_arrival_waypoint_file')
        if (
            arrival_map is None or arrival_route is None
            or arrival_map.type != ParameterType.PARAMETER_STRING
            or arrival_route.type != ParameterType.PARAMETER_STRING
            or not arrival_map.string_value.strip()
            or not arrival_route.string_value.strip()
        ):
            self._waypoint_status = normal
            return
        arrival = resolve_follower_waypoint(
            arrival_route.string_value, follower
        )
        if not arrival.valid:
            self._waypoint_status = normal
            return
        try:
            path = FilePath(arrival_map.string_value).expanduser()
            if not path.is_absolute():
                raise ValueError('elevator_arrival_map_file is not absolute')
            keepout = resolve_keepout_selection(path)
            override = MapSelection(self._map_reader.state_path.resolve(), keepout)
        except (OSError, ValueError) as error:
            self._waypoint_status = SelectionStatus(
                None, f'elevator_arrival_map_invalid {error}'
            )
            return
        self._waypoint_status = SelectionStatus(
            WaypointSelection(arrival.value.route),
            'elevator_arrival_waypoint_verified',
        )
        self._map_override_status = SelectionStatus(
            override, 'elevator_arrival_map_verified',
        )

    def _desired_selection(self, now: float):
        # A live-map mismatch must prevent publishing a selection, not prevent
        # the read-only discovery of the new route/map pair needed to resolve it.
        # The subsequent live-map/route guards remain authoritative.
        handoff = getattr(self, '_normal_handoff', None)
        if handoff is not None and handoff.blocked:
            return None, 'waiting_for_follower_route_after_map_change'
        committed = None if handoff is None else handoff.committed
        follower = self._follower
        if committed is not None and (
            not self._normal_handoff_verified
            or follower is None or follower.route_sha256 == committed.route.sha256
        ):
            selected = self._normal_map_selection
            monitor = self._live_map_monitor
            if selected is None or monitor.source_ns < committed.start_ns:
                return None, 'waiting_for_launcher_selection_after_live_map_change'
            mismatch = monitor.selection_reason(selected.keepout.map_signature)
            if mismatch:
                return None, mismatch
            now_ns = self.get_clock().now().nanoseconds
            if follower is None or self._follower_received_at is None:
                return None, ('waiting_for_follower_state' if self._normal_handoff_verified
                              else 'waiting_for_follower_route_after_map_change')
            if follower.stamp_ns < committed.ready_ns:
                return None, 'waiting_for_follower_route_after_map_change'
            validation = validate_snapshot(
                follower, committed.route, str(self.get_parameter('map_frame').value),
                now_ns, self._follower_timeout,
            )
            if validation and validation != 'route_finished' and not validation.startswith(
                ('reference_disallowed activity=', 'stale_state ')
            ):
                if not self._normal_handoff_verified:
                    return None, 'waiting_for_follower_route_after_map_change'
                return None, f'normal_map_follower_unavailable {validation}'
            candidate = RuntimeSelection(selected, WaypointSelection(committed.route))
            age = max(now - self._follower_received_at,
                      (now_ns - follower.stamp_ns) / 1e9)
            if age > self._follower_timeout:
                if not self._normal_handoff_verified:
                    return None, 'waiting_for_follower_route_after_map_change'
                # Keep the child only while the verified map/route still
                # matches. Reconcile invalidates the public path in grace.
                active = self._active_selection
                if (age <= self._follower_timeout + self._follower_process_grace
                        and self._process.running and active is not None
                        and active.identity == candidate.identity):
                    return None, f'follower_state_stale_grace age_sec={age:.3f}'
                reason = f'follower_state_stale age_sec={age:.3f}'
                self._clear_follower(reason)
                return None, reason
            if not self._normal_handoff_verified and validation not in ('', 'route_finished'):
                return None, 'waiting_for_follower_route_after_map_change'
            desired, reason = self._guard_map_route_transition(candidate)
            if desired is not None:
                self._normal_handoff_verified = True
            return ReferencePlannerAutoSupervisor._guard_completed_route(
                self, desired, reason,
            )
        if (self._follower is not None
                and self._follower_received_at is not None
                and 0.0 <= now - self._follower_received_at <= self._follower_timeout
                and not self._waypoint_status.valid):
            self._request_waypoint_parameter(now)
        map_status = (
            self._map_override_status
            if getattr(self, '_map_override_status', None) is not None
            else self._map_reader.read()
        )
        if not map_status.valid:
            return None, map_status.reason
        live_map_monitor = getattr(self, '_live_map_monitor', None)
        if live_map_monitor is not None:
            live_map_reason = live_map_monitor.selection_reason(
                map_status.value.keepout.map_signature
            )
            if live_map_reason:
                return None, live_map_reason
        if self._follower is None or self._follower_received_at is None:
            return None, 'waiting_for_follower_state'
        follower_age = now - self._follower_received_at
        if follower_age > self._follower_timeout:
            # Stale heartbeat is ALWAYS invalid for the Viewer's Path.
            # Preserve only a verified, unchanged child process during a
            # brief dropout to avoid expensive lifecycle reactivation.
            active = self._active_selection
            same_map = (
                active is not None
                and map_status.value.identity
                == active.map_selection.identity
            )
            same_route = (
                active is not None
                and self._follower.route_sha256
                == active.waypoint_selection.route.sha256
                and self._follower.waypoint_count
                == len(active.waypoint_selection.route.waypoints)
            )
            if (
                follower_age <= (
                    self._follower_timeout + self._follower_process_grace
                )
                and self._process.running and same_map and same_route
            ):
                return None, (
                    f'follower_state_stale_grace age_sec={follower_age:.3f}'
                )
            self._clear_follower(
                f'follower_state_stale age_sec={follower_age:.3f}'
            )
            return None, self._waypoint_status.reason
        if not self._waypoint_status.valid:
            return None, self._waypoint_status.reason
        candidate = RuntimeSelection(
            map_status.value, self._waypoint_status.value
        )
        desired, reason = self._guard_map_route_transition(candidate)
        desired, reason = ReferencePlannerAutoSupervisor._guard_completed_route(
            self, desired, reason,
        )
        if desired is not None and committed is not None:
            # A different map/route has now passed the independent gates.
            # Retire the earlier normal handoff so it cannot authorize a return.
            handoff.committed = None
            self._normal_map_selection = None
            self._normal_handoff_verified = False
        return desired, reason

    def _guard_completed_route(self, desired, reason):
        """Share the normal completion gate with internally selected routes."""
        if desired is None:
            return desired, reason
        follower = self._follower
        finished = (getattr(follower, 'activity', None)
                    == WaypointFollowerState.ACTIVITY_FINISHED)
        completed = getattr(self, '_completed_reference', None)
        if finished or completed is not None:
            error = validate_snapshot(
                follower, desired.waypoint_selection.route,
                str(self.get_parameter('map_frame').value),
                self.get_clock().now().nanoseconds, self._follower_timeout,
            )
            if finished:
                if error == 'route_finished':
                    self._completed_reference = follower
                    return None, 'route_finished'
                return None, f'finished_state_unverified reason={error}'
            # A STOPPED/paused heartbeat after success is not a new mission.
            # Retain the terminal gate through outages and wait for a fresh,
            # verified navigation goal, even if the same route is selected.
            if (error or follower.stamp_ns <= completed.stamp_ns
                    or (follower.route_sha256 == completed.route_sha256
                        and follower.goal_generation <= completed.goal_generation)):
                return None, 'route_finished_waiting_for_new_navigation'
            self._completed_reference = None
        return desired, reason

    def _guard_map_route_transition(
        self, candidate: RuntimeSelection
    ) -> tuple[RuntimeSelection | None, str]:
        """Do not pair a newly selected map with the old live route."""
        map_identity = candidate.map_selection.identity
        route_sha256 = candidate.waypoint_selection.route.sha256
        follower = getattr(self, '_follower', None)
        follower_identity = (
            None if follower is None else follower.identity
        )
        blocked_live_hash = getattr(self, '_blocked_live_map_hash', None)
        if blocked_live_hash is not None:
            selected_hash = (
                candidate.map_selection.keepout.map_signature.data_sha256
            )
            if selected_hash != blocked_live_hash:
                return None, 'waiting_for_launcher_selection_after_live_map_change'
            if route_sha256 == self._blocked_route_sha256:
                return None, 'waiting_for_follower_route_after_map_change'
            self._blocked_live_map_hash = None
            self._blocked_follower_identity = None
            self._blocked_route_sha256 = None
        if self._blocked_map_identity is not None:
            if map_identity != self._blocked_map_identity:
                self._blocked_map_identity = None
                self._blocked_route_sha256 = None
            elif route_sha256 == self._blocked_route_sha256:
                return None, 'waiting_for_follower_route_after_map_change'
            else:
                self._blocked_map_identity = None
                self._blocked_route_sha256 = None

        active = self._active_selection
        if (
            active is not None
            and active.map_selection.identity != map_identity
            and active.waypoint_selection.route.sha256 == route_sha256
        ):
            self._blocked_map_identity = map_identity
            self._blocked_route_sha256 = route_sha256
            self._blocked_follower_identity = follower_identity
            return None, 'waiting_for_follower_route_after_map_change'
        return candidate, 'selection_verified'

    def _check_planner_activation(self, now: float) -> None:
        """
        Retry an isolated Planner stuck during initial lifecycle activation.

        This only queries this reference Planner's GetState; it cannot issue
        commands to the real Nav2 planner or the robot.
        """
        started = self._planner_started_at
        if (started is None or not self._process.running
                or self._active_selection is None
                or self._planner_active_seen):
            return
        if now - started >= self._planner_activation_timeout:
            self._close_child_state()
            self._invalidate('reference_planner_activation_timeout')
            self._process.stop()
            self._active_selection = None
            self._active_follower_identity = None
            self._planner_started_at = None
            self._planner_state_future = None
            self._planner_epoch += 1
            self._next_process_retry_at = now + self._process_retry
            return
        if self._planner_state_future is not None:
            queried = self._planner_query_started_at
            if queried is not None and now - queried <= 3.0:
                return
            # Ignore an RPC that got stranded during a lifecycle transition.
            self._planner_state_future = None
        if now - self._planner_last_query_at < 1.0:
            return
        self._planner_last_query_at = now
        if not self._planner_state_client.service_is_ready():
            return
        future = self._planner_state_client.call_async(GetState.Request())
        self._planner_state_future = future
        self._planner_query_started_at = now
        epoch = self._planner_epoch
        future.add_done_callback(
            lambda completed, tag=epoch: self._on_planner_state(
                completed, tag
            )
        )

    def _on_planner_state(self, future, epoch: int) -> None:
        if (future is not self._planner_state_future
                or epoch != self._planner_epoch):
            return
        self._planner_state_future = None
        try:
            state = future.result().current_state
            active = int(state.id) == State.PRIMARY_STATE_ACTIVE
        except Exception:
            return  # Retry; the watchdog has an independent bounded deadline.
        if active:
            self._planner_active_seen = True
            self.get_logger().info('reference_planner_lifecycle_active')

    def _tick(self) -> None:
        now = monotonic()
        self._check_planner_activation(now)
        if self._process.process is not None and not self._process.running:
            result = self._process.poll()
            self._close_child_state()
            self._active_selection = None
            self._active_follower_identity = None
            self._planner_started_at = None
            self._planner_state_future = None
            self._planner_epoch = getattr(self, '_planner_epoch', 0) + 1
            self._invalidate(f'reference_planner_exited returncode={result}')
            self._next_process_retry_at = now + self._process_retry
            if self._process.stop() is False:
                return  # Never start a second group while cleanup is pending.
        desired, reason = self._desired_selection(now)
        self._reconcile(desired, reason, now)

    def _publish_map_selection(self, desired, reason: str) -> None:
        """Publish selection evidence independently of reference action results."""
        monitor = self._live_map_monitor
        is_map_wait = (
            reason.startswith('live_map_')
            or reason in (
                'waiting_for_launcher_selection_after_live_map_change',
                'waiting_for_follower_route_after_map_change',
            )
        )
        if desired is None and not is_map_wait:
            return
        route = None if desired is None else desired.waypoint_selection.route
        key = (monitor.generation, route is not None,
               '' if route is None else route.sha256,
               0 if route is None else len(route.waypoints))
        if key == self._last_map_selection_key:
            return
        state = ReferencePathState()
        state.header.frame_id = str(self.get_parameter('map_frame').value)
        state.header.stamp = self.get_clock().now().to_msg()
        state.schema_version = ReferencePathState.SCHEMA_VERSION
        state.valid = route is not None
        state.planner_generation = monitor.generation
        state.invalid_reason = '' if route is not None else reason
        if route is not None:
            state.route_sha256 = route.sha256
            state.waypoint_count = len(route.waypoints)
            self._last_verified_selection = desired
        self._map_selection_publisher.publish(state)
        self._last_map_selection_key = key

    def _reconcile(
        self,
        desired: RuntimeSelection | None,
        reason: str,
        now: float | None = None,
    ) -> None:
        timestamp = monotonic() if now is None else now
        publish_selection = getattr(self, '_publish_map_selection', None)
        if desired is None and publish_selection is not None:
            publish_selection(None, reason)
        if (
            desired is None
            and reason.startswith('follower_state_stale_grace ')
            and self._active_selection is not None
            and self._process.running
        ):
            # Fail closed immediately; do not extend the 2.5s Path gate.
            # The child also enforces its own follower staleness checks.
            self._invalidate(reason)
            return
        transition = runtime_transition(
            self._active_selection, desired, self._process.running
        )
        if transition in ('wait', 'keep'):
            if desired is None:
                self._invalidate(reason)
            elif publish_selection is not None:
                publish_selection(desired, reason)
            return
        self._invalidate(
            reason if desired is None else 'selection_change_in_progress'
        )
        self._close_child_state()
        cleaned = self._process.stop()
        self._active_selection = None
        self._active_follower_identity = None
        self._planner_started_at = None
        self._planner_state_future = None
        self._planner_epoch = getattr(self, '_planner_epoch', 0) + 1
        # A child that was already publishing can race with the first
        # invalidation while it is shutting down.  Publish the invalid state
        # again after the process is gone so a late valid sample cannot remain
        # latched for the viewer.
        self._invalidate(
            reason if desired is None else 'selection_change_in_progress',
            force=True,
        )
        if cleaned is False:
            self._invalidate('reference_planner_cleanup_pending', force=True)
            self._next_process_retry_at = timestamp + self._process_retry
            return
        # Selection is independent of Planner startup, lifecycle and results.
        # The old child is already gone before this barrier can be released.
        if desired is not None and publish_selection is not None:
            publish_selection(desired, reason)
        if desired is None or timestamp < self._next_process_retry_at:
            return
        try:
            child_topic = self._open_child_state()
            command = make_reference_process_command(
                desired,
                child_state_topic=child_topic,
                namespace=str(
                    self.get_parameter('reference_namespace').value
                ),
                robot_base_frame=str(
                    self.get_parameter('robot_base_frame').value
                ),
                use_sim_time=bool(self.get_parameter('use_sim_time').value),
                params_file=str(
                    self.get_parameter('reference_params_file').value
                ).strip(),
                ros2_executable=shutil.which('ros2') or 'ros2',
            )
            self._process.start(command)
        except (OSError, RuntimeError) as error:
            self._close_child_state()
            self._invalidate(f'reference_planner_start_failed {error}')
            self._next_process_retry_at = timestamp + self._process_retry
            return
        self._active_selection = desired
        self._active_follower_identity = (
            None if getattr(self, '_follower', None) is None
            else self._follower.identity
        )
        self._planner_started_at = timestamp
        self._planner_active_seen = False
        self._planner_state_future = None
        self._planner_last_query_at = float('-inf')
        self._planner_epoch = getattr(self, '_planner_epoch', 0) + 1
        self._next_process_retry_at = timestamp
        self.get_logger().info(
            'reference_planner_auto_started '
            f'map={desired.map_selection.map_yaml} '
            f'waypoint_file={desired.waypoint_selection.waypoint_yaml} '
            f'route_sha256={desired.waypoint_selection.route.sha256}'
        )

    def _invalidate(self, reason: str, *, force: bool = False) -> None:
        reason = str(reason)
        if reason == self._last_invalid_reason and not force:
            return
        path = Path()
        path.header.frame_id = 'map'
        path.header.stamp = self.get_clock().now().to_msg()
        self._path_publisher.publish(path)
        state = ReferencePathState()
        state.header = path.header
        state.schema_version = ReferencePathState.SCHEMA_VERSION
        state.valid = False
        state.invalid_reason = reason
        state.path = path
        # The public writer belongs to this Supervisor for its lifetime.
        self._state_publisher.publish(state)
        self._last_invalid_reason = reason
        if reason.startswith('route_finished'):
            self.get_logger().info(f'reference_auto_idle reason={reason}')
        else:
            self.get_logger().warning(
                f'reference_auto_unavailable reason={reason}'
            )

    def _open_child_state(self) -> str:
        """Subscribe to a unique private topic before spawning each launch."""
        self._close_child_state()
        token = uuid4().hex
        topic = f'/ar/reference_internal/session_{token}/state'
        self._child_state_token = token
        self._child_state_subscription = self.create_subscription(
            ReferencePathState, topic,
            lambda message: self._relay_child_state(message, token),
            reference_state_qos(),
        )
        return topic

    def _close_child_state(self) -> None:
        """Revoke the old session before stopping or replacing the child."""
        self._child_state_token = None
        subscription = self._child_state_subscription
        self._child_state_subscription = None
        if subscription is not None:
            self.destroy_subscription(subscription)

    def _relay_child_state(self, message, token: str) -> None:
        """Relay only the current owned child without renewing its timestamps."""
        if (token != self._child_state_token or not self._process.running
                or self._active_selection is None):
            return
        if message.schema_version != ReferencePathState.SCHEMA_VERSION:
            return
        if message.valid:
            follower = self._follower
            received = self._follower_received_at
            route = self._active_selection.waypoint_selection.route
            if (follower is None or received is None
                    or monotonic() - received > self._follower_timeout
                    or not follower.reference_allowed
                    or message.route_sha256 != route.sha256
                    or message.waypoint_count != len(route.waypoints)
                    or (message.route_sha256, message.next_waypoint_index,
                        message.next_waypoint_number, message.navigation_mode,
                        message.goal_generation, message.safe_section_end_index)
                    != follower.identity):
                return
            # For an internally switched route the source-stamp deadline can
            # precede the receipt deadline when a heartbeat arrived late.
            handoff = getattr(self, '_normal_handoff', None)
            committed = None if handoff is None else handoff.committed
            if (committed is not None and committed.route.sha256 == route.sha256
                    and self.get_clock().now().nanoseconds - follower.stamp_ns
                    > int(self._follower_timeout * 1e9)):
                return
        self._path_publisher.publish(message.path)
        self._state_publisher.publish(message)
        if message.valid:
            self._last_invalid_reason = None

    def destroy_node(self):
        """Stop only the owned child and invalidate the public topic."""
        try:
            self._close_child_state()
            self._process.stop()
            if rclpy.ok(context=self.context):
                try:
                    self._invalidate('auto_supervisor_shutdown')
                except Exception as error:
                    # The Viewer may already have shut down the shared
                    # ROS context. Only that known teardown race is safe
                    # to ignore; other publish errors must remain visible.
                    if 'context is invalid' not in str(error):
                        raise
        finally:
            self._process.stop()
        return super().destroy_node()


def main(args=None) -> None:
    """Run the Launcher2/Follower auto-selection supervisor."""
    rclpy.init(args=args)
    node = ReferencePlannerAutoSupervisor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except (KeyboardInterrupt, ExternalShutdownException):
            # ros2 launch forwards SIGINT to the child while it is already
            # unwinding from rclpy.spin().  The owned planner subprocess has
            # been stopped by our destroy_node() override before rclpy tears
            # down its internal parameter services, so a repeated interrupt
            # here is safe to absorb and should not produce a crash report.
            pass
        try:
            rclpy.try_shutdown()
        except KeyboardInterrupt:
            pass
