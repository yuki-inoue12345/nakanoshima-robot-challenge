"""Read-only observation of the onboard elevator node, not Follower ownership."""
from collections import deque
import json
import math
import re
import threading
import time


TOPIC = '/elevator_entry_state'
NODE = 'elevator_entry_map_diff'
_UUID = re.compile(r'[0-9a-f]{32}')
WAIT = frozenset(('WAIT_START', 'WAIT_INITIAL_OPEN', 'WAIT_ARRIVAL',
                  'WAIT_SKIP_CLOSE', 'WAIT_SKIP_OPEN', 'BANK_WAIT_OPEN'))
ACTIVE = frozenset(('BANK_APPROACH', 'BANK_YIELDING', 'ENTERING',
                    'WAIT_BOARD_STOP', 'WAIT_CLOSE', 'WAIT_LIFT_START',
                    'WAIT_LIFT_STOP', 'WAIT_DESTINATION', 'WAIT_REOPEN',
                    'EXITING', 'WAIT_EXIT_STOP', 'ARRIVAL_HOLD',
                    'ARRIVAL_MAP_SWITCH', 'SWITCHING_MAP'))
IN_CABIN_WAIT = frozenset((
    'WAIT_BOARD_STOP', 'WAIT_CLOSE', 'WAIT_LIFT_START', 'WAIT_LIFT_STOP',
    'WAIT_DESTINATION', 'WAIT_REOPEN', 'ARRIVAL_HOLD',
))
MAP_SWITCH = frozenset(('ARRIVAL_MAP_SWITCH', 'SWITCHING_MAP'))


def single_elevator_source(endpoints):
    """Use the known onboard source only; never accept an ambiguous graph."""
    return (len(endpoints) == 1 and endpoints[0].node_name == NODE
            and endpoints[0].node_namespace == '/'
            and endpoints[0].topic_type == 'std_msgs/msg/String')


def elevator_source_gid(endpoints):
    """Return the sole expected endpoint GID, or None on ambiguity."""
    if not single_elevator_source(endpoints):
        return None
    try:
        gid = bytes(endpoints[0].endpoint_gid)
    except (AttributeError, TypeError, ValueError):
        return None
    return gid if gid else None


def message_timing(message_info):
    """Extract comparable RMW timestamps exposed by Jazzy rclpy.

    Jazzy does not expose the publisher GID on received messages.  These
    timestamps cannot authenticate a writer; they only let us reject samples
    already queued before an observed endpoint handoff.
    """
    if not isinstance(message_info, dict):
        return None
    source = message_info.get('source_timestamp')
    received = message_info.get('received_timestamp')
    if (type(source) is not int or type(received) is not int
            or source <= 0 or received <= 0 or source > received):
        return None
    return source, received


class ElevatorObservation:
    """Fresh explicit phase snapshots; never infer a waypoint owner or fault.

    The actual Jazzy source publishes once a second. Its Trigger response ID
    is private to Follower. A valid status describes the elevator subsystem,
    NOT a proven causal stop reason or permission to move.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._stamp = -math.inf
        self._sequence = -1
        self._session = None
        self._retired_sessions = deque(maxlen=16)
        self._received = -math.inf
        self._key = None
        self._phase = None
        self._endpoint_gid = None
        self._endpoint_barrier_ns = None
        self._confirmed_session = None
        self._source_timestamp_ns = -1
        self._pending = None

    def clear(self):
        """Invalidate the displayed phase without accepting reordered data."""
        with self._lock:
            self._key = None
            self._phase = None

    def observe(self, raw, now_ros, endpoint_gid, source_timestamp_ns,
                received_timestamp_ns, observed_wall_ns):
        """Accept a phase after two ordered samples in one endpoint generation.

        Endpoint GID comes from the graph, not the received sample.  On a GID
        handoff all samples received before that observation are discarded,
        then two consecutive state sequences from one session are required.
        This is a fail-closed generation barrier, not publisher authentication.
        """
        if (not isinstance(endpoint_gid, bytes) or not endpoint_gid
                or type(source_timestamp_ns) is not int
                or type(received_timestamp_ns) is not int
                or type(observed_wall_ns) is not int
                or source_timestamp_ns <= 0
                or not source_timestamp_ns <= received_timestamp_ns <= observed_wall_ns
                or not isinstance(raw, str) or len(raw) > 262144):
            self.invalidate_source()
            return
        try:
            state = json.loads(raw)
            stamp, sequence = state['stamp_ros'], state['state_sequence']
            session = state['session_id']
            if (type(stamp) not in (float, int) or not math.isfinite(stamp)
                    or not math.isfinite(now_ros) or not -.1 <= now_ros - stamp <= 3.0
                    or type(sequence) is not int or sequence <= 0
                    or not isinstance(session, str) or not _UUID.fullmatch(session)):
                self.clear()
                return
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            self._restart_confirmation()
            return
        with self._lock:
            if endpoint_gid != self._endpoint_gid:
                changed = self._endpoint_gid is not None
                if changed and self._session is not None:
                    # A departed writer's queued samples can receive an RMW
                    # timestamp after the graph handoff.  Jazzy MessageInfo
                    # has no writer GID, so its former session must not be
                    # eligible for confirmation in the new endpoint epoch.
                    self._retired_sessions.append(self._session)
                self._endpoint_gid = endpoint_gid
                self._endpoint_barrier_ns = observed_wall_ns if changed else None
                self._confirmed_session = None
                self._source_timestamp_ns = -1
                self._pending = None
                self._key = None
                self._phase = None
            if (self._endpoint_barrier_ns is not None and (
                    source_timestamp_ns < self._endpoint_barrier_ns
                    or received_timestamp_ns < self._endpoint_barrier_ns)):
                return
            if (stamp <= self._stamp or session in self._retired_sessions
                    or source_timestamp_ns <= self._source_timestamp_ns
                    or (session == self._session and sequence <= self._sequence)):
                return  # Never extend freshness from a replay.
            key = self._classify(state)
            phase = state.get('phase') if key is not None else None
            if key is None:
                self._commit_observation(
                    stamp, sequence, session, source_timestamp_ns, None, None,
                )
                self._pending = None
                self._confirmed_session = None
                if (state.get('finished') is True
                        or state.get('shutdown_requested') is True
                        or state.get('waypoint_cycle_result')):
                    self._retired_sessions.append(session)
                return
            if session == self._confirmed_session:
                self._commit_observation(
                    stamp, sequence, session, source_timestamp_ns, key, phase,
                )
                return
            pending = self._pending
            if (pending is not None and pending[0] == session
                    and sequence == pending[1] + 1
                    and stamp > pending[2]
                    and source_timestamp_ns > pending[3]):
                previous = self._confirmed_session
                if previous is not None and previous != session:
                    self._retired_sessions.append(previous)
                self._confirmed_session = session
                self._pending = None
                self._commit_observation(
                    stamp, sequence, session, source_timestamp_ns, key, phase,
                )
                return
            self._pending = (session, sequence, stamp, source_timestamp_ns)
            self._key = None
            self._phase = None

    def _commit_observation(
        self, stamp, sequence, session, source_timestamp_ns, key, phase
    ):
        self._stamp, self._sequence, self._session = stamp, sequence, session
        self._source_timestamp_ns = source_timestamp_ns
        self._received = self._clock()
        self._key = key
        self._phase = phase

    def invalidate_source(self):
        """Hide output while retaining the last endpoint replay barrier."""
        with self._lock:
            self._key = None
            self._phase = None
            self._confirmed_session = None
            self._pending = None

    def _restart_confirmation(self):
        """Clear display and require two new valid samples from this endpoint."""
        with self._lock:
            self._key = None
            self._phase = None
            self._confirmed_session = None
            self._pending = None

    @staticmethod
    def _classify(state):
        cycle = state.get('waypoint_cycle_id')
        safety = state.get('safety')
        phase = state.get('phase')
        if (not isinstance(cycle, str) or not _UUID.fullmatch(cycle)
                or state.get('finished') is not False
                or state.get('shutdown_requested') is not False
                or state.get('auto_start_on_closed') is not False
                or state.get('waypoint_cycle_result') != ''
                or not isinstance(safety, dict)
                or safety.get('session_id') != state['session_id']
                or safety.get('stop_latched') is not False
                or safety.get('cancel_in_progress') is not False
                or safety.get('operator_handoff') is not False
                or not isinstance(phase, str)):
            return None
        # A node waiting before ANY waypoint request also publishes WAIT_INITIAL_OPEN.
        if not (state.get('waypoint_cycle_armed') is True or (
                state.get('enabled') is True and state.get('auto_start_consumed') is True)):
            return None
        if phase in WAIT:
            return 'ELEVATOR WAIT'
        if phase in ACTIVE:
            return 'ELEVATOR ACTIVE'
        return None

    def snapshot(self, now_ros):
        """Read one cached key; no graph access or JSON work on the render path."""
        with self._lock:
            if (self._clock() - self._received > 3.0
                    or not math.isfinite(now_ros)
                    or not -.1 <= now_ros - self._stamp <= 3.0):
                return None
            return self._key

    def phase_snapshot(self, now_ros):
        """Return the explicit fresh phase used by stop-reason presentation."""
        with self._lock:
            if (self._clock() - self._received > 3.0
                    or not math.isfinite(now_ros)
                    or not -.1 <= now_ros - self._stamp <= 3.0):
                return None
            return self._phase

    def stop_reason(self, now_ros):
        """Map only explicit phases to display text; unknown remains unknown."""
        phase = self.phase_snapshot(now_ros)
        if phase in WAIT:
            return 'エレベーター前待機中'
        if phase in IN_CABIN_WAIT:
            return 'エレベーター内待機中'
        if phase in MAP_SWITCH:
            return 'マップ切り替え中'
        return None
