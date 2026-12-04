"""Bounded display notices for explicit Renya Follower events, not control."""
from collections import deque
import math
import re
import threading
import time

_MAP_START = re.compile(r'Stopped at map boundary; switching to (.+)')
_MAP_READY = re.compile(r'Map (.+) ready; restarting at waypoint 1')
_ELEVATOR_START = re.compile(r'\[WP:(\d+)\] waiting for elevator cycle')
_ELEVATOR_SERVER_UNAVAILABLE = (
    'Start the elevator node with the waypoint profile first; no next waypoint will be sent'
)
_ELEVATOR_FAULT_PREFIXES = (
    'Elevator cycle failed: NG_', 'Elevator refused: ',
    'Elevator request failed: ', 'Elevator response failed: ',
    'Elevator cycle timed out;', 'Elevator response timed out;',
    'Elevator node restarted during cycle;',
    'Selected cabin changed or is not configured;',
    'Bank arrival route does not match the selected cabin;',
    'Arrival map or safety state does not match the selected route;',
    'Could not release waypoint stop after map handoff;',
)


class HandoffNoticeGate:
    """Accept exact fresh Follower events; no service calls or state inference.

    Completion/failure events have bounded lifetimes. Their two-second timer
    starts on the first accepted rendered frame, not on ROS receipt. A pending
    notice expires if no safe render slot becomes available within eight seconds.
    Missing state data never creates a fault or an ongoing elevator status.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._last_stamp = -math.inf
        self._target = None
        self._notice = None
        self._queued_notices = deque()
        self._received = 0.0
        self._drawn = None
        self._bound_handoff = None
        self._failure = None
        self._failure_drawn = None

    def observe(self, name, message, level, stamp, ros_now, expected_name,
                mission_identity=None, mission_stamp=None):
        """Process only recognized INFO/ERROR events from the named Follower."""
        if (not expected_name or str(name).lstrip('/') != expected_name.lstrip('/')
                or not math.isfinite(stamp) or not math.isfinite(ros_now)
                or not -.25 <= ros_now - stamp <= 1.5):
            return
        text = str(message).strip()
        start = _MAP_START.fullmatch(text) if level == 20 else None
        ready = _MAP_READY.fullmatch(text) if level == 20 else None
        elevator_start = _ELEVATOR_START.fullmatch(text) if level == 20 else None
        reset = level == 20 and (bool(elevator_start) or text.startswith('Loaded '))
        key = None
        keys = ()
        if ready:
            key = 'MAP SWITCH COMPLETE'
        elif level == 20 and text in (
                'Elevator destination map ready; starting arrival waypoints',
                'Elevator exit completed on a new map; departure route finished'):
            key = 'ELEVATOR COMPLETE'
            # This exact Follower line is emitted only after it has verified
            # the switched map/safety state and committed the arrival route.
            # Present both existing result notices in a stable sequence.
            keys = ('MAP SWITCH COMPLETE', 'ELEVATOR COMPLETE')
        elif (level == 40 and text.startswith('Map switch failed: ')
              and text.endswith('check the map/localization and restart waypoint following.')):
            key = 'MAP SWITCH FAILED'
        elif (level == 40 and (text.startswith(_ELEVATOR_FAULT_PREFIXES)
              or text == _ELEVATOR_SERVER_UNAVAILABLE)
              and text.endswith('; no next waypoint will be sent')):
            key = 'ELEVATOR FAULT'
        if not (start or reset or key):
            return
        context = tuple(mission_identity) if mission_identity is not None else None
        verified = (context is not None and len(context) == 5
                    and isinstance(mission_stamp, (float, int))
                    and math.isfinite(mission_stamp)
                    and stamp + .25 >= mission_stamp)
        with self._lock:
            if stamp <= self._last_stamp:
                return
            self._last_stamp = stamp
            if start or reset:
                self._target = start.group(1) if start else None
                self._notice = None
                self._queued_notices.clear()
                self._bound_handoff = self._failure = self._failure_drawn = None
                if verified and (start or (elevator_start and
                        int(elevator_start.group(1)) == context[4])):
                    self._bound_handoff = (
                        'MAP SWITCH FAILED' if start else 'ELEVATOR FAULT',
                        context, stamp,
                    )
                return
            if ready and self._target is not None and ready.group(1) != self._target:
                return
            self._target = None
            self._failure = self._failure_drawn = None
            bound = self._bound_handoff
            if (verified and bound is not None and key == bound[0]
                    and context == bound[1] and stamp > bound[2]):
                # Source commits finished=True before these exact fault logs.
                # The ordinary banner and this evidence have separate lifetimes.
                self._failure = (stamp, key, context)
            self._bound_handoff = None
            if not keys:
                keys = (key,)
            self._notice = (stamp, keys[0])
            self._queued_notices = deque(
                (stamp, queued) for queued in keys[1:]
            )
            self._received = self._clock()
            self._drawn = None

    def terminal_snapshot(self, mission_identity):
        """Return fresh bound terminal evidence independently of banner visibility."""
        with self._lock:
            context = tuple(mission_identity) if mission_identity is not None else None
            if (self._failure is not None and self._failure[2] == context
                    and 0.0 <= self._clock() - self._received < 8.0):
                return self._failure
            return None

    def failure_snapshot(self, mission_identity):
        """Only a bound fault whose ordinary banner actually completed its hold."""
        with self._lock:
            context = tuple(mission_identity) if mission_identity is not None else None
            if self._failure is not None and self._failure[2] != context:
                self._failure = self._failure_drawn = None
            if (self._failure is not None and self._failure_drawn is None
                    and self._clock() - self._received >= 8.0):
                self._failure = None
            if (self._failure is not None and self._failure_drawn is not None
                    and self._notice is None
                    and self._clock() - self._failure_drawn >= 2.0):
                return self._failure
            return None

    def discard_failure(self, *, notice_through=None):
        """Retire evidence; only a verified restart may retire old fault banners."""
        with self._lock:
            self._bound_handoff = self._failure = self._failure_drawn = None
            if notice_through is not None:
                def old_fault(token):
                    return (token is not None and token[0] <= notice_through
                            and token[1] in ('ELEVATOR FAULT', 'MAP SWITCH FAILED'))

                self._queued_notices = deque(
                    token for token in self._queued_notices if not old_fault(token)
                )
                if old_fault(self._notice):
                    self._notice = (self._queued_notices.popleft()
                                    if self._queued_notices else None)
                    self._drawn = None

    def snapshot(self):
        """Return a current notice token, or None, without extending it."""
        with self._lock:
            if self._notice is None:
                return None
            now = self._clock()
            if self._drawn is None and now - self._received >= 8.0:
                # If no frame presented the first result, do not revive a
                # later queued result after an arbitrarily long GUI outage.
                self._notice = None
                self._queued_notices.clear()
            elif self._drawn is not None and now - self._drawn >= 2.0:
                if self._queued_notices and now - self._received < 8.0:
                    self._notice = self._queued_notices.popleft()
                    # Preserve the original receipt time for the entire
                    # result sequence; a GUI outage cannot renew its age.
                    self._drawn = None
                else:
                    self._notice = None
                    self._queued_notices.clear()
            return self._notice

    def mark_drawn(self, token, key):
        """Start the hold only for the matching notice in an accepted frame."""
        with self._lock:
            if (token is not None and token == self._notice and token[1] == key
                    and self._drawn is None and self._clock() - self._received < 8.0):
                self._drawn = self._clock()
                if self._failure is not None and token == self._failure[:2]:
                    self._failure_drawn = self._drawn
