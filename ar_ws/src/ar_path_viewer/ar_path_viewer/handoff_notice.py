"""Bounded display notices for explicit Renya Follower events, not control."""
import math
import re
import threading
import time

_MAP_START = re.compile(r'Stopped at map boundary; switching to (.+)')
_MAP_READY = re.compile(r'Map (.+) ready; restarting at waypoint 1')
_ELEVATOR_START = re.compile(r'\[WP:\d+\] waiting for elevator cycle')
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
        self._received = 0.0
        self._drawn = None

    def observe(self, name, message, level, stamp, ros_now, expected_name):
        """Process only recognized INFO/ERROR events from the named Follower."""
        if (not expected_name or str(name).lstrip('/') != expected_name.lstrip('/')
                or not math.isfinite(stamp) or not math.isfinite(ros_now)
                or not -.25 <= ros_now - stamp <= 1.5):
            return
        text = str(message).strip()
        start = _MAP_START.fullmatch(text) if level == 20 else None
        ready = _MAP_READY.fullmatch(text) if level == 20 else None
        reset = level == 20 and (
            bool(_ELEVATOR_START.fullmatch(text)) or text.startswith('Loaded '))
        key = None
        if ready:
            key = 'MAP SWITCH COMPLETE'
        elif level == 20 and text in (
                'Elevator destination map ready; starting arrival waypoints',
                'Elevator exit completed on a new map; departure route finished'):
            key = 'ELEVATOR COMPLETE'
        elif (level == 40 and text.startswith('Map switch failed: ')
              and text.endswith('check the map/localization and restart waypoint following.')):
            key = 'MAP SWITCH FAILED'
        elif (level == 40 and text.startswith(_ELEVATOR_FAULT_PREFIXES)
              and text.endswith('; no next waypoint will be sent')):
            key = 'ELEVATOR FAULT'
        if not (start or reset or key):
            return
        with self._lock:
            if stamp <= self._last_stamp:
                return
            self._last_stamp = stamp
            if start or reset:
                self._target = start.group(1) if start else None
                self._notice = None
                return
            if ready and self._target is not None and ready.group(1) != self._target:
                return
            self._target = None
            self._notice = (stamp, key)
            self._received = self._clock()
            self._drawn = None

    def snapshot(self):
        """Return a current notice token, or None, without extending it."""
        with self._lock:
            if self._notice is None:
                return None
            now = self._clock()
            if (self._drawn is None and now - self._received >= 8.0
                    or self._drawn is not None and now - self._drawn >= 2.0):
                self._notice = None
            return self._notice

    def mark_drawn(self, token, key):
        """Start the hold only for the matching notice in an accepted frame."""
        with self._lock:
            if (token is not None and token == self._notice and token[1] == key
                    and self._drawn is None and self._clock() - self._received < 8.0):
                self._drawn = self._clock()
