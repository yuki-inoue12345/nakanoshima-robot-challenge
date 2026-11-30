"""Display-only timed wait evidence for user-confirmed crosswalk routes."""
import math
import re
import threading
import time

# Exact bytes of the five NUC routes confirmed by the operator on 2026-11-30.
# Hash -> (waypoint count, confirmed waypoint numbers). Any edit fails closed.
CROSSWALKS = {
    '7fc202f1d4325268a002a1525ff0d89352dbfb8ec93afa38389a083a430ad9e7':
        (125, frozenset((17, 71, 104))),  # 0920-nakanoshima.yaml
    '37ad33086955661ff8ead667d6a2c5ff510d0c34ef823bd0872e067b4667d6e0':
        (219, frozenset((37, 144, 204))),  # 1024-nakano-5.yaml
    '9ee7ff105625dc95028ad551a473e7eaa9d36e90de27b0346ba772fe67e2ec1e':
        (207, frozenset((37, 139, 193))),  # 1024-nakano-6.yaml
    '1ac9eae8e7609d90354f978f4f98c1ce0947b2a0e46f8d6fc948527a49c6a066':
        (238, frozenset((31, 142, 208))),  # 1024-nakanoshima-2.yaml
    '1dd9f4f67abe6256d1c46fb81c3e4e8762c3b5fc7497faca5d058fd0fa9bbc84':
        (306, frozenset((99, 210, 276))),  # 1024-nakanoshima.yaml
}
_WAIT = re.compile(r'\[WP:(\d+)\] waiting for (\d+(?:\.\d+)?) seconds')
_NEW_GOAL = re.compile(r'\[WP:\d+\] \d+/\d+ goal=.+')
_OTHER_TASK = re.compile(r'\[WP:\d+\] (?:waiting for elevator cycle|waiting for Camera .+)')


class CrosswalkWaitGate:
    """Bind a fresh explicit timed wait to a verified route/goal epoch.

    No timer creates a new wait: deadline, fresh identity, Follower hold,
    and measured stationary odometry are all needed for the UI. Never call
    the Follower or change the waypoint file. Missing evidence hides the UI.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._last_stamp = -math.inf
        self._event = None
        self._consumed_identity = None
        self._shown = False

    @staticmethod
    def _identity(view, now, timeout):
        if view is None or not 0 <= now - view.stamp_sec <= timeout:
            return None
        return (view.route_sha256, view.waypoint_count, view.next_number,
                view.next_index, view.goal_generation)

    def clear(self, ros_now=None):
        """Invalidate the episode at a map boundary without replaying old logs."""
        with self._lock:
            self._event = None
            self._shown = False
            if ros_now is not None and math.isfinite(ros_now):
                self._last_stamp = max(self._last_stamp, ros_now)

    def observe(self, name, text, level, stamp, now, expected_name,
                view, timeout, map_pending=False):
        if (not expected_name or str(name).lstrip('/') != expected_name.lstrip('/')
                or not math.isfinite(stamp) or not math.isfinite(now)
                or not 0 <= now - stamp <= 1.5):
            return
        text = str(text).strip()
        match = _WAIT.fullmatch(text) if level == 20 else None
        reset = level >= 40 or (level == 20 and (
            _NEW_GOAL.fullmatch(text) or _OTHER_TASK.fullmatch(text)
            or text.startswith(('Loaded ', 'Stopped at map boundary;',
                                'Map switch failed:', 'Elevator destination map ready;',
                                'Elevator exit completed', 'Waypoint loop completed'))
            or text == 'All waypoints completed'))
        if not (reset or match):
            return
        with self._lock:
            if stamp <= self._last_stamp:
                return
            self._last_stamp = stamp
            if reset:
                self._event = None
                self._consumed_identity = None
                self._shown = False
                return
            identity = self._identity(view, now, timeout)
            if identity is None or map_pending:
                self._event = None
                return
            route, count, number, _, _ = identity
            known = CROSSWALKS.get(route)
            seconds = float(match.group(2))
            if (known is None or count != known[0] or number not in known[1]
                    or number != int(match.group(1)) or not math.isfinite(seconds)
                    or seconds <= now - stamp):
                self._event = None
                return
            if self._consumed_identity == identity:
                return  # Repeated wait logs cannot extend an episode.
            self._consumed_identity = identity
            self._event = (identity, stamp, stamp + seconds,
                           self._clock() + seconds - (now - stamp))
            self._shown = False

    def active(self, view, hold, stopped, now, timeout, map_pending=False):
        """False whenever the wait is not positively corroborated."""
        with self._lock:
            if self._event is None:
                return False
            identity, stamp, end, mono_end = self._event
            if (map_pending or not stamp <= now < end
                    or self._clock() >= mono_end
                    or self._identity(view, now, timeout) != identity):
                self._event = None
                return False
            # A hold heartbeat must postdate the explicit wait log. Transition
            # and movement before stop confirmation do not create a banner.
            ready = (hold in ('TASK WAIT', 'STOPPED') and stopped
                     and view.stamp_sec >= stamp)
            if not ready and self._shown:
                self._event = None  # Never resurrect after motion/data loss.
            if ready:
                self._shown = True
            return ready
