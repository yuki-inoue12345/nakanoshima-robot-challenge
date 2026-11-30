"""Failure-result and display-only stalled-navigation state.

The deployed Renya Follower publishes an explicit successful completion, but
does not publish an independently verifiable terminal *mission failure*.  A
Nav2 goal abort followed by process or node disappearance is ambiguous: the
Follower may retry, skip, be cancelled by an operator, crash, or be killed.
Consequently the Viewer must never manufacture a terminal result from process
monitoring.  Runtime aborts create bounded notices. A separately correlated failure and
continuous physical stop may authorize a reversible display, never completion.

``FailureResult`` is retained so the existing failed-result rendering can be
used if a future read-only interface supplies an authenticated contract.  No
current production callback constructs it.
"""

from dataclasses import dataclass
import math
import threading
import time


@dataclass(frozen=True)
class FailureResult:
    """A future, explicitly authenticated terminal failure observation."""

    view: object
    reason: str
    stamp: float


@dataclass(frozen=True)
class NavigationFailureDisplay:
    """One reversible large warning; this is never a mission result."""

    reason: str
    evidence_stamp: float
    elapsed_sec: float
    waypoint_number: int | None = None
    mission_context: tuple | None = None


class NavigationFailureDisplayGate:
    """Require one correlated failure and a continuous verified stop.

    The caller remains responsible for proving that the Follower state, goal
    identity and odometry are fresh.  Losing any of those inputs resets the
    twenty-second episode.  Nothing in this gate freezes mission distance or
    elapsed time.
    """

    def __init__(self, hold_sec=20.0, clock=time.monotonic):
        if not math.isfinite(hold_sec) or hold_sec <= 0.0:
            raise ValueError('navigation failure hold must be finite and positive')
        self.hold_sec = float(hold_sec)
        self._clock = clock
        self._lock = threading.RLock()
        self._key = None
        self._since = None
        self._last_now = None
        self._retired = None
        self._stop_episode = None

    def clear(self):
        with self._lock:
            if self._key is not None:
                self._retired = self._key
            self._key = None
            self._since = None
            self._stop_episode = None

    def update(self, evidence, mission_identity, **kwargs):
        with self._lock:
            return self._update_locked(evidence, mission_identity, **kwargs)

    def _update_locked(
        self,
        evidence,
        mission_identity,
        *,
        physically_stopped,
        follower_stopped,
        excluded=False,
        immediate=False,
        now=None,
        stop_episode=None,
        max_gap_sec=None,
        start_window_sec=None,
    ):
        """Return a reversible display only while every condition remains true."""
        timestamp = self._clock() if now is None else float(now)
        if not math.isfinite(timestamp):
            self.clear()
            return None
        if self._last_now is not None and (timestamp < self._last_now
                or (max_gap_sec is not None
                    and timestamp - self._last_now > max_gap_sec)):
            self.clear()
        self._last_now = timestamp
        try:
            stamp, reason, context = evidence
            stamp = float(stamp)
            context = tuple(context)
        except (TypeError, ValueError):
            self.clear()
            return None
        key = (stamp, reason, context)
        if start_window_sec is not None and (
                timestamp < stamp - .25
                or (key != self._key and timestamp - stamp > start_window_sec)):
            self.clear()
            self._retired = key
            return None
        valid = (
            math.isfinite(stamp)
            and mission_identity is not None
            and context == tuple(mission_identity)
            and bool(physically_stopped)
            and bool(follower_stopped)
            and not bool(excluded)
            and reason in ('PLANNER FAILED', 'CONTROLLER FAILED',
                           'NAVIGATION FAILED', 'MAP SWITCH FAILED',
                           'ELEVATOR FAULT', 'LOCALIZATION LOST')
        )
        if not valid:
            self.clear()
            if excluded or mission_identity is None or context != tuple(mission_identity):
                self._retired = key
            return None
        if key == self._retired:
            return None
        if key != self._key:
            self._key = key
            self._since = timestamp
            self._stop_episode = stop_episode
        elif self._stop_episode != stop_episode:
            self.clear()
            return None
        elapsed = max(0.0, timestamp - self._since)
        # Only the two explicitly committed Follower handoff faults bypass 20s.
        immediate = immediate and reason in ('MAP SWITCH FAILED', 'ELEVATOR FAULT')
        if not immediate and elapsed < self.hold_sec:
            return None
        return NavigationFailureDisplay(
            reason, stamp, elapsed, context[4] if len(context) == 5 else None,
            context if len(context) == 5 else None,
        )
