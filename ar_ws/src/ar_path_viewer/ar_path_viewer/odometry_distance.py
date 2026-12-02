"""Thread-safe, route-scoped measured odometry travel (display-only)."""
import math
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class OdomTravelSnapshot:
    """Immutable measured result captured at a session boundary."""

    observed_m: float
    accepted_steps: int
    rejected_gap: int
    rejected_jump: int
    rejected_bad_time: int

    @property
    def available(self) -> bool:
        return self.accepted_steps >= 2

    @property
    def is_observed_lower_bound(self) -> bool:
        return bool(
            self.rejected_gap or self.rejected_jump or self.rejected_bad_time
        )


class OdomTravelDistanceMeter:
    """Add genuine robot/odom pose increments; never fabricate missed motion.

    The result is explicitly ODOM TRAVELED, not a Nav2 route length. Missing
    observations and jumps are dropped. Only authenticated Follower activity
    can enable accumulation, so unrelated robot movement is not included.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._route = None
        self._active = False
        self._last = None
        self._total = 0.0
        self._accepted_steps = 0
        self._follower_seen_monotonic = None
        self._rejected_bad_time = 0
        self._rejected_gap = 0
        self._rejected_jump = 0
        self._stale_follower_events = 0

    def set_follower(self, route_sha256, waypoint_count, activity):
        route = str(route_sha256)
        count = int(waypoint_count)
        activity = int(activity)
        if (len(route) != 64 or any(c not in '0123456789abcdef' for c in route)
                or count < 1 or not 0 <= activity <= 10):
            return
        with self._lock:
            identity = (route, count)
            if self._route != identity:
                self._route = identity
                self._total = 0.0
                self._accepted_steps = 0
                self._rejected_bad_time = 0
                self._rejected_gap = 0
                self._rejected_jump = 0
                self._stale_follower_events = 0
                self._last = None
            was_active = self._active
            self._follower_seen_monotonic = time.monotonic()
            # Both 1 (NAVIGATING) and 2 (UPDATING ROUTE) can include actual
            # robot motion. Count ONLY adjacent measured odom positions for
            # the same verified route. Other activities remain excluded.
            self._active = activity in (1, 2)
            if not self._active or not was_active:
                self._last = None

    def observe(self, x, y, stamp):
        try:
            x, y, t = float(x), float(y), float(stamp)
        except (TypeError, ValueError):
            return
        if not all(math.isfinite(v) for v in (x, y, t)) or t <= 0.0:
            return
        with self._lock:
            if not self._active or self._route is None:
                return
            if (self._follower_seen_monotonic is None or
                    time.monotonic() - self._follower_seen_monotonic > 2.5):
                self._active = False
                self._last = None
                self._stale_follower_events += 1
                return
            last = self._last
            if last is not None and t <= last[0]:
                # Reject reordered/duplicate positions without moving the
                # integration baseline backwards or counting a segment twice.
                self._rejected_bad_time += 1
                return
            self._last = (t, x, y)
            if last is None:
                return
            dt = t - last[0]
            step = math.hypot(x - last[1], y - last[2])
            # Disallow clock resets, missing segments, improbable pose jumps.
            if dt > 0.25:
                self._rejected_gap += 1
                return
            if step > 0.035 + 1.5 * dt:
                self._rejected_jump += 1
                return
            self._total += step
            self._accepted_steps += 1

    def total_m(self):
        with self._lock:
            return self._total if self._accepted_steps >= 2 else None

    def diagnostics(self):
        """Report observed distance and rejection counts, not accuracy."""
        with self._lock:
            return {
                "observed_m": self._total,
                "accepted_steps": self._accepted_steps,
                "rejected_bad_time": self._rejected_bad_time,
                "rejected_gap": self._rejected_gap,
                "rejected_jump": self._rejected_jump,
                "stale_follower_events": self._stale_follower_events,
            }

class SessionOdomTravelDistanceMeter:
    """Measured XY distance from the AR Viewer session start, not route length.

    Unlike the route-scoped meter, it does not discard genuine odometry while
    the legacy Follower reference bridge temporarily loses goal identity.
    It never extrapolates missing motion; see diagnostics() for completeness.
    Only frame-validated /odom/filtered observations are passed by the caller.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._last = None
        self._total = 0.0
        self._accepted_steps = 0
        self._rejected_gap = 0
        self._rejected_jump = 0
        self._rejected_bad_time = 0
        self._frozen = None

    def reset(self):
        """Start a new explicitly selected Viewer session."""
        with self._lock:
            self._last = None
            self._total = 0.0
            self._accepted_steps = 0
            self._rejected_gap = 0
            self._rejected_jump = 0
            self._rejected_bad_time = 0
            self._frozen = None

    def freeze(self) -> OdomTravelSnapshot:
        """Atomically fix the result; later odometry cannot change it."""
        with self._lock:
            if self._frozen is None:
                self._frozen = self._snapshot_locked()
            return self._frozen

    def frozen_snapshot(self) -> OdomTravelSnapshot | None:
        with self._lock:
            return self._frozen

    def live_snapshot(self) -> OdomTravelSnapshot:
        """Read measured distance without freezing an active session."""
        with self._lock:
            return self._frozen or self._snapshot_locked()

    def observe(self, x, y, stamp):
        try:
            x, y, t = float(x), float(y), float(stamp)
        except (TypeError, ValueError):
            return
        if not all(math.isfinite(value) for value in (x, y, t)) or t <= 0.0:
            return
        with self._lock:
            if self._frozen is not None:
                return
            last = self._last
            if last is not None and t <= last[0]:
                # Reject reordered/duplicate positions without moving the
                # integration baseline backwards or counting a segment twice.
                self._rejected_bad_time += 1
                return
            self._last = (t, x, y)
            if last is None:
                return
            dt = t - last[0]
            step = math.hypot(x - last[1], y - last[2])
            if dt > 0.25:
                self._rejected_gap += 1
                return
            if step > 0.035 + 1.5 * dt:
                self._rejected_jump += 1
                return
            self._total += step
            self._accepted_steps += 1

    def total_m(self):
        with self._lock:
            snapshot = self._frozen or self._snapshot_locked()
            return snapshot.observed_m if snapshot.available else None

    def _snapshot_locked(self) -> OdomTravelSnapshot:
        return OdomTravelSnapshot(
            observed_m=self._total,
            accepted_steps=self._accepted_steps,
            rejected_gap=self._rejected_gap,
            rejected_jump=self._rejected_jump,
            rejected_bad_time=self._rejected_bad_time,
        )

    def diagnostics(self):
        with self._lock:
            snapshot = self._frozen or self._snapshot_locked()
            return {
                'observed_m': snapshot.observed_m,
                'accepted_steps': snapshot.accepted_steps,
                'rejected_gap': snapshot.rejected_gap,
                'rejected_jump': snapshot.rejected_jump,
                'rejected_bad_time': snapshot.rejected_bad_time,
                'frozen': self._frozen is not None,
            }
