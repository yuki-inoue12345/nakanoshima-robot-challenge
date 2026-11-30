"""Read-only evidence used by the two large mission result cards."""

from dataclasses import dataclass
import math
import re
import threading


class CompletionMotionGate:
    """Dismiss a successful result once fresh measured movement lasts 1 s.

    The latch belongs to the exact result object, not its route or timestamp.
    Unknown, stationary and interrupted observations never dismiss a result.
    Dismissal cannot change the frozen mission metrics.
    """

    def __init__(self, hold_sec=1.0, stale_sec=.35):
        self.hold_sec = hold_sec
        self.stale_sec = stale_sec
        self._lock = threading.RLock()
        self._result = None
        self._since = None
        self._last = None
        self._dismissed = False

    def observe(self, result, *, moving, stamp, now):
        with self._lock:
            if result is not self._result:
                self._result = result
                self._since = self._last = None
                self._dismissed = False
            if result is None or result.get('failed') or self._dismissed:
                return
            if (moving is not True or stamp is None or not math.isfinite(stamp)
                    or not math.isfinite(now) or stamp <= result['completed_ros_sec']
                    or not 0.0 <= now - stamp <= self.stale_sec):
                self._since = self._last = None
                return
            if self._last is not None:
                last_stamp, last_now = self._last
                if stamp <= last_stamp or now < last_now:
                    self._since = self._last = None
                    return
                if (stamp - last_stamp > self.stale_sec
                        or now - last_now > self.stale_sec):
                    self._since = None
            self._last = (stamp, now)
            if self._since is None:
                self._since = stamp
            if stamp - self._since >= self.hold_sec:
                self._dismissed = True

    def dismissed(self, result):
        with self._lock:
            return result is not None and self._result is result and self._dismissed


_REACHED = re.compile(r'\[WP:(\d+)\] (?:reached by Nav2|threshold reached at \d+(?:\.\d+)? m)')
_SKIPPED = re.compile(r'\[WP:(\d+)\] Skipping failed waypoint and continuing to next waypoint \(stop_on_failure=false\)')


@dataclass(frozen=True)
class ArrivalSummary:
    reached: int
    exact: bool


class ArrivalEvidence:
    """Count positively observed arrivals, not merely a moving route index.

    The legacy interface has no cumulative arrival/skip counter. Only logs
    matched to a recently verified goal are counted. Missing logs, grouped
    through-poses goals, or late subscription can therefore yield a lower bound.
    Scope matches existing MISSION: selected route/floor from the start index.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._identity = None
        self._start = None
        self._contexts = []
        self._reached = set()
        self._skipped = set()
        self._stamp = None
        self._ambiguous = False

    def reset(self, identity, start):
        with self._lock:
            self._identity = identity
            self._start = start
            self._contexts.clear()
            self._reached.clear()
            self._skipped.clear()
            self._stamp = None
            self._ambiguous = False

    def goal(self, identity, index, number, generation, stamp):
        with self._lock:
            if (identity != self._identity or self._start is None
                    or not self._start <= index < identity[1]
                    or not math.isfinite(stamp) or stamp <= 0):
                return
            if self._stamp is not None and stamp < self._stamp:
                # Do not attribute pre-rewind log events to a new clock epoch.
                self._contexts.clear()
                self._reached.clear()
                self._skipped.clear()
                self._ambiguous = True
            if self._contexts:
                previous = self._contexts[-1][0]
                if index < previous[0]:
                    # A loop/revisit is not a new independently proven mission.
                    # The count is still a lower bound; skip completeness is not.
                    self._ambiguous = True
                if index in self._skipped and previous != (index, number, generation):
                    self._skipped.discard(index)
                    self._ambiguous = True
            self._stamp = stamp
            key = (index, number, generation)
            if self._contexts and self._contexts[-1][0] == key:
                key, first, _last = self._contexts[-1]
                self._contexts[-1] = (key, first, stamp)
            else:
                self._contexts.append((key, stamp, stamp))
            self._contexts = [row for row in self._contexts if stamp - row[2] <= 2.5]

    def observe(self, name, message, level, stamp, now, expected_name, identity):
        if (not expected_name or str(name).lstrip('/') != expected_name.lstrip('/')
                or not math.isfinite(stamp) or not math.isfinite(now)
                or not 0.0 <= now - stamp <= 1.5):
            return
        reached = _REACHED.fullmatch(message) if level == 20 else None
        skipped = _SKIPPED.fullmatch(message) if level == 30 else None
        match = reached or skipped
        if match is None:
            return
        number = int(match.group(1))
        with self._lock:
            if identity != self._identity or self._start is None:
                return
            # Old or reordered logs can arrive just after the next goal.
            # Match a unique index in the recent, verified goal intervals.
            candidates = set()
            for pos, (key, first, last) in enumerate(self._contexts):
                index, wp, _generation = key
                end = (min(last + 2.5, self._contexts[pos + 1][1])
                       if pos + 1 < len(self._contexts) else last + 2.5)
                if wp == number and first <= stamp <= end:
                    candidates.add(index)
            if len(candidates) != 1:
                return
            index = candidates.pop()
            if reached:
                self._reached.add(index)
                self._skipped.discard(index)
            elif index not in self._reached:
                self._skipped.add(index)

    def summary(self, identity, *, complete=False, final_index=None):
        with self._lock:
            if identity != self._identity or self._start is None:
                return None
            final_verified = (complete and final_index == identity[1] - 1
                              and final_index >= self._start)
            # Verified final Nav2 success, not mere Follower disappearance.
            count = len(self._reached) + int(final_verified and final_index not in self._reached)
            total = identity[1] - self._start
            accounted = len(self._reached) + len(self._skipped)
            if final_verified and final_index not in self._reached and final_index not in self._skipped:
                accounted += 1
            exact = count == total or (complete and not self._ambiguous and accounted == total)
            return ArrivalSummary(count, exact)
