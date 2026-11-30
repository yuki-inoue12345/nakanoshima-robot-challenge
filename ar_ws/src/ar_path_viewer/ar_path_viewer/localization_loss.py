"""Display-only evidence of an unusable localization estimate.

A fresh AMCL quality failure alone is UNSTABLE. LOST requires independent
positive evidence: AMCL displacement incompatible with measured odometry, or
Nav2 rejecting its reported start position while that same estimate is bad.
This is an operational localization loss, not ground truth about robot pose.
"""

from collections import deque
from dataclasses import dataclass
import math
import re


_START_OUTSIDE = re.compile(
    r'GridBased plugin failed to plan from \([^()]+\) to \([^()]+\): '
    r'"Start Coordinates of\(([-+\d.eE]+), ([-+\d.eE]+)\) was outside bounds"'
)


@dataclass(frozen=True)
class LossObservation:
    started: float
    latest: float
    fresh: bool


class LocalizationLossGate:
    """One mission/goal's positive evidence; no elapsed-time promotion."""

    def __init__(self):
        self.reset()

    def reset(self, not_before=0.0):
        self._context = None
        self._samples = deque(maxlen=64)
        self._armed = False
        self._last_stamp = None
        self._lost_since = None
        self._latest = None
        self._bad_count = 0
        self._input_valid = False
        self._interrupted = False
        self._last_now = None
        self._not_before = not_before

    def _clock_ok(self, now):
        if not math.isfinite(now):
            return False
        if self._last_now is not None and now < self._last_now:
            self.reset(now)
            self._last_now = now
            return False
        self._last_now = now
        return True

    def _invalidate_pair(self):
        self._samples.clear()
        self._bad_count = 0
        self._input_valid = False
        if self._lost_since is not None:
            self._interrupted = True

    @staticmethod
    def _degraded(status):
        return not status.stable and status.detail.startswith((
            'AMCL position uncertainty too high:', 'AMCL yaw uncertainty too high:',
            'AMCL position jump:', 'AMCL yaw jump:',
        ))

    def observe(self, context, pose, status, odom, now, thresholds):
        """Pair fresh, frame-validated AMCL with independently measured odom.

        odom is (source_stamp, x, y, continuity_epoch), frame-validated.
        A five-second window measures displacement, not duration of instability.
        Use the existing AMCL jump/speed limits plus timestamp-skew allowance.
        """
        if not self._clock_ok(now):
            return
        if context is None:
            self.reset(self._not_before)
            return
        context = tuple(context)
        if context != self._context:
            self.reset(self._not_before)
            self._context = context
        self._last_now = now
        self._input_valid = False
        if pose is None:
            self._invalidate_pair()
            return
        stamp = pose.stamp_sec
        if (not all(math.isfinite(v) for v in (stamp, now, pose.x, pose.y))
                or pose.frame_id != thresholds.expected_frame
                or not 0.0 <= now - stamp <= thresholds.pose_timeout_sec
                or stamp <= self._not_before):
            self._invalidate_pair()
            return
        if self._last_stamp is not None:
            gap = stamp - self._last_stamp
            if gap <= 0.0:
                # Ignore replay/late pose; a new clock epoch needs a new
                # stable baseline, never the previous fault or timer.
                if gap < -thresholds.pose_timeout_sec:
                    self.reset(stamp)
                else:
                    self._invalidate_pair()
                return
            if gap > thresholds.pose_timeout_sec:
                self._invalidate_pair()
        self._last_stamp = stamp
        degraded = self._degraded(status)
        if not (status.stable or degraded or status.detail.startswith('AMCL recovery samples=')):
            self._invalidate_pair()
            return
        # A verified stable AMCL sample is necessary after startup, map change,
        # initial pose reset or a new goal. Do not arm from stale/invalid data.
        if status.stable:
            self._armed = True
        if (not self._armed or odom is None or len(odom) != 4
                or not all(math.isfinite(v) for v in odom)
                or abs(stamp - odom[0]) > .25
                or not 0.0 <= now - odom[0] <= .35):
            self._invalidate_pair()
            return
        # Keep this independent of the AR projection and distance meter.
        sample = (stamp, pose.x, pose.y, *odom, degraded)
        if self._samples and self._samples[-1][6] != odom[3]:
            self._invalidate_pair()
        while self._samples and stamp - self._samples[0][0] > 5.0:
            self._samples.popleft()
        mismatch = False
        if degraded:
            for old in self._samples:
                map_distance = math.hypot(pose.x - old[1], pose.y - old[2])
                odom_distance = math.hypot(odom[1] - old[4], odom[2] - old[5])
                skew = abs(stamp - odom[0]) + abs(old[0] - old[3])
                limit = thresholds.jump_distance_m + thresholds.max_linear_speed_mps * skew
                if map_distance - odom_distance > limit:
                    mismatch = True
                    break
        self._samples.append(sample)
        self._latest = sample
        self._input_valid = True
        self._bad_count = self._bad_count + 1 if mismatch else 0
        if self._bad_count >= 2 and (self._lost_since is None or self._interrupted):
            self._lost_since = stamp
            self._interrupted = False
        if status.stable and self._lost_since is not None and stamp > self._lost_since:
            # Existing AMCL quality gate already requires recovery hysteresis.
            # Only a newly received, odom-paired stable estimate can clear it.
            self._lost_since = None
            self._interrupted = False
            self._bad_count = 0

    def planner_start_outside(self, name, message, level, stamp, now, context,
                              thresholds):
        """Use the actual onboard Planner's start (never goal) rejection."""
        if not self._clock_ok(now):
            return
        if (str(name).lstrip('/') != 'planner_server' or level != 30
                or context is None or tuple(context) != self._context
                or not self._armed or self._latest is None or not self._input_valid
                or not math.isfinite(stamp) or not math.isfinite(now)
                or not -.25 <= now - stamp <= 1.5):
            return
        match = _START_OUTSIDE.fullmatch(str(message).strip())
        if match is None:
            return
        sample = self._latest
        if (not sample[7] or not 0.0 <= stamp - sample[0] <= thresholds.pose_timeout_sec
                or stamp <= self._not_before):
            return
        try:
            x, y = map(float, match.groups())
        except ValueError:
            return
        if (math.isfinite(x) and math.isfinite(y)
                and math.hypot(x - sample[1], y - sample[2])
                <= thresholds.max_position_stddev_m):
            if self._lost_since is None or self._interrupted:
                self._lost_since = stamp
                self._interrupted = False

    def snapshot(self, context, now, timeout=3.0):
        if not self._clock_ok(now):
            return None
        if context is None or tuple(context) != self._context:
            # An old goal must never reappear after an intervening goal or
            # loss of verified Follower context, even without an AMCL callback.
            self.reset(self._not_before)
            return None
        if (self._lost_since is None or self._latest is None
                or now < self._lost_since - .25):
            return None
        latest = self._latest[0]
        return LossObservation(self._lost_since, latest,
                               self._input_valid and not self._interrupted
                               and 0.0 <= now - latest <= timeout)

    def related_failure(self, evidence, context, now, timeout=3.0):
        """Correlate the independent fault, without changing the abort key.

        Preserve explicit controller/handoff causes. A generic/planner abort
        concurrent with confirmed unusable localization may show that active
        condition; the original abort remains the twenty-second timer key.
        """
        loss = self.snapshot(context, now, timeout)
        if (loss is None or evidence is None or evidence[2] != context
                or evidence[1] not in ('NAVIGATION FAILED', 'PLANNER FAILED')
                or evidence[0] < loss.started - .25):
            return None
        return loss
