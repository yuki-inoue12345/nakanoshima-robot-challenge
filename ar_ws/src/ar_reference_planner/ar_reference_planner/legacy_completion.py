"""Strict, read-only completion evidence for the legacy Follower."""

from dataclasses import dataclass
import math
import re

from action_msgs.msg import GoalStatus


_REACHED_BY_NAV2 = re.compile(r'\[WP:(\d+)\] reached by Nav2')
_THRESHOLD_REACHED = re.compile(
    r'\[WP:(\d+)\] threshold reached at ([0-9]+(?:\.[0-9]+)?) m'
)
_SKIPPED_FAILED = re.compile(
    r'\[WP:(\d+)\] Skipping failed waypoint and continuing to next waypoint '
    r'\(stop_on_failure=false\)'
)
_PERSON_SEARCH_FAULT = re.compile(
    r'\[WP:(\d+)\] person search fault: .+; navigation remains stopped'
)


@dataclass(frozen=True)
class LegacyCompletion:
    """Identity of one independently verified completed route."""

    route_sha256: str
    goal_generation: int
    goal_uuid: str
    final_index: int
    final_number: int
    waypoint_count: int


class LegacyCompletionGate:
    """
    Join one final goal with either of the Follower's formal arrival paths.

    No single STOPPED state, old action status, or log line can complete a
    route. The ordinary path requires Nav2 SUCCEEDED, the exact final-WP
    reached log, and the Follower's terminal log. The task/threshold path
    requires the exact final-WP threshold log, cancellation of that same
    Nav2 goal, and the terminal log after all pending work completes.
    """

    def __init__(
        self,
        expected_node_name: str,
        evidence_window_sec: float = 2.0,
        followup_window_sec: float = 120.0,
    ):
        self.expected_node_name = str(expected_node_name).lstrip('/')
        self.evidence_window_sec = float(evidence_window_sec)
        self.followup_window_sec = float(followup_window_sec)
        if (
            not self.expected_node_name
            or not 0.25 <= self.evidence_window_sec <= 10.0
            or not self.evidence_window_sec <= self.followup_window_sec <= 600.0
        ):
            raise ValueError('invalid legacy completion gate configuration')
        self.reset('waiting_for_final_goal')

    def reset(self, reason: str) -> None:
        self._binding = None
        self._succeeded_at = None
        self._reached_at = None
        self._threshold_at = None
        self._canceled_at = None
        self._all_complete_at = None
        self._goal_started_stamp = None
        self._reached_stamp = None
        self._threshold_stamp = None
        self.reason = str(reason)

    def bind_final_goal(
        self, *, route_sha256: str, goal_generation: int, goal_uuid: str,
        final_index: int, final_number: int, waypoint_count: int,
        goal_started_stamp: float | None = None,
    ) -> None:
        binding = LegacyCompletion(
            str(route_sha256), int(goal_generation), str(goal_uuid),
            int(final_index), int(final_number), int(waypoint_count),
        )
        if (
            len(binding.route_sha256) != 64
            or len(binding.goal_uuid) != 32
            or binding.waypoint_count < 1
            or binding.final_index != binding.waypoint_count - 1
            or binding.goal_generation < 1
        ):
            self.reset('invalid_final_goal_binding')
            return
        if binding != self._binding:
            self.reset('waiting_for_final_goal_evidence')
            self._binding = binding
        if goal_started_stamp is not None:
            stamp = float(goal_started_stamp)
            if math.isfinite(stamp) and stamp >= 0.0:
                self._goal_started_stamp = stamp

    def observe_status(self, goal_uuid: str, status: int, now: float) -> None:
        if self._binding is None or str(goal_uuid) != self._binding.goal_uuid:
            return
        status = int(status)
        if status == GoalStatus.STATUS_SUCCEEDED:
            if self._canceled_at is not None or self._threshold_at is not None:
                self.reset('contradictory_final_goal_succeeded_after_threshold')
                return
            # Action status is a snapshot and may be published more than
            # once. Never replace the FIRST observed success time,
            # especially after follower evidence completed the route.
            if self._succeeded_at is None:
                self._succeeded_at = float(now)
            self.reason = 'waiting_for_follower_completion_log'
        elif status == GoalStatus.STATUS_CANCELED:
            # A threshold-triggered task arrival intentionally cancels its
            # still-active Nav2 goal. Cross-topic delivery can place this
            # status just before the rosout threshold line, so retain the
            # first timestamp briefly. It is never sufficient without both
            # that line and the later formal Follower terminal log.
            if self._succeeded_at is not None or self._reached_at is not None:
                self.reset('contradictory_final_goal_canceled')
                return
            if self._canceled_at is None:
                self._canceled_at = float(now)
            self.reason = (
                'waiting_for_follower_completion_log'
                if self._threshold_at is not None
                else 'waiting_for_final_threshold_log'
            )
        elif status == GoalStatus.STATUS_ABORTED:
            self.reset('final_goal_not_succeeded')

    def observe_log(
        self, node_name: str, message: str, now: float,
        source_stamp: float | None = None,
    ) -> None:
        if self._binding is None:
            return
        if str(node_name).lstrip('/') != self.expected_node_name:
            return
        text = str(message).strip()
        stamp = float(now) if source_stamp is None else float(source_stamp)
        if not math.isfinite(stamp) or stamp < 0.0:
            self.reason = 'follower_log_stamp_invalid'
            return
        if (
            self._goal_started_stamp is not None
            and stamp < self._goal_started_stamp
        ):
            self.reason = 'follower_log_predates_bound_goal'
            return
        reached = _REACHED_BY_NAV2.fullmatch(text)
        threshold = _THRESHOLD_REACHED.fullmatch(text)
        skipped = _SKIPPED_FAILED.fullmatch(text)
        person_fault = _PERSON_SEARCH_FAULT.fullmatch(text)
        if skipped is not None:
            if int(skipped.group(1)) == self._binding.final_number:
                self.reset('final_waypoint_skipped')
            return
        if person_fault is not None:
            if int(person_fault.group(1)) == self._binding.final_number:
                self.reset('final_waypoint_person_search_fault')
            return
        if text.startswith('Map switch failed:'):
            self.reset('final_waypoint_map_switch_failed')
            return
        if reached is not None:
            if int(reached.group(1)) != self._binding.final_number:
                self.reset('follower_reached_nonfinal_waypoint')
                return
            # Preserve the first final-WP evidence; a duplicate log
            # must not invalidate a previously proven completion.
            if self._reached_at is None:
                self._reached_at = float(now)
                self._reached_stamp = stamp
            self.reason = 'waiting_for_all_waypoints_completed'
        elif threshold is not None:
            if int(threshold.group(1)) != self._binding.final_number:
                self.reset('follower_threshold_nonfinal_waypoint')
                return
            if self._succeeded_at is not None or self._reached_at is not None:
                self.reason = 'threshold_ignored_after_exact_arrival'
                return
            if self._threshold_at is None:
                self._threshold_at = float(now)
                self._threshold_stamp = stamp
            self.reason = (
                'waiting_for_all_waypoints_completed'
                if self._canceled_at is not None
                else 'waiting_for_final_goal_cancellation'
            )
        elif text == 'All waypoints completed':
            # A verified exact arrival or a close threshold/cancel pair must
            # precede this line. This rejects final-WP skips, manual cancels,
            # stale text, and incomplete map/elevator/person-search work.
            # rosout preserves the Follower's threshold -> terminal order,
            # while the action-status DDS stream may arrive slightly later.
            # Retain the terminal line when threshold evidence exists; the
            # gate still cannot complete until matching cancellation arrives.
            if self._reached_at is None and self._threshold_at is None:
                self.reason = 'all_waypoints_without_final_reached'
                return
            arrival_stamp = (
                self._reached_stamp
                if self._reached_at is not None
                else self._threshold_stamp
            )
            if arrival_stamp is None or stamp < arrival_stamp:
                self.reason = 'stale_all_waypoints_completed_log'
                return
            if self._all_complete_at is None:
                self._all_complete_at = float(now)

    def completion(self, now: float) -> LegacyCompletion | None:
        if self._binding is None:
            return None
        nav2_evidence = (
            self._succeeded_at, self._reached_at, self._all_complete_at,
        )
        if all(value is not None for value in nav2_evidence):
            first, last = min(nav2_evidence), max(nav2_evidence)
            valid = (
                self._succeeded_at <= self._reached_at <= self._all_complete_at
                and last - first <= self.evidence_window_sec
                and float(now) >= last
            )
        else:
            threshold_evidence = (
                self._threshold_at, self._canceled_at, self._all_complete_at,
            )
            if all(value is not None for value in threshold_evidence):
                valid = (
                    abs(self._canceled_at - self._threshold_at)
                    <= self.evidence_window_sec
                    and self._threshold_at <= self._all_complete_at
                    and self._canceled_at
                    <= self._all_complete_at + self.evidence_window_sec
                    and self._all_complete_at - self._threshold_at
                    <= self.followup_window_sec
                    and float(now) >= self._all_complete_at
                )
            else:
                observed = tuple(
                    value for value in (self._threshold_at, self._canceled_at)
                    if value is not None
                )
                if observed:
                    timeout = (
                        self.followup_window_sec
                        if len(observed) == 2
                        else self.evidence_window_sec
                    )
                    if float(now) - max(observed) > timeout:
                        self.reset('threshold_completion_evidence_expired')
                return None
        if not valid:
            self.reset('completion_evidence_expired_or_out_of_order')
            return None
        self.reason = 'legacy_route_completion_verified'
        return self._binding
