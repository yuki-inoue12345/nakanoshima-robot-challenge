"""Completion needs one final goal and three ordered independent facts."""

from action_msgs.msg import GoalStatus
from ar_reference_planner.legacy_completion import LegacyCompletionGate
import pytest


ROUTE = 'a' * 64
GOAL = '01' * 16


def _bound_gate():
    gate = LegacyCompletionGate('koko_waypoint_follower', 2.0)
    gate.bind_final_goal(
        route_sha256=ROUTE, goal_generation=10, goal_uuid=GOAL,
        final_index=9, final_number=10, waypoint_count=10,
    )
    return gate


def test_real_wp10_event_order_verifies_completion():
    gate = _bound_gate()
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 100.000)
    gate.observe_log('koko_waypoint_follower',
                     '[WP:10] reached by Nav2', 100.009)
    gate.observe_log('koko_waypoint_follower',
                     'All waypoints completed', 100.019)

    result = gate.completion(100.2)
    assert result is not None
    assert result.goal_uuid == GOAL
    assert result.final_number == 10
    # A completion is an intentional latch until a verified new goal resets it.
    assert gate.completion(300.0) == result


def test_stopped_or_success_alone_never_completes():
    gate = _bound_gate()
    assert gate.completion(1.0) is None
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 2.0)
    assert gate.completion(2.1) is None


def test_other_goal_route_or_waypoint_cannot_complete():
    gate = _bound_gate()
    gate.observe_status('02' * 16, GoalStatus.STATUS_SUCCEEDED, 10.0)
    gate.observe_log('other_follower', '[WP:10] reached by Nav2', 10.1)
    gate.observe_log('koko_waypoint_follower',
                     '[WP:9] reached by Nav2', 10.2)
    gate.observe_log('koko_waypoint_follower',
                     'All waypoints completed', 10.3)
    assert gate.completion(10.4) is None


def test_cancel_abort_and_out_of_order_logs_fail_closed():
    for status in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED):
        gate = _bound_gate()
        gate.observe_status(GOAL, status, 20.0)
        gate.observe_log('koko_waypoint_follower',
                         '[WP:10] reached by Nav2', 20.1)
        gate.observe_log('koko_waypoint_follower',
                         'All waypoints completed', 20.2)
        assert gate.completion(20.3) is None

    gate = _bound_gate()
    gate.observe_log('koko_waypoint_follower',
                     'All waypoints completed', 30.0)
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 30.1)
    gate.observe_log('koko_waypoint_follower',
                     '[WP:10] reached by Nav2', 30.2)
    assert gate.completion(30.3) is None


def test_evidence_outside_window_is_rejected():
    gate = _bound_gate()
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 40.0)
    gate.observe_log('koko_waypoint_follower',
                     '[WP:10] reached by Nav2', 43.0)
    gate.observe_log('koko_waypoint_follower',
                     'All waypoints completed', 43.1)
    assert gate.completion(43.2) is None


def test_duplicate_success_status_and_logs_do_not_erase_completion():
    """The same SUCCEEDED can be re-announced after follower completion."""
    gate = _bound_gate()
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 100.000)
    gate.observe_log('koko_waypoint_follower',
                     '[WP:10] reached by Nav2', 100.009)
    gate.observe_log('koko_waypoint_follower',
                     'All waypoints completed', 100.019)
    completed = gate.completion(100.020)
    assert completed is not None

    # Repeat the SAME action status after the original completion.  It must
    # not overwrite the first success timestamp and destroy the result.
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 100.220)
    assert gate.completion(100.230) == completed

    # Duplicate messages from the same Follower must be harmless too.
    gate.observe_log('koko_waypoint_follower',
                     '[WP:10] reached by Nav2', 100.300)
    gate.observe_log('koko_waypoint_follower',
                     'All waypoints completed', 100.320)
    assert gate.completion(100.400) == completed

    # A genuinely contradictory terminal status must still invalidate it.
    gate.observe_status(GOAL, GoalStatus.STATUS_ABORTED, 100.500)
    assert gate.completion(100.510) is None


def test_repeated_success_earliest_evidence_kept_before_logs():
    gate = _bound_gate()
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 200.000)
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 200.100)
    gate.observe_log('koko_waypoint_follower',
                     '[WP:10] reached by Nav2', 200.110)
    gate.observe_log('koko_waypoint_follower',
                     'All waypoints completed', 200.120)
    assert gate.completion(200.130) is not None


def test_final_threshold_cancel_and_formal_follower_completion_are_verified():
    """Follower-owned threshold arrival is valid only after its terminal log."""
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.33 m', 300.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 300.1)
    assert gate.completion(300.2) is None

    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 310.0,
    )
    result = gate.completion(310.1)
    assert result is not None
    assert result.goal_uuid == GOAL
    assert result.final_number == 10


def test_cancel_callback_may_arrive_just_before_threshold_rosout():
    """Cross-topic DDS delivery may invert two nearly simultaneous facts."""
    gate = _bound_gate()
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 320.0)
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.33 m', 320.1,
    )
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 320.2,
    )
    assert gate.completion(320.3) is not None


def test_cancel_status_may_arrive_just_after_ordered_follower_logs():
    """Action status and rosout are separate DDS streams."""
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.33 m', 330.0,
    )
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 330.1,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 330.2)
    assert gate.completion(330.3) is not None


def test_dec2_wp30_threshold_and_cancel_without_terminal_log_stays_unconfirmed():
    """The supplied Dec 2 evidence ended before the route's map-switch task."""
    gate = LegacyCompletionGate('koko_waypoint_follower', 2.0)
    goal = '30' * 16
    gate.bind_final_goal(
        route_sha256=(
            '942fb3103fdce7a341b81cd7714a72db8def02b3ee2436c71fe6dd9c2eed6833'
        ),
        goal_generation=1712792888051,
        goal_uuid=goal,
        final_index=29,
        final_number=30,
        waypoint_count=30,
    )
    gate.observe_log(
        'koko_waypoint_follower', '[WP:30] threshold reached at 0.33 m', 0.0,
    )
    gate.observe_status(goal, GoalStatus.STATUS_CANCELED, 0.089)

    assert gate.completion(19.0) is None


def test_wait_or_person_search_does_not_complete_until_formal_terminal_log():
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.40 m', 400.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 400.1)

    # A final wait or person search can remain pending after Nav2 cancellation.
    assert gate.completion(465.0) is None
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 465.1,
    )
    assert gate.completion(465.2) is not None


def test_map_or_elevator_handoff_to_new_goal_rejects_old_terminal_log():
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.40 m', 480.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 480.1)
    assert gate.completion(480.2) is None

    # A map/elevator continuation creates another goal generation. This also
    # covers a same-route map reload: UUID/generation still changes.
    next_goal = '04' * 16
    gate.bind_final_goal(
        route_sha256=ROUTE,
        goal_generation=11,
        goal_uuid=next_goal,
        final_index=9,
        final_number=10,
        waypoint_count=10,
    )
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 480.3,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 480.4)
    assert gate.completion(480.5) is None


def test_manual_cancel_abort_and_final_skip_cannot_use_terminal_text_alone():
    gate = _bound_gate()
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 500.0)
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 500.1,
    )
    assert gate.completion(500.2) is None

    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.30 m', 510.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_ABORTED, 510.1)
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 510.2,
    )
    assert gate.completion(510.3) is None

    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower',
        '[WP:10] Skipping failed waypoint and continuing to next waypoint',
        520.0,
    )
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 520.1,
    )
    assert gate.completion(520.2) is None


def test_old_goal_and_old_mission_threshold_evidence_cannot_complete_new_binding():
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.30 m', 600.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 600.1)

    new_goal = '03' * 16
    gate.bind_final_goal(
        route_sha256='b' * 64,
        goal_generation=11,
        goal_uuid=new_goal,
        final_index=9,
        final_number=10,
        waypoint_count=10,
    )
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 600.2,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 600.3)
    assert gate.completion(600.4) is None


def test_threshold_completion_evidence_expires_and_duplicate_cancel_is_harmless():
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.30 m', 700.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 700.1)
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 700.2)
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 821.0,
    )
    assert gate.completion(821.1) is None


def test_delayed_terminal_log_from_before_current_arrival_is_rejected():
    """Receipt time cannot make an old rosout record current."""
    gate = LegacyCompletionGate('koko_waypoint_follower', 2.0, 120.0)
    gate.bind_final_goal(
        route_sha256=ROUTE, goal_generation=10, goal_uuid=GOAL,
        final_index=9, final_number=10, waypoint_count=10,
        goal_started_stamp=1_000.0,
    )
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.30 m',
        100.0, source_stamp=1_010.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 100.1)
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed',
        110.0, source_stamp=999.0,
    )

    assert gate.completion(110.1) is None
    assert gate.reason == 'follower_log_predates_bound_goal'


def test_source_time_rollback_cannot_join_terminal_to_current_threshold():
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.30 m',
        200.0, source_stamp=2_000.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 200.1)
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed',
        200.2, source_stamp=1_999.0,
    )

    assert gate.completion(200.3) is None
    assert gate.reason == 'stale_all_waypoints_completed_log'


@pytest.mark.parametrize(
    ('contradiction', 'expected_reason'),
    [
        (
            '[WP:10] person search fault: camera_reported_unsafe_completion; '
            'navigation remains stopped',
            'final_waypoint_person_search_fault',
        ),
        (
            '[WP:10] Skipping failed waypoint and continuing to next waypoint '
            '(stop_on_failure=false)',
            'final_waypoint_skipped',
        ),
        (
            'Map switch failed: localization confirmation timed out. '
            'Navigation is held stopped; restart the route after correcting it',
            'final_waypoint_map_switch_failed',
        ),
    ],
)
def test_explicit_follower_failure_invalidates_threshold_evidence(
    contradiction, expected_reason,
):
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.30 m', 300.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 300.1)
    gate.observe_log('koko_waypoint_follower', contradiction, 305.0)

    assert gate.completion(305.1) is None
    assert gate.reason == expected_reason
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 310.0,
    )
    assert gate.completion(310.1) is None


def test_succeeded_after_threshold_cancel_is_contradictory():
    gate = _bound_gate()
    gate.observe_log(
        'koko_waypoint_follower', '[WP:10] threshold reached at 0.30 m', 400.0,
    )
    gate.observe_status(GOAL, GoalStatus.STATUS_CANCELED, 400.1)
    gate.observe_status(GOAL, GoalStatus.STATUS_SUCCEEDED, 400.2)
    gate.observe_log(
        'koko_waypoint_follower', 'All waypoints completed', 410.0,
    )

    assert gate.completion(410.1) is None
