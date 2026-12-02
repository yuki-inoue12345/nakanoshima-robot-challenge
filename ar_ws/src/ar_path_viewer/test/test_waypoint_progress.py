from types import SimpleNamespace

from ar_path_viewer.waypoint_progress import WaypointProgressGate


def follower_state(
    *,
    stamp=100.0,
    route="a" * 64,
    index=2,
    number=12,
    mode="to_pose",
    generation=4,
    activity=1,
    allowed=True,
):
    seconds = int(stamp)
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id="map",
            stamp=SimpleNamespace(
                sec=seconds,
                nanosec=int((stamp - seconds) * 1e9),
            ),
        ),
        schema_version=1,
        route_sha256=route,
        next_waypoint_index=index,
        next_waypoint_number=number,
        navigation_mode=mode,
        goal_generation=generation,
        activity=activity,
        reference_allowed=allowed,
        waypoint_count=20,
    )


def label(gate, *, now=100.1, path_generation=2, remaining=2.34, anchor=0.1):
    return gate.label(now, path_generation, remaining, anchor, 1.0)


def test_to_pose_uses_only_plan_received_after_follower_goal_state():
    gate = WaypointProgressGate()
    assert gate.update(follower_state(), 100.0, path_generation=1)
    assert label(gate, path_generation=1) is None
    assert gate.reason == "waiting_for_plan_after_goal_change"
    assert label(gate, path_generation=2) == "PLAN LEFT: 2.3 m"


def test_near_waypoint_is_formatted_in_centimetres():
    gate = WaypointProgressGate()
    gate.update(follower_state(), 100.0, path_generation=3)
    assert label(gate, path_generation=4, remaining=0.824) == (
        "PLAN LEFT: 82 cm"
    )


def test_through_poses_is_labeled_only_as_plan_remaining_distance():
    gate = WaypointProgressGate()
    gate.update(follower_state(mode="through_poses"), 100.0, path_generation=1)
    assert label(gate, path_generation=2) == "PLAN LEFT: 2.3 m"
    assert gate.reason == "valid"


def test_goal_change_invalidates_old_plan_until_new_generation_arrives():
    gate = WaypointProgressGate()
    gate.update(follower_state(index=2, generation=4), 100.0, path_generation=3)
    assert label(gate, path_generation=4) is not None

    gate.update(
        follower_state(index=3, number=13, generation=5, stamp=100.2),
        100.2,
        path_generation=4,
    )
    assert label(gate, now=100.3, path_generation=4) is None
    assert label(gate, now=100.3, path_generation=5) == (
        "PLAN LEFT: 2.3 m"
    )


def test_pause_stale_state_and_distant_path_fail_closed():
    gate = WaypointProgressGate()
    assert not gate.update(
        follower_state(activity=4, allowed=False), 100.0, path_generation=1
    )
    assert label(gate, path_generation=2) is None
    assert gate.navigation_hold_status(100.1) == "PAUSED"
    assert gate.navigation_hold_status(103.0) is None

    gate.update(follower_state(stamp=100.0), 100.0, path_generation=2)
    assert label(gate, now=103.0, path_generation=3) is None
    assert "stale" in gate.reason

    gate.update(follower_state(stamp=104.0), 104.0, path_generation=3)
    assert label(
        gate, now=104.1, path_generation=4, anchor=1.01
    ) is None
    assert gate.reason == "path_progress_not_reliable"


def test_guidance_authorization_uses_same_goal_and_freshness_gate():
    gate = WaypointProgressGate()
    gate.update(follower_state(), 100.0, path_generation=7)
    assert not gate.authorizes_plan(100.1, 7)
    assert gate.authorizes_plan(100.1, 8)
    assert not gate.authorizes_plan(103.0, 8)


def test_person_search_and_resume_expose_truthful_hold_status():
    gate = WaypointProgressGate()
    assert not gate.update(
        follower_state(activity=6, allowed=False), 100.0, path_generation=8
    )
    assert gate.navigation_hold_status(100.1) == "PERSON SEARCH"
    assert not gate.authorizes_plan(100.1, 9)

    assert gate.update(
        follower_state(activity=1, allowed=True, stamp=100.2),
        100.2,
        path_generation=9,
    )
    assert gate.navigation_hold_status(100.3) is None
    assert not gate.authorizes_plan(100.3, 9)
    assert gate.authorizes_plan(100.3, 10)


def test_hold_keeps_identity_for_text_without_authorizing_path():
    gate = WaypointProgressGate()
    assert not gate.update(
        follower_state(activity=6, allowed=False, index=4, number=14),
        100.0, path_generation=8,
    )
    view = gate.last_verified_view
    assert view.next_index == 4
    assert view.next_number == 14
    assert gate.current_view is None
    assert not gate.authorizes_plan(100.1, 9)


def test_transition_uses_plain_language_without_claiming_motion():
    gate = WaypointProgressGate()
    assert not gate.update(
        follower_state(activity=2, allowed=False), 100.0, path_generation=8
    )
    assert gate.navigation_hold_status(100.1) == 'UPDATING ROUTE'


def test_final_waypoint_distance_only_at_verified_final_to_pose():
    gate = WaypointProgressGate()
    gate.update(follower_state(index=18, number=19), 100.0, 3)
    assert gate.destination_status(100.1, 4, 2.4, 0.1, 1.0) == (
        'NEXT WP #19 | PLAN LEFT: 2.4 m | FINAL WP DIRECT: --'
    )
    assert gate.destination_status(
        100.1, 4, 2.4, 0.1, 1.0, 17.25, 30
    ) == 'NEXT WP #19 | PLAN LEFT: 2.4 m | FINAL WP #30 DIRECT: 17.2 m'
    gate.update(follower_state(index=19, number=20, generation=5,
                               stamp=100.2), 100.2, 4)
    assert gate.destination_status(100.3, 5, 2.4, 0.1, 1.0) == (
        'NEXT WP #20 | PLAN LEFT: 2.4 m | FINAL WP #20'
    )
    assert gate.destination_status(100.3, 4, 2.4, 0.1, 1.0) is None


def test_explicit_finished_accepts_count_as_next_index():
    gate = WaypointProgressGate()
    msg = follower_state(index=20, number=20, activity=9, allowed=False)
    assert not gate.update(msg, 100.0, 5)
    assert gate.navigation_hold_status(100.1) == 'ROUTE COMPLETE'
    assert gate.navigation_hold_status(103.0) is None


def test_stopped_cannot_be_reported_as_route_complete():
    gate = WaypointProgressGate()
    msg = follower_state(index=19, activity=8, allowed=False)
    assert not gate.update(msg, 100.0, 5)
    assert gate.navigation_hold_status(100.1) == 'STOPPED'


def test_nonsequential_waypoint_numbers_keep_true_final_identity():
    gate = WaypointProgressGate()
    gate.update(follower_state(index=18, number=45), 100.0, 3)
    assert gate.destination_status(100.1, 4, 2.4, 0.1, 1.0) == (
        'NEXT WP #45 | PLAN LEFT: 2.4 m | FINAL WP DIRECT: --'
    )
    gate.update(follower_state(index=19, number=90, generation=5,
                               stamp=100.2), 100.2, 4)
    assert gate.destination_status(100.3, 5, 0.8, 0.1, 1.0) == (
        'NEXT WP #90 | PLAN LEFT: 80 cm | FINAL WP #90'
    )


def test_person_search_fault_still_revokes_path_authorization():
    gate = WaypointProgressGate()
    assert gate.update(follower_state(), 100.0, path_generation=8)
    assert gate.authorizes_plan(100.1, 9)
    assert not gate.update(follower_state(activity=7, allowed=False, stamp=100.2),
                           100.2, path_generation=9)
    assert gate.navigation_hold_status(100.3) == 'PERSON SEARCH FAULT'
    assert not gate.authorizes_plan(100.3, 10)


def test_large_failure_requires_explicit_stop_not_unknown_activity_fallback():
    gate = WaypointProgressGate()
    assert not gate.update(follower_state(activity=1, allowed=False), 100.0, 1)
    view, hold = gate.failure_evidence(100.1)
    assert view is not None and hold == 'UNVERIFIED'
    assert not gate.update(follower_state(activity=8, allowed=False), 100.0, 1)
    view, hold = gate.failure_evidence(100.1)
    assert view is not None and hold == 'STOPPED'
    assert gate.failure_evidence(103.0) == (None, None)


def test_transport_unknown_wait_never_authorizes_failure_stop():
    from ar_path_viewer.odometry_distance import OdomTravelDistanceMeter

    gate = WaypointProgressGate()
    meter = OdomTravelDistanceMeter()
    assert gate.update(follower_state(), 100.0, 1)
    gate.update(follower_state(activity=0, allowed=False, stamp=100.2), 100.2, 1)
    view, hold = gate.failure_evidence(100.2)
    assert view is not None and hold == 'WAITING FOR NAV'
    assert not gate.authorizes_plan(100.2, 2)
    meter.set_follower('a' * 64, 20, 0)
    meter.observe(0., 0., 100.2)
    meter.observe(.05, 0., 100.3)
    meter.observe(.1, 0., 100.4)
    assert meter.total_m() is None
    gate.update(follower_state(activity=8, allowed=False, stamp=100.4), 100.4, 1)
    assert gate.failure_evidence(100.4)[1] == 'STOPPED'


def test_audit_older_follower_cannot_rollback_or_revive_hold():
    gate = WaypointProgressGate()
    assert gate.update(follower_state(stamp=100.0), 100.0, 1)
    assert gate.update(follower_state(stamp=100.5, index=3, generation=5), 100.5, 2)
    current = gate.current_view
    assert not gate.update(follower_state(stamp=100.0), 100.6, 3)
    assert gate.current_view == current
    assert not gate.update(follower_state(stamp=100.7, activity=8, allowed=False), 100.7, 3)
    assert not gate.update(follower_state(stamp=100.5), 100.8, 4)
    assert gate.current_view is None
    assert gate.navigation_hold_status(100.8) == 'STOPPED'
    gate.clear('map barrier')
    assert not gate.update(follower_state(stamp=100.5), 100.9, 4)
    assert gate.current_view is None
    assert gate.update(follower_state(stamp=101.0), 101.0, 4)


def test_audit_contradictory_activity_not_reported_as_stopped():
    gate = WaypointProgressGate()
    assert not gate.update(follower_state(activity=1, allowed=False), 100.0, 1)
    assert gate.navigation_hold_status(100.1) == 'UNVERIFIED'
    assert gate.failure_evidence(100.1)[1] == 'UNVERIFIED'
    assert not gate.authorizes_plan(100.1, 2)
