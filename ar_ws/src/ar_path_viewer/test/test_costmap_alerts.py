"""Evidence and rendering tests for neutral Costmap alerts/minimap."""

import cv2
import numpy as np
import pytest

from ar_path_viewer.costmap_alerts import (
    CostmapAlert,
    CostmapAlertSettings,
    CostmapAlertGate,
    CostmapAlertHistoryGate,
    evaluate_costmap_alert,
    evaluate_path_cost_alert,
    evaluate_forward_cost_alert,
    evaluate_robot_proximity_alert,
    _minimum_polyline_corridor_distance,
    prepare_costmap_alert_inputs,
)
from ar_path_viewer.costmap_minimap import CostmapMinimap, draw_costmap_minimap
from ar_path_viewer.rendering import render_frame


def _path():
    return np.asarray(((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))


def test_spatial_corridor_distance_matches_exact_distance_for_alert_evidence():
    rng = np.random.default_rng(20261128)
    points = rng.uniform((-2.0, -2.0), (6.0, 2.0), size=(900, 2))
    path_x = np.linspace(0.0, 5.0, 301)
    path = np.column_stack((path_x, 0.7 * np.sin(path_x * 2.0)))
    # Independent brute-force reference for this bounded test case.
    segment_start = path[:-1]
    segment_vector = path[1:] - segment_start
    denominator = np.einsum("ij,ij->i", segment_vector, segment_vector)
    delta = points[:, None, :] - segment_start[None, :, :]
    fraction = np.clip(
        np.einsum("csi,si->cs", delta, segment_vector)
        / np.where(denominator > 1e-12, denominator, 1.0)[None, :],
        0.0, 1.0,
    )
    projected = delta - fraction[:, :, None] * segment_vector[None, :, :]
    exact = float(np.sqrt(np.min(
        np.einsum("csi,csi->cs", projected, projected)
    )))
    bounded = _minimum_polyline_corridor_distance(points, path, 0.35)
    assert exact <= 0.35
    assert bounded == pytest.approx(exact, abs=1e-12)

    far = points + np.asarray((0.0, 10.0))
    assert _minimum_polyline_corridor_distance(far, path, 0.35) == np.inf


def test_prepared_alert_evidence_is_reused_without_changing_results():
    points = np.asarray(((0.55, 0.0, 0.0), (1.0, 0.1, 0.0)))
    costs = np.asarray((100, 85), dtype=np.int16)
    prepared, reason = prepare_costmap_alert_inputs(points, costs)
    assert reason == "valid"
    direct = evaluate_robot_proximity_alert(
        points, costs, lethal_cost_min=100
    )
    reused = evaluate_robot_proximity_alert(
        points, costs, lethal_cost_min=100, prepared=prepared
    )
    assert reused == direct


def test_corridor_boundary_turns_duplicates_and_unknown_cells_match_policy():
    settings = CostmapAlertSettings(path_corridor_width_m=0.35)
    just_inside = np.nextafter(settings.path_corridor_width_m, 0.0)
    just_outside = np.nextafter(settings.path_corridor_width_m, np.inf)
    turning_path = np.asarray((
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),  # duplicate point / zero-length segment
        (1.0, 1.0, 0.0),
    ))
    points = np.asarray((
        (0.5, 0.35, 0.0),       # exactly on the corridor boundary
        (0.5, just_outside, 0.0),
        (1.0 + just_inside, 0.5, 0.0),  # inside after the 90-degree turn
        (0.5, 0.0, 0.0),        # unknown must not alert
    ))
    costs = np.asarray((60, 60, 100, -1), dtype=np.int16)

    alert, reason = evaluate_path_cost_alert(
        points, costs, turning_path,
        high_cost_min=60, lethal_cost_min=100, settings=settings,
    )
    assert alert is not None
    assert alert.kind == "lethal_path"
    assert reason == "lethal_cost_near_path"
    assert alert.detail == "path_distance_m=0.350"

    outside, reason = evaluate_path_cost_alert(
        points[[1, 3]], costs[[1, 3]], turning_path,
        high_cost_min=60, lethal_cost_min=100, settings=settings,
    )
    assert outside is None
    assert reason == "no_cost_near_path"


def test_alert_precedence_distinguishes_nearby_lethal_and_high_path_cost():
    points = np.asarray(((0.4, 0.1, 0.0), (2.0, 0.1, 0.0), (2.0, 1.0, 0.0)))
    nearby, reason = evaluate_costmap_alert(
        points, np.asarray((100, 70, 0)), _path(),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert nearby.label == "COSTMAP ALERT: NEARBY"
    assert reason == "lethal_cost_near_robot"

    high, reason = evaluate_costmap_alert(
        points[1:], np.asarray((70, 0)), _path(),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert high.label == "HIGH COST NEAR PATH"
    assert reason == "high_cost_near_path"
    assert "danger" not in high.label.lower()


def test_alert_is_suppressed_for_invalid_path_and_debounced():
    points = np.asarray(((2.0, 0.1, 0.0),))
    alert, reason = evaluate_costmap_alert(
        points, np.asarray((100,)), np.empty((0, 3)),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert alert is None
    assert reason == "real_path_unavailable"

    now = [0.0]
    gate = CostmapAlertGate(0.25, clock=lambda: now[0])
    alert, _ = evaluate_costmap_alert(
        points, np.asarray((100,)), _path(),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert gate.update(alert) is None
    now[0] = 0.25
    assert gate.update(alert).label == "LETHAL COST NEAR PATH"
    assert gate.update(None) is None


def test_robot_proximity_alert_does_not_require_a_real_path():
    """A fresh exact-time lethal cell near the footprint is independent of /plan."""
    points = np.asarray(((0.55, 0.15, 0.0), (2.0, 0.0, 0.0)))
    costs = np.asarray((100, 0), dtype=np.int16)

    nearby, reason = evaluate_robot_proximity_alert(
        points, costs, lethal_cost_min=100
    )
    assert nearby is not None
    assert nearby.kind == "nearby"
    assert reason == "lethal_cost_near_robot"

    path_alert, reason = evaluate_path_cost_alert(
        points, costs, np.empty((0, 3)),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert path_alert is None
    assert reason == "real_path_unavailable"


def test_nearby_distance_uses_footprint_and_valid_release_hysteresis():
    points = np.asarray(((0.80, 0.29, 0.0),))
    alert, reason = evaluate_costmap_alert(
        points, np.asarray((100,)), _path(),
        high_cost_min=60, lethal_cost_min=100,
    )
    # Origin distance is > 0.6 m, footprint-edge distance is 0.5 m.
    assert alert.label == "COSTMAP ALERT: NEARBY"
    assert reason == "lethal_cost_near_robot"

    now = [0.0]
    gate = CostmapAlertGate(0.0, release_sec=0.4, clock=lambda: now[0])
    assert gate.update(alert) == alert
    now[0] = 0.3
    assert gate.update(None) == alert
    now[0] = 0.41
    assert gate.update(None) is None


def test_alert_history_is_distinct_expires_and_clears_on_goal_change():
    now = [10.0]
    gate = CostmapAlertHistoryGate(2.5, clock=lambda: now[0])
    alert = CostmapAlert(
        "LETHAL COST NEAR PATH", "lethal_path", "path_distance_m=0.1"
    )
    identity = ("a" * 64, 2, 14, "to_pose", 7)
    assert gate.update(
        alert, evaluation_status="active", goal_identity=identity
    ) is None

    gate.mark_drawn(alert)
    now[0] = 10.2
    history = gate.update(
        None, evaluation_status="unavailable", goal_identity=identity
    )
    assert history.current_status == "UNCONFIRMED"
    assert history.alert == alert
    now[0] = 10.4
    history = gate.update(
        None, evaluation_status="cleared", goal_identity=identity
    )
    assert history.current_status == "CLEARED"

    # A different Follower goal must not inherit the old event.
    assert gate.update(
        None, evaluation_status="unavailable",
        goal_identity=("a" * 64, 3, 15, "to_pose", 8),
    ) is None


def test_alert_history_expires_without_extending_live_danger():
    now = [0.0]
    gate = CostmapAlertHistoryGate(2.5, clock=lambda: now[0])
    alert = CostmapAlert("HIGH COST NEAR PATH", "high_path", "path_distance_m=0.2")
    identity = ("a" * 64, 2, 14, "to_pose", 7)
    gate.update(alert, evaluation_status="active", goal_identity=identity)
    gate.mark_drawn(alert)
    now[0] = 2.51
    assert gate.update(
        None, evaluation_status="unavailable", goal_identity=identity
    ) is None


def test_minimap_and_alert_keep_lower_navigation_path_visible():
    points = np.asarray(((0.5, -0.2, 0.0), (1.0, 0.3, 0.0), (2.0, 0.0, 0.0)))
    costs = np.asarray((-1, 70, 100))
    alert, _ = evaluate_costmap_alert(
        points, costs, _path(), high_cost_min=60, lethal_cost_min=100
    )
    minimap = CostmapMinimap(points, costs, _path(), 60, 100)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = render_frame(
        image, [((100, 420), (500, 300))], "ACTIVE",
        costmap_minimap=minimap, costmap_alert=alert,
        robot_view_enabled=True, robot_view_expanded=True,
    )
    assert cv2.countNonZero(cv2.cvtColor(frame[109:147, 10:380], cv2.COLOR_BGR2GRAY)) > 100
    assert cv2.countNonZero(cv2.cvtColor(frame[132:274, 488:630], cv2.COLOR_BGR2GRAY)) > 100
    assert cv2.countNonZero(frame[285:, :, 1]) > 20


def test_minimap_keeps_robot_left_on_image_left_and_cost_classes_distinct():
    # In base coordinates +y is robot-left.  The forward-up minimap must keep
    # that point left of center independently of robot yaw in the world.
    points = np.asarray((
        (0.5, 1.0, 0.0),
        (1.0, 0.5, 0.0),
        (1.0, -0.5, 0.0),
    ))
    minimap = CostmapMinimap(
        points, np.asarray((-1, 70, 100)), None, 60, 100
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_costmap_minimap(frame, minimap, size_px=142, range_m=3.0)

    assert tuple(frame[207, 539]) == (90, 80, 65)
    assert tuple(frame[197, 549]) == (20, 190, 230)
    assert tuple(frame[197, 568]) == (205, 45, 235)


def test_minimap_single_lethal_survives_many_unremarkable_cells():
    # Old stride sampling draws indices 0,2,4... and drops index 1.
    points = np.tile(np.array(((1.0, 0.0, 0.0),)), (3600, 1))
    points[1] = (1.0, 0.5, 0.0)
    costs = np.zeros(3600, dtype=np.int16)
    costs[1] = 100
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_costmap_minimap(
        frame, CostmapMinimap(points, costs, None, 60, 100),
        size_px=142, range_m=3.0,
    )
    assert tuple(frame[197, 549]) == (205, 45, 235)


def test_minimap_priority_keeps_each_sparse_cost_class():
    # 6000 visible cells, only three semantically significant.
    points = np.tile(np.array(((1.0, 0.0, 0.0),)), (6000, 1))
    targets = ((1, 0.5, 100), (2, -0.5, 80), (3, 1.0, -1))
    costs = np.zeros(6000, dtype=np.int16)
    for index, side, value in targets:
        points[index] = (1.0, side, 0.0)
        costs[index] = value
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_costmap_minimap(
        frame, CostmapMinimap(points, costs, None, 60, 100),
        size_px=142, range_m=3.0,
    )
    assert tuple(frame[197, 549]) == (205, 45, 235)
    assert tuple(frame[197, 568]) == (20, 190, 230)
    assert tuple(frame[197, 539]) == (90, 80, 65)


def test_minimap_budget_prefers_lethal_over_plentiful_high_cells():
    from ar_path_viewer.costmap_minimap import select_minimap_class_indices

    costs = np.full(6000, 80, dtype=np.int16)
    costs[1] = 100
    selected = select_minimap_class_indices(
        costs, high_cost_min=60, lethal_cost_min=100,
    )
    assert len(selected) == 2500
    assert len(set(selected)) == 2500
    assert 1 in selected
    assert np.count_nonzero(costs[selected] >= 100) == 1


def test_forward_costmap_caution_precedes_nearby_lethal_without_side_wall():
    points = np.asarray(((1.5, 0.05, 0.0), (1.3, 1.2, 0.0)))
    alert, reason = evaluate_forward_cost_alert(
        points, np.asarray((100, 100)),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert alert is not None
    assert alert.kind == "forward"
    assert "forward_cost_m=" in alert.detail
    assert reason == "costmap_cost_in_forward_corridor"

    alert, reason = evaluate_forward_cost_alert(
        points[1:], np.asarray((100,)),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert alert is None
    assert reason == "no_forward_costmap_evidence"

    alert, reason = evaluate_forward_cost_alert(
        points[:1], np.asarray((65,)),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert alert is not None and alert.kind == "forward"


def test_forward_caution_never_claims_person_or_live_danger():
    points = np.asarray(((1.2, 0.0, 0.0),))
    alert, _ = evaluate_forward_cost_alert(
        points, np.asarray((100,)),
        high_cost_min=60, lethal_cost_min=100,
    )
    assert "PERSON" not in alert.label
    assert alert.kind != "nearby"


def test_review_forward_caution_rejects_sparse_or_wide_inflation():
    from ar_path_viewer.costmap_alerts import (
        CostmapAlertSettings, evaluate_forward_cost_alert,
    )
    settings = CostmapAlertSettings(
        forward_max_m=1.5, forward_half_width_m=0.30,
        forward_min_cost=85, forward_min_cells=3,
        nearby_lethal_distance_m=0.30,
    )
    # A lone high-cost cell is not evidence for a full-screen warning.
    points = np.asarray(((1.0, 0.0, 0.0), (1.1, 0.0, 0.0)))
    alert, reason = evaluate_forward_cost_alert(
        points, np.asarray((100, 90)), high_cost_min=60,
        lethal_cost_min=100, settings=settings,
    )
    assert alert is None and reason == "no_forward_costmap_evidence"
    # Wide/weak/too-distant inflation must not trigger the review banner.
    rejected = np.asarray(((1.0, 0.45, 0.0), (1.0, 0.0, 0.0),
                           (1.6, 0.0, 0.0), (1.0, 0.0, 0.0)))
    alert, _ = evaluate_forward_cost_alert(
        rejected, np.asarray((100, 60, 100, 70)), high_cost_min=60,
        lethal_cost_min=100, settings=settings,
    )
    assert alert is None
    # Multiple strong cells in the actual forward corridor can still warn.
    points = np.asarray(((0.95, -0.05, 0.0), (1.0, 0.0, 0.0),
                         (1.05, 0.05, 0.0)))
    alert, reason = evaluate_forward_cost_alert(
        points, np.asarray((85, 100, 90)), high_cost_min=60,
        lethal_cost_min=100, settings=settings,
    )
    assert alert is not None and alert.kind == "forward"
    assert reason == "costmap_cost_in_forward_corridor"


def test_review_caution_requires_longer_confirmation_than_nearby():
    clock = [0.0]
    gate = CostmapAlertGate(
        0.85, clock=lambda: clock[0], confirm_by_kind={"forward": 1.25},
    )
    caution = CostmapAlert("FORWARD COSTMAP CAUTION", "forward", "")
    red = CostmapAlert("COSTMAP ALERT: NEARBY", "nearby", "")
    assert gate.update(caution) is None
    clock[0] = 0.9
    assert gate.update(caution) is None
    clock[0] = 1.25
    assert gate.update(caution) == caution
    gate.clear()
    clock[0] = 2.0
    assert gate.update(red) is None
    clock[0] = 2.85
    assert gate.update(red) == red
    # Invalid inputs must never be turned into live danger via the gate.
    gate.clear()
    assert gate.update(None) is None


def test_review_red_nearby_requires_small_footprint_gap():
    from ar_path_viewer.costmap_alerts import CostmapAlertSettings
    settings = CostmapAlertSettings(nearby_lethal_distance_m=0.30)
    distant, reason = evaluate_robot_proximity_alert(
        np.asarray(((0.85, 0.0, 0.0),)), np.asarray((100,)),
        lethal_cost_min=100, settings=settings,
    )
    assert distant is None and reason == "no_lethal_cost_near_robot"
    close, reason = evaluate_robot_proximity_alert(
        np.asarray(((0.55, 0.0, 0.0),)), np.asarray((100,)),
        lethal_cost_min=100, settings=settings,
    )
    assert close is not None and reason == "lethal_cost_near_robot"


def test_side_wall_lethal_is_not_front_collision_but_front_lethal_is():
    from ar_path_viewer.costmap_alerts import CostmapAlertSettings
    settings = CostmapAlertSettings(
        nearby_lethal_distance_m=0.60, forward_half_width_m=0.40,
    )
    # Reconstructed from the actual 20:49:50 Costmap (right wall).
    side, reason = evaluate_robot_proximity_alert(
        np.asarray(((0.36, -0.87, 0.0),)), np.asarray((100,)),
        lethal_cost_min=100, settings=settings,
    )
    assert side is None and reason == 'no_lethal_cost_near_robot'
    # Reconstructed from the actual 20:49:42 Costmap (front region).
    front, reason = evaluate_robot_proximity_alert(
        np.asarray(((0.75, -0.15, 0.0),)), np.asarray((100,)),
        lethal_cost_min=100, settings=settings,
    )
    assert front is not None and reason == 'lethal_cost_near_robot'
    assert 'cell_x_m=0.750' in front.detail
    assert 'cell_y_m=-0.150' in front.detail
    # A lethal cell intersecting the current front half-footprint remains red.
    overlap, _ = evaluate_robot_proximity_alert(
        np.asarray(((0.10, 0.29, 0.0),)), np.asarray((100,)),
        lethal_cost_min=100, settings=settings,
    )
    assert overlap is not None


@pytest.mark.parametrize('kind,limit', [('high_path', 2.0), ('nearby', 2.5)])
def test_minimum_hold_starts_at_first_output_not_last_detection(kind, limit):
    now = [10.0]
    gate = CostmapAlertHistoryGate(clock=lambda: now[0])
    identity = ('route', 1)
    first = CostmapAlert('alert', kind, 'initial')
    refreshed = CostmapAlert('alert', kind, 'refreshed')
    gate.update(first, evaluation_status='active', goal_identity=identity)
    now[0] = 11.0
    assert gate.update(None, evaluation_status='unconfirmed', goal_identity=identity) is None
    gate.update(first, evaluation_status='active', goal_identity=identity)
    gate.mark_drawn(first)
    now[0] = 11.0 + limit - 0.2
    gate.update(refreshed, evaluation_status='active', goal_identity=identity)
    gate.mark_drawn(refreshed)
    history = gate.update(None, evaluation_status='cleared', goal_identity=identity)
    assert history.current_status == 'CLEARED'
    assert history.age_sec == pytest.approx(limit - 0.2)
    now[0] = 11.0 + limit + 0.01
    assert gate.update(None, evaluation_status='cleared', goal_identity=identity) is None


def test_new_warning_kind_gets_its_own_hold_and_new_goal_clears():
    now = [1.0]
    gate = CostmapAlertHistoryGate(clock=lambda: now[0])
    identity = ('route', 1)
    caution = CostmapAlert('caution', 'high_path', '')
    danger = CostmapAlert('danger', 'nearby', '')
    gate.update(caution, evaluation_status='active', goal_identity=identity)
    gate.mark_drawn(caution)
    now[0] = 3.1
    gate.update(danger, evaluation_status='active', goal_identity=identity)
    gate.mark_drawn(danger)
    now[0] = 4.0
    history = gate.update(None, evaluation_status='unconfirmed', goal_identity=identity)
    assert history.alert == danger and history.current_status == 'UNCONFIRMED'
    assert gate.update(None, evaluation_status='unconfirmed', goal_identity=('route', 2)) is None
