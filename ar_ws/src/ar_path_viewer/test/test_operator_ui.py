import numpy as np

from ar_path_viewer.costmap_minimap import CostmapMinimap, draw_costmap_minimap
from ar_path_viewer.operator_ui import (
    MissionDisplay,
    LocalizationStatusGate,
    OperatorUiRenderer,
    ReplanningDisplayGate,
    STATUSES,
    StopDisplay,
    StopMotionGate,
    select_status,
)


def test_status_catalog_is_exact_requested_set_and_priority_is_safe():
    assert len(STATUSES) == 23
    assert "PERSON SEARCH FAULT" not in STATUSES
    assert STATUSES["PLANNER FAILED"].level == "red"
    assert STATUSES["REPLANNING"].level == "blue"
    assert select_status(("NO PATH", "PLANNER FAILED")) == "PLANNER FAILED"


def test_replanning_requires_one_second_and_clears_on_success():
    now = [10.0]
    gate = ReplanningDisplayGate(1.0, clock=lambda: now[0])
    assert not gate.update(True)
    now[0] = 10.99
    assert not gate.update(True)
    now[0] = 11.0
    assert gate.update(True)
    assert not gate.update(False)


def test_localization_initial_ok_and_recovery_have_bounded_durations():
    now = [0.0]
    gate = LocalizationStatusGate(clock=lambda: now[0])
    assert gate.update(True) == "LOCALIZATION OK"
    now[0] = 2.1
    assert gate.update(True) is None
    assert gate.update(False) is None
    now[0] = 3.0
    assert gate.update(True) == "LOCALIZATION RECOVERED"
    now[0] = 6.1
    assert gate.update(True) is None


def test_stop_requires_fresh_stationary_motion_and_rotation_is_not_stop():
    now = [1.0]
    gate = StopMotionGate(clock=lambda: now[0])
    assert not gate.update(0.0, 0.0)
    now[0] = 1.51
    assert gate.update(0.0, 0.0)
    now[0] = 1.52
    assert not gate.update(0.0, 0.4)
    now[0] = 2.1
    assert not gate.is_stopped()  # stale evidence is fail-closed


def test_mission_and_person_cards_use_cached_display_only_pixels():
    renderer = OperatorUiRenderer()
    frame = np.zeros((480, 640, 3), np.uint8)
    mission = MissionDisplay(
        passed=3, total=10, next_number=4, next_distance_m=1.25,
        odom_distance_m=7.5, elapsed_sec=83.0,
    )
    mission_drawn, stop_drawn = renderer.draw_mission(
        frame, mission, StopDisplay(2.0, 7.5, False, "理由不明")
    )
    assert mission_drawn and stop_drawn
    assert np.count_nonzero(frame[400:478, 8:338]) > 1000
    assert np.count_nonzero(frame[349:397, 8:338]) > 500

    person_frame = np.zeros_like(frame)
    selected, rect = renderer.draw_status(
        person_frame, ("NO PATH", "PERSON SEARCH"), person_search=True
    )
    assert selected == "PERSON SEARCH"
    assert rect is not None
    assert np.count_nonzero(person_frame) > 500


def test_360_robot_view_maps_front_back_left_right_and_cost_classes():
    frame = np.zeros((480, 640, 3), np.uint8)
    points = np.asarray((
        (1.0, 0.0, 0.0),    # front, high
        (-1.0, 0.0, 0.0),   # rear, lethal
        (0.0, 1.0, 0.0),    # left, unknown
        (0.0, -1.0, 0.0),   # right, high
    ))
    costs = np.asarray((70, 100, -1, 70), np.int16)
    draw_costmap_minimap(
        frame,
        CostmapMinimap(points, costs, None, 60, 100),
        size_px=142,
        range_m=3.0,
    )
    left, top, side = 488, 139, 118
    center = (side - 1) / 2.0
    scale = (side - 1) / 6.0
    offset_x, offset_y = (143 - side) // 2, 19
    cx = left + offset_x + int(np.rint(center))
    cy = top + offset_y + int(np.rint(center))
    assert tuple(frame[top + offset_y + int(np.rint(center - scale)), cx]) == (20, 190, 230)
    assert tuple(frame[top + offset_y + int(np.rint(center + scale)), cx]) == (205, 45, 235)
    assert tuple(frame[cy, left + offset_x + int(np.rint(center - scale))]) == (90, 80, 65)
    assert tuple(frame[cy, left + offset_x + int(np.rint(center + scale))]) == (20, 190, 230)
