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
    now[0] = 2.1  # higher priority notice hid initial OK
    assert gate.update(True) == "LOCALIZATION OK"
    gate.mark_drawn("MAP SWITCH COMPLETE")
    now[0] = 3.0
    gate.mark_drawn("LOCALIZATION OK")
    now[0] = 4.9
    assert gate.update(True) == "LOCALIZATION OK"
    gate.mark_drawn("LOCALIZATION OK")  # no extension
    now[0] = 5.0
    assert gate.update(True) is None
    assert gate.update(False) is None
    now[0] = 6.0
    assert gate.update(True) == "LOCALIZATION RECOVERED"
    now[0] = 7.0
    gate.mark_drawn("LOCALIZATION RECOVERED")
    now[0] = 9.9
    assert gate.update(True) == "LOCALIZATION RECOVERED"
    now[0] = 10.0
    assert gate.update(True) is None


def test_localization_notice_invalidates_on_loss_and_never_replays():
    gate = LocalizationStatusGate()
    assert gate.update(True, now=1.0) == "LOCALIZATION OK"
    gate.mark_drawn("LOCALIZATION OK", now=1.0)
    assert gate.update(False, now=1.1) is None
    gate.mark_drawn("LOCALIZATION OK", now=1.2)
    assert gate.update(True, now=2.0) == "LOCALIZATION RECOVERED"
    assert gate.update(True, now=10.0) is None
    assert gate.update(True, now=11.0) is None


def test_stop_requires_fresh_stationary_motion_and_rotation_is_not_stop():
    now = [1.0]
    gate = StopMotionGate(clock=lambda: now[0])
    assert not gate.update(0.0, 0.0)
    assert gate.candidate_since == 1.0
    now[0] = 1.25
    assert not gate.update(0.0, 0.0)
    now[0] = 1.51
    assert gate.update(0.0, 0.0)
    now[0] = 1.52
    assert not gate.update(0.0, 0.4)
    assert gate.candidate_since is None
    now[0] = 2.1
    assert not gate.is_stopped()  # stale evidence is fail-closed
    assert gate.candidate_since is None


def test_stop_card_does_not_depend_on_fresh_mission_progress():
    renderer = OperatorUiRenderer()
    frame = np.zeros((480, 640, 3), np.uint8)

    mission_drawn, stop_drawn = renderer.draw_mission(
        frame, None, StopDisplay(2.0, 7.5, False, "理由不明")
    )

    assert not mission_drawn
    assert stop_drawn
    assert np.count_nonzero(frame[349:397, 8:338]) > 500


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


def test_person_search_never_hides_confirmed_red_fault():
    renderer = OperatorUiRenderer()
    red = np.zeros((480, 640, 3), np.uint8)
    selected, _ = renderer.draw_status(
        red, ('LOCALIZATION LOST',), person_search=True
    )
    assert selected == 'LOCALIZATION LOST'

    amber = np.zeros_like(red)
    selected, _ = renderer.draw_status(
        amber, ('PATH STALE',), person_search=True
    )
    assert selected == 'PERSON SEARCH'

    blue = np.zeros_like(red)
    selected, _ = renderer.draw_status(
        blue, ('REPLANNING',), person_search=True
    )
    assert selected == 'PERSON SEARCH'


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


def test_stop_gap_without_polling_starts_a_new_episode():
    gate = StopMotionGate()
    for now in (1.0, 1.2, 1.4):
        assert not gate.update(0.0, 0.0, now=now)
    assert gate.update(0.0, 0.0, now=1.6)
    # No is_stopped() call while odometry is missing.
    assert not gate.update(0.0, 0.0, now=3.0)
    assert gate.candidate_since == 3.0
    assert gate.elapsed(now=3.0) is None
    assert not gate.update(0.0, 0.0, now=3.25)
    assert gate.update(0.0, 0.0, now=3.5)
    assert gate.elapsed(now=3.5) == 0.5


def test_stop_source_time_gaps_and_repeated_samples_fail_closed():
    gate = StopMotionGate()
    assert not gate.update(0.0, 0.0, now=1.0, source_stamp=10.0)
    assert not gate.update(0.0, 0.0, now=1.2, source_stamp=10.2)
    # Callback arrivals are close but the actual measurements are not.
    assert not gate.update(0.0, 0.0, now=1.3, source_stamp=11.0)
    assert gate.candidate_since == 1.3
    assert not gate.update(0.0, 0.0, now=1.4, source_stamp=11.0)
    assert gate.candidate_since is None
    assert not gate.update(0.0, 0.0, now=1.5, source_stamp=11.1)
    assert gate.candidate_since == 1.5


def test_original_banner_details_and_reserved_rectangles(monkeypatch):
    from ar_path_viewer import operator_ui

    labels = []

    def capture(card, rect, japanese, english, color, size):
        labels.append((card.shape[0], rect, japanese, english, size))

    monkeypatch.setattr(operator_ui, "draw_localized_label", capture)
    renderer = OperatorUiRenderer()
    assert set(operator_ui.STATUS_DETAILS) == set(STATUSES)
    assert (86, (65, 44, 381, 65), "到着・開扉を待っています",
            "CHECK STATUS", 16) in labels
    assert (86, (65, 44, 381, 65), "新しい地図への切替待ち",
            "CHECK STATUS", 16) in labels

    frame = np.zeros((480, 640, 3), np.uint8)
    before = len(labels)
    key, rect = renderer.draw_status(frame, ("ELEVATOR WAIT",))
    assert key == "ELEVATOR WAIT"
    assert rect == operator_ui.STATUS_LARGE_RECT
    assert np.any(frame[118:155, 26:63] == 255)
    assert len(labels) == before  # no text generation per frame

    frame.fill(0)
    key, rect = renderer.draw_status(
        frame, ("MAP SWITCHING",),
        reserved=(operator_ui.STATUS_LARGE_RECT,),
    )
    assert key == "MAP SWITCHING"
    assert rect == operator_ui.STATUS_COMPACT_RECT
    assert not np.any(frame[104:190, 10:400])
    frame.fill(0)
    key, rect = renderer.draw_status(
        frame, ("MAP SWITCHING",),
        reserved=(operator_ui.STATUS_LARGE_RECT,
                  operator_ui.STATUS_COMPACT_RECT),
    )
    assert key == "MAP SWITCHING" and rect is None
    assert not np.any(frame)



def test_mission_labels_plan_remaining_length_not_waypoint_distance(monkeypatch):
    renderer = OperatorUiRenderer()
    labels = []
    original = renderer._put

    def capture(card, text, *args, **kwargs):
        labels.append(text)
        return original(card, text, *args, **kwargs)

    monkeypatch.setattr(renderer, '_put', capture)
    frame = np.zeros((480, 640, 3), np.uint8)
    renderer.draw_mission(frame, MissionDisplay(
        passed=3, total=10, next_number=4, next_distance_m=1.25))
    assert 'NEXT WP #4  |  PLAN LEFT 1.25 m' in labels
    labels.clear()
    renderer.draw_mission(frame, MissionDisplay(
        passed=3, total=10, next_number=4))
    assert 'NEXT WP #4  |  PLAN LEFT -- m' in labels
    labels.clear()
    renderer.draw_mission(frame, MissionDisplay(passed=10, total=10, finished=True))
    assert 'ROUTE COMPLETE' in labels
    assert not any('PLAN LEFT' in label for label in labels)
