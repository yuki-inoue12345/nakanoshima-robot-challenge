"""Regression for actual Renya log strings and fail-closed notices."""
import numpy as np

from ar_path_viewer.handoff_notice import HandoffNoticeGate
from ar_path_viewer.rendering import render_frame


NODE = 'koko_waypoint_follower'
MAP_READY = 'Map atc4 ready; restarting at waypoint 1'
FLOOR_READY = 'Elevator destination map ready; starting arrival waypoints'


def emit(gate, text, stamp=100., now=None, level=20, node=NODE):
    gate.observe(node, text, level, stamp, stamp if now is None else now, NODE)


def test_explicit_map_completion_hold_starts_at_first_draw():
    now = [0.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    emit(gate, MAP_READY)
    token = gate.snapshot()
    assert token[1] == 'MAP SWITCH COMPLETE'
    now[0] = 4.
    gate.mark_drawn(token, 'NO PATH')
    assert gate.snapshot() == token
    gate.mark_drawn(token, token[1])
    now[0] = 5.9
    emit(gate, MAP_READY)  # duplicate must not extend
    gate.mark_drawn(token, token[1])
    assert gate.snapshot() == token
    now[0] = 6.
    assert gate.snapshot() is None


def test_map_target_mismatch_and_new_task_clear_old_notice():
    gate = HandoffNoticeGate()
    emit(gate, 'Stopped at map boundary; switching to atc6')
    emit(gate, MAP_READY, 101.)
    assert gate.snapshot() is None
    emit(gate, 'Map atc6 ready; restarting at waypoint 1', 102.)
    assert gate.snapshot()[1] == 'MAP SWITCH COMPLETE'
    emit(gate, '[WP:3] waiting for elevator cycle', 103.)
    assert gate.snapshot() is None
    emit(gate, MAP_READY, 102.)  # reordered old completion
    assert gate.snapshot() is None


def test_floor_completion_is_not_same_map_exit_or_raw_json():
    now = [0.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    emit(gate, 'Elevator exit completed; continuing waypoints')
    emit(gate, '{"phase":"FINISHED","map_switched":true}')
    assert gate.snapshot() is None
    emit(gate, FLOOR_READY)
    first = gate.snapshot()
    assert first[1] == 'MAP SWITCH COMPLETE'
    gate.mark_drawn(first, first[1])
    now[0] = 2.
    assert gate.snapshot()[1] == 'ELEVATOR COMPLETE'


def test_wrong_node_stale_future_and_wrong_level_are_rejected():
    gate = HandoffNoticeGate()
    emit(gate, MAP_READY, node='other')
    emit(gate, MAP_READY, now=102.)
    emit(gate, MAP_READY, now=99.)
    emit(gate, MAP_READY, level=30)
    assert gate.snapshot() is None
    emit(gate, MAP_READY)
    assert gate.snapshot()[1] == 'MAP SWITCH COMPLETE'


def test_explicit_faults_not_missing_stream():
    gate = HandoffNoticeGate()
    emit(gate, 'Elevator state stream stopped; no next waypoint will be sent', level=40)
    assert gate.snapshot() is None
    emit(gate, 'Elevator cycle failed: NG_TEST; no next waypoint will be sent', 101., level=40)
    assert gate.snapshot()[1] == 'ELEVATOR FAULT'
    emit(gate, 'Map switch failed: timeout. Navigation is held stopped; '
         'check the map/localization and restart waypoint following.', 102., level=40)
    assert gate.snapshot()[1] == 'MAP SWITCH FAILED'


def test_pending_expires_and_old_draw_cannot_ack_new_notice():
    now = [0.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    emit(gate, MAP_READY)
    old = gate.snapshot()
    emit(gate, FLOOR_READY, 101.)
    now[0] = 4.
    gate.mark_drawn(old, old[1])
    now[0] = 8.
    assert gate.snapshot() is None


def test_render_reports_actual_selected_banner_and_manual_mode_omits_it():
    image = np.zeros((480, 640, 3), np.uint8)
    drawn = []
    render_frame(image, (), 'ACTIVE', operator_statuses=['MAP SWITCH COMPLETE'],
                 operator_status_drawn=drawn.append)
    assert drawn == ['MAP SWITCH COMPLETE']
    drawn.clear()
    render_frame(image, (), 'ACTIVE', operator_statuses=['MAP SWITCH COMPLETE', 'LOCALIZATION LOST'],
                 operator_status_drawn=drawn.append)
    assert drawn == ['LOCALIZATION LOST']
    drawn.clear()
    render_frame(image, (), 'MAPPING READY', operator_statuses=['MAP SWITCH COMPLETE'],
                 operation_mode='manual_mapping', operator_status_drawn=drawn.append)
    assert not drawn


def test_committed_fault_evidence_is_bound_and_waits_for_normal_banner():
    now = [0.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    context = ('a' * 64, 24, 7, 11, 12)
    fault = 'Elevator cycle failed: NG_SAFETY_STOP; no next waypoint will be sent'
    gate.observe(NODE, '[WP:12] waiting for elevator cycle', 20, 100., 100., NODE,
                 context, 99.9)
    gate.observe(NODE, fault, 40, 101., 101., NODE, context, 100.9)
    token = gate.snapshot()
    assert token[1] == 'ELEVATOR FAULT'
    assert gate.failure_snapshot(context) is None
    gate.mark_drawn(token, token[1])
    now[0] = 1.99
    assert gate.failure_snapshot(context) is None
    now[0] = 2.0
    assert gate.snapshot() is None
    assert gate.failure_snapshot(context) == (101., 'ELEVATOR FAULT', context)
    assert gate.failure_snapshot((*context[:2], 8, 11, 12)) is None
    assert gate.failure_snapshot(context) is None


def test_unbound_or_wrong_waypoint_handoff_cannot_trigger_large_warning():
    now = [0.]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    context = ('a' * 64, 24, 7, 11, 12)
    gate.observe(NODE, '[WP:13] waiting for elevator cycle', 20, 100., 100., NODE,
                 context, 99.9)
    gate.observe(NODE, 'Elevator refused: unsafe; no next waypoint will be sent',
                 40, 101., 101., NODE, context, 100.9)
    token = gate.snapshot()
    gate.mark_drawn(token, token[1])
    now[0] = 2.0
    assert gate.snapshot() is None
    assert gate.failure_snapshot(context) is None



def test_queued_elevator_completion_cannot_revive_after_gui_outage():
    now = [0.0]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    emit(gate, FLOOR_READY)
    first = gate.snapshot()
    gate.mark_drawn(first, first[1])
    now[0] = 20.0
    assert gate.snapshot() is None
    assert gate.snapshot() is None


def test_queued_elevator_completion_keeps_two_second_normal_hold():
    now = [0.0]
    gate = HandoffNoticeGate(clock=lambda: now[0])
    emit(gate, FLOOR_READY)
    first = gate.snapshot()
    gate.mark_drawn(first, first[1])
    now[0] = 2.0
    second = gate.snapshot()
    assert second[1] == 'ELEVATOR COMPLETE'
    gate.mark_drawn(second, second[1])
    now[0] = 3.99
    assert gate.snapshot() == second
    now[0] = 4.0
    assert gate.snapshot() is None
