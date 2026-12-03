"""Actual elevator contract plus endpoint-generation handoff barriers."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ar_path_viewer.elevator_observation import (
    ElevatorObservation, elevator_source_gid, message_timing,
    single_elevator_source,
)
from ar_path_viewer.rendering import render_frame


GID_A = b'endpoint-a'
GID_B = b'endpoint-b'


def state(**changes):
    session = changes.pop('session_id', 'a' * 32)
    base = dict(
        stamp_ros=100., state_sequence=1, session_id=session,
        waypoint_cycle_id='b' * 32, waypoint_cycle_result='',
        finished=False, shutdown_requested=False,
        auto_start_on_closed=False, waypoint_cycle_armed=True,
        enabled=False, auto_start_consumed=False, phase='WAIT_START',
        safety=dict(session_id=session, stop_latched=False,
                    cancel_in_progress=False, operator_handoff=False),
    )
    base.update(changes)
    return base


def observe(gate, payload, now_ros, *, gid=GID_A, source_ns=1_000,
            received_ns=None, wall_ns=None):
    received_ns = source_ns + 10 if received_ns is None else received_ns
    wall_ns = received_ns + 10 if wall_ns is None else wall_ns
    gate.observe(json.dumps(payload) if isinstance(payload, dict) else payload,
                 now_ros, gid, source_ns, received_ns, wall_ns)


def confirm(gate, first, now_ros=100., *, gid=GID_A, source_ns=1_000):
    first = dict(first)
    observe(gate, first, now_ros, gid=gid, source_ns=source_ns)
    second = dict(first)
    second['state_sequence'] = first['state_sequence'] + 1
    second['stamp_ros'] = first['stamp_ros'] + 1.
    observe(gate, second, now_ros + 1., gid=gid, source_ns=source_ns + 100)
    return second


@pytest.mark.parametrize('phase', [
    'WAIT_START', 'WAIT_INITIAL_OPEN', 'WAIT_ARRIVAL', 'WAIT_SKIP_CLOSE',
    'WAIT_SKIP_OPEN', 'BANK_WAIT_OPEN',
])
def test_wait_requires_two_consecutive_samples(phase):
    gate = ElevatorObservation()
    first = state(phase=phase)
    observe(gate, first, 100.)
    assert gate.snapshot(100.) is None
    confirm(gate, first)
    assert gate.snapshot(101.) == 'ELEVATOR WAIT'


@pytest.mark.parametrize('phase', [
    'BANK_APPROACH', 'BANK_YIELDING', 'ENTERING', 'WAIT_BOARD_STOP',
    'WAIT_CLOSE', 'WAIT_LIFT_START', 'WAIT_LIFT_STOP', 'WAIT_DESTINATION',
    'WAIT_REOPEN', 'EXITING', 'WAIT_EXIT_STOP', 'ARRIVAL_HOLD',
    'ARRIVAL_MAP_SWITCH', 'SWITCHING_MAP',
])
def test_active_requires_two_consecutive_samples(phase):
    gate = ElevatorObservation()
    first = state(phase=phase, waypoint_cycle_armed=False,
                  enabled=True, auto_start_consumed=True)
    confirm(gate, first)
    assert gate.snapshot(101.) == 'ELEVATOR ACTIVE'


@pytest.mark.parametrize(('phase', 'expected'), [
    ('WAIT_START', 'エレベーター前待機中'),
    ('WAIT_CLOSE', 'エレベーター内待機中'),
    ('ARRIVAL_MAP_SWITCH', 'マップ切り替え中'),
    ('ENTERING', None),
])
def test_stop_reason_uses_only_explicit_fresh_phase(phase, expected):
    clock = [0.]
    gate = ElevatorObservation(clock=lambda: clock[0])
    confirm(gate, state(
        phase=phase,
        waypoint_cycle_armed=phase == 'WAIT_START',
        enabled=phase != 'WAIT_START',
        auto_start_consumed=phase != 'WAIT_START',
    ))
    assert gate.stop_reason(101.) == expected
    clock[0] = 3.1
    assert gate.stop_reason(104.1) is None


@pytest.mark.parametrize('changes', [
    dict(waypoint_cycle_id=None), dict(waypoint_cycle_armed=False),
    dict(finished=True), dict(shutdown_requested=True),
    dict(auto_start_on_closed=True), dict(waypoint_cycle_result='NG_TEST'),
    dict(waypoint_cycle_result='GOAL_REACHED'), dict(phase='UNKNOWN'),
    dict(phase='FINISHED'), dict(phase='STOP_LATCHED'), dict(phase=[]),
    dict(state_sequence=True), dict(safety=None),
])
def test_idle_terminal_fault_or_unknown_never_displays(changes):
    gate = ElevatorObservation()
    confirm(gate, state(**changes))
    assert gate.snapshot(101.) is None


@pytest.mark.parametrize('flag', [
    'stop_latched', 'cancel_in_progress', 'operator_handoff',
])
def test_safety_state_clears_and_requires_reconfirmation(flag):
    gate = ElevatorObservation()
    last = confirm(gate, state())
    assert gate.snapshot(101.) == 'ELEVATOR WAIT'
    bad = state(stamp_ros=102., state_sequence=3)
    bad['safety'][flag] = True
    observe(gate, bad, 102., source_ns=1_200)
    assert gate.snapshot(102.) is None
    good = state(stamp_ros=103., state_sequence=4)
    observe(gate, good, 103., source_ns=1_300)
    assert gate.snapshot(103.) is None
    good2 = state(stamp_ros=104., state_sequence=5)
    observe(gate, good2, 104., source_ns=1_400)
    assert gate.snapshot(104.) == 'ELEVATOR WAIT'


def test_endpoint_handoff_discards_multiple_queued_old_messages():
    gate = ElevatorObservation()
    confirm(gate, state())
    assert gate.snapshot(101.) == 'ELEVATOR WAIT'
    # B is now the sole graph endpoint.  These A samples were received before
    # the handoff was observed and must not count toward B's confirmation.
    old1 = state(stamp_ros=102., state_sequence=3, phase='ENTERING')
    observe(gate, old1, 102., gid=GID_B, source_ns=1_200,
            received_ns=1_210, wall_ns=2_000)
    old2 = state(stamp_ros=103., state_sequence=4, phase='ENTERING')
    observe(gate, old2, 103., gid=GID_B, source_ns=1_300,
            received_ns=1_310, wall_ns=2_100)
    assert gate.snapshot(103.) is None
    # Only two post-barrier, same-session, consecutive B samples authorize UI.
    new1 = state(stamp_ros=104., state_sequence=1, session_id='c' * 32,
                 phase='ENTERING')
    observe(gate, new1, 104., gid=GID_B, source_ns=2_200,
            received_ns=2_210, wall_ns=2_220)
    assert gate.snapshot(104.) is None
    new2 = state(stamp_ros=105., state_sequence=2, session_id='c' * 32,
                 phase='ENTERING')
    observe(gate, new2, 105., gid=GID_B, source_ns=2_300,
            received_ns=2_310, wall_ns=2_320)
    assert gate.snapshot(105.) == 'ELEVATOR ACTIVE'


def test_endpoint_handoff_retires_old_session_even_for_late_dds_delivery():
    gate = ElevatorObservation()
    confirm(gate, state())
    assert gate.snapshot(101.) == 'ELEVATOR WAIT'
    # The old writer's queued samples may be delivered after graph handoff.
    # Their receive timestamps are therefore not sufficient attribution.
    for offset, sequence in enumerate((3, 4, 5)):
        late_old = state(
            stamp_ros=100. + sequence, state_sequence=sequence,
            phase='ENTERING',
        )
        observe(
            gate, late_old, 100. + sequence, gid=GID_B,
            # All samples were written before the first handoff callback, but
            # the later queued samples acquire post-barrier receive times.
            source_ns=1_500 + offset * 100,
            received_ns=2_100 + offset * 100,
            wall_ns=2_200 + offset * 100,
        )
    assert gate.snapshot(105.) is None
    # A new session from B still needs two consecutive fresh samples.
    fresh = state(
        stamp_ros=106., state_sequence=1, session_id='c' * 32,
        phase='ENTERING',
    )
    observe(gate, fresh, 106., gid=GID_B, source_ns=3_000)
    assert gate.snapshot(106.) is None
    observe(
        gate,
        state(
            stamp_ros=107., state_sequence=2, session_id='c' * 32,
            phase='ENTERING',
        ),
        107., gid=GID_B, source_ns=3_100,
    )
    assert gate.snapshot(107.) == 'ELEVATOR ACTIVE'


def test_ambiguous_graph_does_not_erase_the_endpoint_handoff_barrier():
    gate = ElevatorObservation()
    confirm(gate, state())
    gate.invalidate_source()  # no publisher or multiple publishers
    assert gate.snapshot(101.) is None
    # When the graph settles on B, queued A data remains ineligible.
    for sequence, source_ns, received_ns, wall_ns in (
            (3, 1_500, 2_100, 2_200),
            (4, 1_600, 2_300, 2_400)):
        observe(
            gate, state(
                stamp_ros=100. + sequence, state_sequence=sequence,
                phase='ENTERING',
            ),
            100. + sequence, gid=GID_B, source_ns=source_ns,
            received_ns=received_ns, wall_ns=wall_ns,
        )
    assert gate.snapshot(104.) is None


def test_order_gap_replay_and_stale_samples_do_not_confirm_or_extend():
    clock = [0.]
    gate = ElevatorObservation(clock=lambda: clock[0])
    observe(gate, state(), 100.)
    observe(gate, state(stamp_ros=102., state_sequence=3), 102., source_ns=1_200)
    assert gate.snapshot(102.) is None
    observe(gate, state(stamp_ros=103., state_sequence=4), 103., source_ns=1_300)
    assert gate.snapshot(103.) == 'ELEVATOR WAIT'
    clock[0] = 2.
    observe(gate, state(stamp_ros=102., state_sequence=3), 103., source_ns=1_250)
    clock[0] = 3.1
    assert gate.snapshot(106.1) is None


def test_bad_json_ambiguous_graph_and_bad_message_timing_fail_closed():
    gate = ElevatorObservation()
    confirm(gate, state())
    gate.invalidate_source()
    assert gate.snapshot(101.) is None
    observe(gate, 'bad', 102., gid=GID_A, source_ns=1_200)
    assert gate.snapshot(102.) is None
    gate.observe(json.dumps(state()), 102., GID_A, 2_000, 1_900, 2_100)
    assert gate.snapshot(102.) is None
    assert message_timing(None) is None
    assert message_timing({'source_timestamp': 2, 'received_timestamp': 1}) is None


def test_source_is_expected_unique_onboard_node_and_gid():
    expected = SimpleNamespace(
        node_name='elevator_entry_map_diff', node_namespace='/',
        topic_type='std_msgs/msg/String', endpoint_gid=bytearray(GID_A),
    )
    assert single_elevator_source([expected])
    assert elevator_source_gid([expected]) == GID_A
    assert elevator_source_gid([]) is None
    assert elevator_source_gid([expected, expected]) is None
    assert elevator_source_gid([SimpleNamespace(node_name='other')]) is None


def test_render_uses_existing_banners_and_fault_priority():
    frame = np.zeros((480, 640, 3), np.uint8)
    drawn = []
    for key in ('ELEVATOR WAIT', 'ELEVATOR ACTIVE'):
        render_frame(frame, (), 'FRAME SYNC WAIT', operator_statuses=(key,),
                     operator_status_drawn=drawn.append)
        assert drawn.pop() == key
        render_frame(frame, (), 'ACTIVE',
                     operator_statuses=(key, 'ELEVATOR FAULT'),
                     operator_status_drawn=drawn.append)
        assert drawn.pop() == 'ELEVATOR FAULT'
        render_frame(frame, (), 'MAPPING READY', operator_statuses=(key,),
                     operation_mode='manual_mapping',
                     operator_status_drawn=drawn.append)
        assert not drawn


def test_viewer_callback_uses_message_timing_and_two_sample_gate():
    pytest.importorskip('rclpy')
    from ar_path_viewer.viewer_node import ArPathViewerNode

    gate = ElevatorObservation()
    endpoint = SimpleNamespace(
        node_name='elevator_entry_map_diff', node_namespace='/',
        topic_type='std_msgs/msg/String', endpoint_gid=bytearray(GID_A),
    )
    wall = time.time_ns()
    viewer = SimpleNamespace(
        _elevator_observation=gate, _ros_now_sec=lambda: 100.,
        _operation_mode='autonomous', _route_completion=None,
        _map_transition_pending=False,
        get_publishers_info_by_topic=lambda topic: [endpoint],
    )
    first = SimpleNamespace(data=json.dumps(state()))
    ArPathViewerNode._on_elevator_observation(
        viewer, first,
        {'source_timestamp': wall - 30, 'received_timestamp': wall - 20},
    )
    assert ArPathViewerNode._elevator_status_for_frame(viewer) == ()
    viewer._ros_now_sec = lambda: 101.
    second = SimpleNamespace(data=json.dumps(
        state(stamp_ros=101., state_sequence=2)))
    now = time.time_ns()
    ArPathViewerNode._on_elevator_observation(
        viewer, second,
        {'source_timestamp': now - 30, 'received_timestamp': now - 20},
    )
    assert ArPathViewerNode._elevator_status_for_frame(viewer) == ('ELEVATOR WAIT',)
    viewer._operation_mode = 'manual_mapping'
    assert ArPathViewerNode._elevator_status_for_frame(viewer) == ()


def test_production_elevator_callback_requires_jazzy_message_info():
    """Keep rclpy on the two-argument callback registration path."""
    import inspect
    from ar_path_viewer.viewer_node import ArPathViewerNode

    callback = ArPathViewerNode._on_elevator_observation.__get__(
        SimpleNamespace(), SimpleNamespace,
    )
    with pytest.raises(TypeError):
        inspect.signature(callback).bind(SimpleNamespace())
    inspect.signature(callback).bind(SimpleNamespace(), {})


def test_jazzy_dds_handoff_rejects_old_writer_queue_then_confirms_new_writer():
    """Exercise the production callback with real local DDS delivery."""
    rclpy = pytest.importorskip('rclpy')
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
    )
    from std_msgs.msg import String
    from ar_path_viewer.elevator_observation import TOPIC
    from ar_path_viewer.viewer_node import ArPathViewerNode

    context = Context()
    rclpy.init(context=context)
    receiver = old_source = new_source = executor = None
    try:
        receiver = Node('elevator_generation_audit', context=context,
                        enable_rosout=False)
        old_source = Node('elevator_entry_map_diff', context=context,
                          enable_rosout=False)
        qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        old_pub = old_source.create_publisher(String, TOPIC, qos)
        gate = ElevatorObservation()
        now_ros = lambda: receiver.get_clock().now().nanoseconds / 1e9
        model = SimpleNamespace(
            _elevator_observation=gate, _ros_now_sec=now_ros,
            get_publishers_info_by_topic=receiver.get_publishers_info_by_topic,
        )
        sub = receiver.create_subscription(
            String, TOPIC,
            lambda msg, info: ArPathViewerNode._on_elevator_observation(
                model, msg, info),
            qos,
        )
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(receiver)
        deadline = time.monotonic() + 3.
        while old_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            time.sleep(.01)
        assert old_pub.get_subscription_count() == 1
        old = state(stamp_ros=now_ros(), phase='WAIT_START')
        old_pub.publish(String(data=json.dumps(old)))
        time.sleep(.05)  # leave A's sample unread in DDS
        old_source.destroy_node()
        old_source = None
        new_source = Node('elevator_entry_map_diff', context=context,
                          enable_rosout=False)
        new_pub = new_source.create_publisher(String, TOPIC, qos)
        deadline = time.monotonic() + 3.
        while time.monotonic() < deadline:
            endpoints = receiver.get_publishers_info_by_topic(TOPIC)
            if len(endpoints) == 1 and new_pub.get_subscription_count() == 1:
                break
            time.sleep(.01)
        assert len(endpoints) == 1
        executor.spin_once(timeout_sec=1.)
        assert gate.snapshot(now_ros()) is None

        session = 'c' * 32
        for sequence in (1, 2):
            current = state(
                stamp_ros=now_ros(), state_sequence=sequence,
                session_id=session, phase='ENTERING',
            )
            new_pub.publish(String(data=json.dumps(current)))
            executor.spin_once(timeout_sec=1.)
            if sequence == 1:
                assert gate.snapshot(now_ros()) is None
        assert gate.snapshot(now_ros()) == 'ELEVATOR ACTIVE'
        receiver.destroy_subscription(sub)
    finally:
        if executor is not None:
            executor.shutdown()
        if receiver is not None:
            receiver.destroy_node()
        if old_source is not None:
            old_source.destroy_node()
        if new_source is not None:
            new_source.destroy_node()
        if context.ok():
            rclpy.shutdown(context=context)
