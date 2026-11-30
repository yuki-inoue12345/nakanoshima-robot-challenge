"""Regression for exact route admission and bounded crosswalk display."""
from dataclasses import replace

import numpy as np
import pytest

from ar_path_viewer.crosswalk_wait import CROSSWALKS, CrosswalkWaitGate
from ar_path_viewer.rendering import render_frame
from ar_path_viewer.waypoint_progress import WaypointGoalView


NODE = 'koko_waypoint_follower'
ROUTE = next(iter(CROSSWALKS))
VIEW = WaypointGoalView(ROUTE, 16, 17, 'to_pose', 3, 100., 1, 125)


def emit(gate, text='[WP:17] waiting for 10.0 seconds', view=VIEW,
         stamp=100., now=100., name=NODE, level=20, pending=False):
    gate.observe(name, text, level, stamp, now, NODE, view, 2.5, pending)


def active(gate, view=VIEW, now=100., hold='STOPPED', stopped=True, pending=False):
    return gate.active(view, hold, stopped, now, 2.5, pending)


@pytest.mark.parametrize('route,count,number', [
    (route, count, number)
    for route, (count, numbers) in CROSSWALKS.items() for number in sorted(numbers)
])
def test_confirmed_crosswalks(route, count, number):
    view = replace(VIEW, route_sha256=route, next_number=number,
                   next_index=number - 1, waypoint_count=count)
    gate = CrosswalkWaitGate()
    emit(gate, f'[WP:{number}] waiting for 10.0 seconds', view)
    assert active(gate, view)


@pytest.mark.parametrize('kwargs', [
    {'view': replace(VIEW, route_sha256='a' * 64)},
    {'view': replace(VIEW, waypoint_count=126)},
    {'view': replace(VIEW, next_number=18), 'text': '[WP:18] waiting for 10.0 seconds'},
    {'text': '[WP:71] waiting for 10.0 seconds'},
    {'text': '[WP:17] waiting for Camera arrival ACK'},
    {'text': '[WP:17] waiting for 0.0 seconds'},
    {'name': 'unrelated'}, {'level': 30}, {'pending': True},
    {'stamp': 98.}, {'stamp': 101.}, {'view': None},
    {'view': replace(VIEW, stamp_sec=97.)},
])
def test_wrong_or_missing_evidence_never_displays(kwargs):
    gate = CrosswalkWaitGate()
    emit(gate, **kwargs)
    assert not active(gate)


def test_wait_requires_hold_and_fresh_stationary_odom():
    gate = CrosswalkWaitGate()
    assert not active(gate)
    emit(gate)
    assert not active(gate, hold=None)
    assert not active(gate, hold='UPDATING ROUTE')
    assert not active(gate, stopped=False)
    assert not active(gate, view=replace(VIEW, stamp_sec=99.9))
    assert active(gate)
    assert not active(gate, stopped=False)
    assert not active(gate)


def test_duplicate_wait_cannot_extend_deadline():
    clock = [0.]
    gate = CrosswalkWaitGate(clock=lambda: clock[0])
    emit(gate)
    clock[0] = 9.
    view = replace(VIEW, stamp_sec=109.)
    emit(gate, view=view, stamp=109., now=109.)
    assert active(gate, view, now=109.)
    clock[0] = 10.
    assert not active(gate, replace(view, stamp_sec=110.), now=110.)
    emit(gate, view=replace(view, stamp_sec=111.), stamp=111., now=111.)
    assert not active(gate, replace(view, stamp_sec=111.), now=111.)


@pytest.mark.parametrize('kwargs', [
    {'view': replace(VIEW, goal_generation=4)},
    {'view': replace(VIEW, next_number=71)},
    {'view': replace(VIEW, route_sha256='b' * 64)},
    {'now': 103.}, {'pending': True}, {'hold': 'PAUSED'}, {'view': None},
])
def test_display_clears_without_resurrection(kwargs):
    gate = CrosswalkWaitGate()
    emit(gate)
    assert active(gate)
    assert not active(gate, **kwargs)
    assert not active(gate)


def test_new_goal_and_map_boundary_clear_old_wait():
    gate = CrosswalkWaitGate()
    emit(gate)
    assert active(gate)
    emit(gate, '[WP:18] 18/125 goal=(1, 2, 0 rad), section_end=WP:18, poses=1',
         stamp=101., now=101.)
    emit(gate)  # old log cannot resurrect
    assert not active(gate)
    view = replace(VIEW, goal_generation=4, stamp_sec=102.)
    emit(gate, view=view, stamp=102., now=102.)
    assert active(gate, view, now=102.)
    gate.clear(103.)
    emit(gate, view=view, stamp=102.5, now=103.)
    assert not active(gate, view, now=103.)


def test_render_preserves_warning_and_manual_mode():
    image = np.zeros((480, 640, 3), np.uint8)
    drawn = []
    render_frame(image, (), 'NAVIGATION HOLD', operator_statuses=['CROSSWALK WAIT'],
                 operator_status_drawn=drawn.append)
    assert drawn == ['CROSSWALK WAIT']
    drawn.clear()
    render_frame(image, (), 'NAVIGATION HOLD',
                 operator_statuses=['CROSSWALK WAIT', 'LOCALIZATION LOST'],
                 operator_status_drawn=drawn.append)
    assert drawn == ['LOCALIZATION LOST']
    drawn.clear()
    render_frame(image, (), 'MAPPING READY', operator_statuses=['CROSSWALK WAIT'],
                 operation_mode='manual_mapping', operator_status_drawn=drawn.append)
    assert not drawn
