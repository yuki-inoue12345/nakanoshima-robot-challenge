from types import SimpleNamespace
import shutil
import threading
import time

import cv2
import numpy as np
import pytest
from rclpy.logging import get_logger

from ar_path_viewer.diagnostics import DiagnosticReporter
from ar_path_viewer.display_dispatch import LatestDisplayFrame
from ar_path_viewer.costmap_overlay import CostmapCameraSyncSettings
from ar_path_viewer.guidance_stability import GuidanceStabilityGate
from ar_path_viewer.localization_monitor import (
    AmclObservation,
    LocalizationMonitor,
    LocalizationThresholds,
    LocalizationWarningGate,
)
from ar_path_viewer.odometry_distance import SessionOdomTravelDistanceMeter
from ar_path_viewer.path_adapter import PathStore
from ar_path_viewer.path_transition import PathTransitionGate
from ar_path_viewer.perception_frame_delay import DelayedFrame, PerceptionFrameDelay
from ar_path_viewer.offscreen_guidance import GuidanceSettings
from ar_path_viewer.projection import CameraIntrinsics, CameraMount
from ar_path_viewer.reference_path import ReferencePathGate
from ar_path_viewer import viewer_node
from ar_path_viewer.viewer_logic import PathDisplayGeometry
from ar_path_viewer.waypoint_progress import WaypointProgressGate


class RecordingLogger:
    def __init__(self):
        self.records = []

    def info(self, message):
        self.records.append(("info", message))

    def warning(self, message):
        self.records.append(("warning", message))


class ImageSource:
    def __init__(self, width=640, height=480):
        self.image = np.zeros((height, width, 3), np.uint8)
        self.close_count = 0

    def read(self):
        return self.image.copy()

    def close(self):
        self.close_count += 1


class RecordingWriter:
    def __init__(self):
        self.frames = []
        self.release_count = 0

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.release_count += 1


class CountingWriter:
    """Bounded test writer for long camera-pipeline runs."""

    def __init__(self):
        self.frame_count = 0
        self.first_pixels = []

    def write(self, frame):
        self.frame_count += 1
        self.first_pixels.append(int(frame[0, 0, 0]))

    def release(self):
        pass


class RecordingDisplayWindow:
    def __init__(self, key_code=-1, actions=()):
        self.key_code = key_code
        self.actions = list(actions)
        self.frames = []
        self.statuses = []
        self.close_count = 0
        self.thread_ids = []

    def show_and_poll(self, frame):
        self.thread_ids.append(threading.get_ident())
        self.frames.append(frame.copy())
        return self.key_code

    def consume_actions(self):
        actions = self.actions
        self.actions = []
        return actions

    def set_status(self, text, success):
        self.statuses.append((text, success))

    def close(self):
        self.close_count += 1


class FakeViewer:
    pass


class RecordingLogGui:
    def __init__(self, copy_success=True):
        self.copy_success = copy_success
        self.shown = []
        self.copied = []
        self.poll_count = 0
        self.close_count = 0

    def show(self, content, refresh_source=None):
        self.shown.append((content, refresh_source))
        return True, "shown"

    def copy(self, content):
        self.copied.append(content)
        if self.copy_success:
            return True, "copied"
        return False, "clipboard unavailable"

    def poll(self):
        self.poll_count += 1

    def close(self):
        self.close_count += 1


class MemorySessionLog:
    def __init__(self):
        self.records = []
        self.closed = False

    def text(self):
        return "camera_configuration test\npath_projection test\n"

    def copy_text(self, max_chars):
        return self.text()[:max_chars]

    def record(self, level, message):
        self.records.append((level, message))

    def close(self):
        self.closed = True


def make_viewer(clock=None):
    fake = FakeViewer()
    active_clock = clock or __import__("time").monotonic
    fake._shutdown_requested = False
    fake._travel_session_lock = threading.Lock()
    fake._session_distance_meter = SessionOdomTravelDistanceMeter()
    fake._autonomous_session_identity = None
    fake._route_completion = None
    fake._last_verified_final_goal = None
    fake._final_waypoint_success = None
    fake._update_autonomous_travel_session = lambda message: (
        viewer_node.ArPathViewerNode._update_autonomous_travel_session(
            fake, message
        )
    )
    fake._accept_verified_route_completion = lambda message: (
        viewer_node.ArPathViewerNode._accept_verified_route_completion(
            fake, message
        )
    )
    fake._resources_released = False
    fake._main_thread_id = threading.get_ident()
    fake._ui_state_lock = threading.Lock()
    fake._display_frames = LatestDisplayFrame()
    fake._display_period_sec = 0.05
    fake._intrinsics = CameraIntrinsics()
    fake._source_intrinsics = fake._intrinsics
    fake._undistorter = None
    fake._mount = CameraMount()
    fake._near = 0.1
    # Existing runtime tests retain the former ground-plane baseline. Dedicated
    # tests below exercise the new elevated mode explicitly.
    fake._path_display_geometry = PathDisplayGeometry("ground", 0.5)
    fake._calibration_profile_label = ""
    fake._guidance_settings = GuidanceSettings()
    fake._guidance_color = (0, 165, 255)
    fake._guidance_stability = GuidanceStabilityGate(0.0)
    fake._path_transition_gate = PathTransitionGate(0.0)
    fake._path_alpha = 1.0
    fake._guidance_require_follower = False
    fake._debug_overlay = False
    fake._path_store = PathStore(clock=active_clock)
    fake._reference_enabled = False
    fake._waypoint_distance_enabled = True
    fake._waypoint_progress_gate = WaypointProgressGate()
    fake._image_source = ImageSource()
    fake._camera_error = ""
    fake._config_error = ""
    fake._base_frame = "map"
    fake._color = (0, 255, 0)
    fake._thickness = 5
    fake._display = False
    fake._display_window = None
    fake._writer = RecordingWriter()
    fake._points_in_base = lambda points, frame: points
    fake._check_localization_tf = lambda: (True, "", (0.0, 0.0, 0.0))
    fake._ros_now_sec = lambda: 100.0
    fake.logger = RecordingLogger()
    fake.get_logger = lambda: fake.logger
    fake._log_info = lambda message: fake.logger.info(message)
    fake._log_warning = lambda message: fake.logger.warning(message)
    fake._diagnostics = DiagnosticReporter(True, fake.logger, clock=active_clock)
    fake._localization = LocalizationMonitor(
        LocalizationThresholds(recovery_samples=1, recovery_sec=0.0),
        clock=active_clock,
    )
    fake._localization.observe(
        AmclObservation(
            0.0, 0.0, 0.0, tuple(np.eye(6).ravel() * 0.01), "map", 100.0
        ),
        100.0,
    )
    return fake


def process_latest_display_frame(fake, after_sequence=0):
    sequence, frame = fake._display_frames.wait_for_new(after_sequence, 0.0)
    assert frame is not None
    viewer_node.ArPathViewerNode._process_display_frame(fake, frame)
    return sequence


def path_message(points, frame="map", stamp=1.0):
    poses = [
        SimpleNamespace(
            header=SimpleNamespace(frame_id=frame),
            pose=SimpleNamespace(
                position=SimpleNamespace(x=float(x), y=float(y), z=float(z))
            )
        )
        for x, y, z in points
    ]
    seconds = int(stamp)
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=frame,
            stamp=SimpleNamespace(sec=seconds, nanosec=int((stamp - seconds) * 1e9)),
        ),
        poses=poses,
    )


def reference_follower_message(
    *, stamp=100.0, route="a" * 64, index=1, generation=4,
    activity=1, allowed=True, mode="to_pose", number=None,
):
    seconds = int(stamp)
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id="map",
            stamp=SimpleNamespace(
                sec=seconds, nanosec=int((stamp - seconds) * 1e9)
            ),
        ),
        schema_version=1,
        route_sha256=route,
        next_waypoint_index=index,
        next_waypoint_number=20 + index if number is None else number,
        navigation_mode=mode,
        goal_generation=generation,
        activity=activity,
        reference_allowed=allowed,
        safe_section_end_index=7,
        waypoint_count=8,
    )


def reference_path_message(
    points, *, stamp=100.0, route="a" * 64, index=1, generation=4,
    valid=True, reason="",
):
    seconds = int(stamp)
    stamp_message = SimpleNamespace(
        sec=seconds, nanosec=int((stamp - seconds) * 1e9)
    )
    planar_length = sum(
        np.linalg.norm(np.asarray(b[:2]) - np.asarray(a[:2]))
        for a, b in zip(points, points[1:])
    )
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="map", stamp=stamp_message),
        schema_version=2,
        valid=valid,
        invalid_reason=reason,
        route_sha256=route,
        next_waypoint_index=index,
        next_waypoint_number=20 + index,
        navigation_mode="to_pose",
        goal_generation=generation,
        safe_section_end_index=7,
        waypoint_count=8,
        planner_generation=5,
        follower_state_stamp=stamp_message,
        path_length_m=planar_length,
        path=path_message(points, stamp=stamp),
    )


def enable_reference(fake, now=100.0):
    fake._reference_enabled = True
    fake._reference_gate = ReferencePathGate(clock=lambda: 10.0)
    fake._reference_color = (255, 255, 0)
    fake._reference_thickness = 3
    fake._reference_dash_px = 14.0
    fake._reference_gap_px = 9.0
    fake._ros_now_sec = lambda: now
    follower = reference_follower_message(stamp=now)
    viewer_node.ArPathViewerNode._on_reference_follower_state(fake, follower)
    return follower


def capture_states(monkeypatch):
    calls = []

    def render(image, segments, state, *args, **kwargs):
        calls.append((state, list(segments)))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    return calls


def test_manual_mapping_tick_skips_autonomous_sync_and_localization(monkeypatch):
    rendered = []

    def render(image, segments, state, *args, **kwargs):
        rendered.append((state, list(segments), dict(kwargs)))
        return image.copy()

    class ForbiddenAutonomousWork:
        def __getattr__(self, name):
            raise AssertionError(f'autonomous work leaked into mapping: {name}')

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    fake = make_viewer()
    fake._operation_mode = 'manual_mapping'
    fake._mapping_phase = 'ready'
    fake._mapping_start_stamp = float('inf')
    fake._mapping_finished = None
    fake._perception_frame_delay = ForbiddenAutonomousWork()
    fake._localization = ForbiddenAutonomousWork()

    viewer_node.ArPathViewerNode._tick(fake)

    state, segments, kwargs = rendered[-1]
    assert state == 'MAPPING READY'
    assert segments == []
    assert kwargs['operation_mode'] == 'manual_mapping'
    assert len(fake._writer.frames) == 1


def test_start_before_path_then_adopt_and_update_route_while_recording(monkeypatch):
    states = capture_states(monkeypatch)
    fake = make_viewer()

    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("NO PATH", [])

    first = path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    viewer_node.ArPathViewerNode._on_path(fake, first)
    viewer_node.ArPathViewerNode._tick(fake)
    first_segments = states[-1][1]
    assert states[-1][0] == "ACTIVE"
    assert first_segments
    log_text = "\n".join(message for _, message in fake.logger.records)
    assert "path_length_m=" in log_text
    assert "endpoint_distance_m=" in log_text
    assert "camera_forward_path_length_m=" in log_text
    assert "visible_path_length_m=" in log_text
    assert "nonvisible_forward_path_length_m=" in log_text
    assert "visible_depth_max_m=" in log_text
    assert "visible_pixel_length=" in log_text

    second = path_message(((1.0, 0.0, 0.0), (4.0, -1.0, 0.0)), stamp=2.0)
    viewer_node.ArPathViewerNode._on_path(fake, second)
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1][0] == "ACTIVE"
    assert states[-1][1] != first_segments
    assert fake._path_store.snapshot().generation == 2

    viewer_node.ArPathViewerNode._on_path(fake, path_message((), stamp=3.0))
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("NO PATH", [])
    assert len(fake._writer.frames) == 4


def test_plan_remaining_distance_tracks_only_fresh_follower_goal(monkeypatch):
    rendered = []

    def render(image, segments, state, *args, **kwargs):
        rendered.append((state, kwargs.get("waypoint_status", "")))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()

    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake,
        reference_follower_message(index=2, number=12, generation=4),
    )
    viewer_node.ArPathViewerNode._on_path(
        fake,
        path_message(((0.1, 0.0, 0.0), (2.5, 0.0, 0.0))),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1][1] == "PLAN LEFT: 2.4 m"

    # A changed Follower goal invalidates the old plan immediately.
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake,
        reference_follower_message(index=3, number=13, generation=5),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1][1] == ""

    viewer_node.ArPathViewerNode._on_path(
        fake,
        path_message(((0.1, 0.0, 0.0), (0.92, 0.0, 0.0)), stamp=2.0),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1][1] == "PLAN LEFT: 82 cm"

    # Pause/person-search states clear the read-only display immediately.
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake,
        reference_follower_message(
            index=3, number=13, generation=5, activity=4, allowed=False
        ),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1][1] == ""


def test_verified_route_completion_is_recorded_and_survives_stopped(monkeypatch):
    rendered = []
    ui = []

    def render(image, segments, state, *args, **kwargs):
        rendered.append((
            state,
            kwargs.get('navigation_status', ''),
            kwargs.get('travel_distance_status', ''),
        ))
        ui.append((kwargs.get('route_completion_panel'), kwargs.get('mission_display')))
        frame = image.copy()
        frame[0, 0] = (12, 34, 56)
        return frame

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    fake = make_viewer()
    navigating = reference_follower_message(
        index=7, number=10, generation=10, activity=1, allowed=True,
    )
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, navigating
    )
    for index in range(21):
        fake._session_distance_meter.observe(
            index * 0.01, 0.0, 1.0 + index * 0.03
        )

    finished = reference_follower_message(
        index=8, number=10, generation=10, activity=9, allowed=False,
    )
    viewer_node.ArPathViewerNode._on_reference_follower_state(fake, finished)
    viewer_node.ArPathViewerNode._tick(fake)
    first_distance = rendered[-1][2]
    assert rendered[-1][:2] == ('NAVIGATION HOLD', 'ROUTE COMPLETE')
    assert '0.2 m' in first_distance
    assert tuple(fake._writer.frames[-1][0, 0]) == (12, 34, 56)
    assert ui[-1][0] is True and ui[-1][1].finished
    frozen_mission = ui[-1][1]
    fake._route_completion['completed_monotonic'] -= 6.0

    # Later odometry and the legacy inactive heartbeat cannot alter or erase
    # the already verified completion result written into the recording.
    fake._session_distance_meter.observe(50.0, 0.0, 20.0)
    stopped = reference_follower_message(
        index=7, number=10, generation=10, activity=8, allowed=False,
    )
    viewer_node.ArPathViewerNode._on_reference_follower_state(fake, stopped)
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1] == (
        'NAVIGATION HOLD', 'ROUTE COMPLETE', first_distance
    )
    assert len(fake._writer.frames) == 2
    assert ui[-1] == (True, frozen_mission)

    # No timer-based dismissal. Fresh physical movement (including a turn
    # with no active Follower) dismisses only the center card, not the result.
    from ar_path_viewer.operator_ui import StopMotionGate
    from ar_path_viewer.result_display import CompletionMotionGate
    clock = [100.0]
    fake._ros_now_sec = lambda: clock[0]
    fake._stop_motion_gate = StopMotionGate(clock=lambda: clock[0])
    fake._completion_motion = CompletionMotionGate()
    fake._stop_observation_lock = threading.RLock()
    fake._stop_rx_count = fake._stop_fresh_count = 0
    fake._stop_last_age = fake._stop_last_stamp = None
    fake._stop_last_input = 'waiting_for_odometry'
    fake._str = lambda name: 'robot/odom' if name == 'rotation_odom_frame' else 'map'
    for i in range(7):
        clock[0] = 100.125 + .25 * i
        msg = viewer_node.Odometry()
        msg.header.frame_id = 'robot/odom'
        ns = int(round(clock[0] * 1e9))
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
        msg.twist.twist.angular.z = .4
        viewer_node.ArPathViewerNode._on_stop_odom(fake, msg)
    viewer_node.ArPathViewerNode._tick(fake)
    assert ui[-1] == (False, frozen_mission)
    assert fake._route_completion is not None


def test_through_poses_shows_only_plan_remaining_distance(monkeypatch):
    waypoint_statuses = []

    def render(image, segments, state, *args, **kwargs):
        waypoint_statuses.append(kwargs.get("waypoint_status", ""))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(mode="through_poses")
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.1, 0.0, 0.0), (4.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert waypoint_statuses[-1] == "PLAN LEFT: 3.9 m"


def test_elevated_mode_records_more_of_a_short_real_path_than_ground_mode():
    points = tuple(
        (float(x), 0.2 * float(x), 0.0) for x in np.linspace(0.4, 2.8, 49)
    )
    ground = make_viewer()
    viewer_node.ArPathViewerNode._on_path(ground, path_message(points))
    viewer_node.ArPathViewerNode._tick(ground)
    ground_green = np.count_nonzero(
        (ground._writer.frames[-1][:, :, 1] > 180)
        & (ground._writer.frames[-1][:, :, 0] < 80)
        & (ground._writer.frames[-1][:, :, 2] < 80)
    )

    elevated = make_viewer()
    elevated._path_display_geometry = PathDisplayGeometry("elevated", 0.5)
    viewer_node.ArPathViewerNode._on_path(elevated, path_message(points))
    viewer_node.ArPathViewerNode._tick(elevated)
    elevated_green = np.count_nonzero(
        (elevated._writer.frames[-1][:, :, 1] > 180)
        & (elevated._writer.frames[-1][:, :, 0] < 80)
        & (elevated._writer.frames[-1][:, :, 2] < 80)
    )

    assert elevated_green > ground_green


def test_reference_path_is_cyan_in_recording_and_does_not_replace_green_plan():
    fake = make_viewer()
    enable_reference(fake)
    viewer_node.ArPathViewerNode._on_reference_path_state(
        fake,
        reference_path_message(
            ((1.0, 0.6, 0.0), (4.0, 0.6, 0.0), (10.0, 0.6, 0.0))
        ),
    )
    viewer_node.ArPathViewerNode._on_path(
        fake,
        path_message(((1.0, -0.4, 0.0), (5.0, -0.4, 0.0))),
    )

    viewer_node.ArPathViewerNode._tick(fake)

    frame = fake._writer.frames[-1]
    cyan = (
        (frame[:, :, 0] > 150)
        & (frame[:, :, 1] > 150)
        & (frame[:, :, 2] < 100)
    )
    green = (
        (frame[:, :, 0] < 100)
        & (frame[:, :, 1] > 150)
        & (frame[:, :, 2] < 100)
    )
    assert np.count_nonzero(cyan) > 20
    assert np.count_nonzero(green) > 20
    assert fake._path_store.snapshot() is not None
    assert fake._reference_gate.path_store.snapshot() is not None


def test_pause_and_planner_invalidation_remove_reference_from_next_recorded_frame():
    fake = make_viewer()
    enable_reference(fake)
    points = ((1.0, 0.5, 0.0), (5.0, 0.5, 0.0), (10.0, 0.5, 0.0))
    viewer_node.ArPathViewerNode._on_reference_path_state(
        fake, reference_path_message(points)
    )
    viewer_node.ArPathViewerNode._tick(fake)
    first = fake._writer.frames[-1]
    assert np.count_nonzero(
        (first[:, :, 0] > 150)
        & (first[:, :, 1] > 150)
        & (first[:, :, 2] < 100)
    ) > 20

    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake,
        reference_follower_message(activity=4, allowed=False),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    paused = fake._writer.frames[-1]
    assert np.count_nonzero(
        (paused[:, :, 0] > 150)
        & (paused[:, :, 1] > 150)
        & (paused[:, :, 2] < 100)
    ) == 0

    enable_reference(fake)
    viewer_node.ArPathViewerNode._on_reference_path_state(
        fake, reference_path_message(points)
    )
    viewer_node.ArPathViewerNode._on_reference_path_state(
        fake,
        reference_path_message(
            (), valid=False, reason="reference_planner_not_active"
        ),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    stopped = fake._writer.frames[-1]
    assert np.count_nonzero(
        (stopped[:, :, 0] > 150)
        & (stopped[:, :, 1] > 150)
        & (stopped[:, :, 2] < 100)
    ) == 0


def test_reference_path_obeys_localization_gate_and_does_not_create_orange_guidance():
    fake = make_viewer(clock=lambda: 100.0)
    enable_reference(fake)
    viewer_node.ArPathViewerNode._on_reference_path_state(
        fake,
        reference_path_message(
            ((1.0, 0.0, 0.0), (8.0, 0.0, 0.0))
        ),
    )
    fake._localization = LocalizationMonitor(clock=lambda: 100.0)

    viewer_node.ArPathViewerNode._tick(fake)

    frame = fake._writer.frames[-1]
    cyan = (
        (frame[:, :, 0] > 150)
        & (frame[:, :, 1] > 150)
        & (frame[:, :, 2] < 100)
    )
    orange = (
        (frame[:, :, 0] < 80)
        & (frame[:, :, 1] > 80)
        & (frame[:, :, 2] > 180)
    )
    assert np.count_nonzero(cyan) == 0
    # Direction guidance occupies the established top-right card.  Amber
    # operator status at the left is a different, non-guidance UI element.
    assert np.count_nonzero(orange[50:128, 400:]) == 0


def test_plan_is_adopted_and_processing_continues_with_real_rclpy_logger(monkeypatch):
    states = capture_states(monkeypatch)
    fake = make_viewer()
    fake.logger = get_logger("ar_path_viewer_plan_reception_regression")
    fake._diagnostics = DiagnosticReporter(True, fake.logger)
    fake._diagnostics.state_changed("NO PATH", "waiting for /plan")

    first = path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    viewer_node.ArPathViewerNode._on_path(fake, first)
    first_snapshot = fake._path_store.snapshot()
    assert first_snapshot is not None
    assert first_snapshot.generation == 1
    assert np.array_equal(first_snapshot.points, ((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1][0] == "ACTIVE"
    assert states[-1][1]

    second = path_message(((2.0, 0.5, 0.0), (6.0, 1.0, 0.0)), stamp=2.0)
    viewer_node.ArPathViewerNode._on_path(fake, second)
    second_snapshot = fake._path_store.snapshot()
    assert second_snapshot is not None
    assert second_snapshot.generation == 2
    assert fake._diagnostics.path_receive_count == 2
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1][0] == "ACTIVE"
    assert states[-1][1]


def test_invalid_path_and_tf_failure_never_draw_green_segments(monkeypatch):
    states = capture_states(monkeypatch)
    fake = make_viewer()
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((float("nan"), 0.0, 0.0),), stamp=2.0)
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("NO PATH", [])

    viewer_node.ArPathViewerNode._on_path(
        fake,
        path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)), frame="map", stamp=3.0),
    )
    fake._base_frame = "robot/base_footprint"
    fake._points_in_base = lambda points, frame: (_ for _ in ()).throw(
        RuntimeError("TF lookup timed out")
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("TF UNAVAILABLE", [])
    assert any("TF lookup timed out" in message for _, message in fake.logger.records)


def test_stale_and_out_of_view_paths_draw_no_segments(monkeypatch):
    states = capture_states(monkeypatch)
    now = [10.0]
    fake = make_viewer(clock=lambda: now[0])
    fake._path_store = PathStore(timeout_sec=6.5, clock=lambda: now[0])
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((-5.0, 0.0, 0.0), (-1.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("PATH OUT OF VIEW", [])
    now[0] = 16.6
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("PATH STALE", [])


def test_no_path_and_path_stale_take_priority_over_localization_state(monkeypatch):
    states = capture_states(monkeypatch)
    now = [10.0]
    fake = make_viewer(clock=lambda: now[0])
    fake._localization = LocalizationMonitor(clock=lambda: now[0])
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("NO PATH", [])

    fake._path_store = PathStore(timeout_sec=1.0, clock=lambda: now[0])
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    )
    now[0] = 11.1
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("PATH STALE", [])


def test_amcl_missing_and_degraded_localization_hide_segments(monkeypatch):
    states = capture_states(monkeypatch)
    now = [10.0]
    fake = make_viewer(clock=lambda: now[0])
    fake._localization = LocalizationMonitor(clock=lambda: now[0])
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("LOCALIZING", [])

    fake._localization = LocalizationMonitor(
        LocalizationThresholds(recovery_samples=1, recovery_sec=0.0),
        clock=lambda: now[0],
    )
    fake._localization.observe(
        AmclObservation(
            0.0, 0.0, 0.0, tuple(np.eye(6).ravel() * 0.01), "map", 100.0
        ),
        100.0,
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1][0] == "ACTIVE"
    fake._localization.reject("test localization degradation")
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1] == ("LOCALIZATION UNSTABLE", [])


def test_path_to_first_waypoint_remains_visible_when_localization_is_stable(monkeypatch):
    states = capture_states(monkeypatch)
    fake = make_viewer()
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((2.0, 0.0, 0.0), (6.0, 0.5, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert states[-1][0] == "ACTIVE"
    assert states[-1][1]


def test_recorded_frame_removes_green_path_when_localization_degrades():
    fake = make_viewer()
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    active_frame = fake._writer.frames[-1]
    active_green = np.count_nonzero(
        (active_frame[80:, :, 1] > 180)
        & (active_frame[80:, :, 0] < 80)
        & (active_frame[80:, :, 2] < 80)
    )
    assert active_green > 0

    fake._localization.reject("test localization degradation")
    viewer_node.ArPathViewerNode._tick(fake)
    unstable_frame = fake._writer.frames[-1]
    unstable_green = np.count_nonzero(
        (unstable_frame[80:, :, 1] > 180)
        & (unstable_frame[80:, :, 0] < 80)
        & (unstable_frame[80:, :, 2] < 80)
    )
    assert unstable_green == 0


def test_viewer_reports_current_localization_warning_then_recent_history(monkeypatch):
    rendered = []

    def render(image, segments, state, *args, **kwargs):
        rendered.append(
            (state, list(segments), kwargs.get("localization_warning"))
        )
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    now = [10.0]
    fake = make_viewer(clock=lambda: now[0])
    fake._localization_warning_gate = LocalizationWarningGate(
        10.0, clock=lambda: now[0]
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    )

    fake._localization.reject("AMCL position jump: distance=3.0m")
    # Sustained critical event (>5s), rather than transient timing noise.
    fake._localization_ui_bad_since = viewer_node.time.monotonic() - 6.0
    viewer_node.ArPathViewerNode._tick(fake)
    state, segments, warning = rendered[-1]
    assert state == "LOCALIZATION UNSTABLE"
    assert segments == []
    assert warning.active
    assert warning.reason == "AMCL POSITION JUMP"

    now[0] = 11.0
    fake._localization.observe(
        AmclObservation(
            0.0, 0.0, 0.0, tuple(np.eye(6).ravel() * 0.01), "map", 101.0
        ),
        101.0,
    )
    viewer_node.ArPathViewerNode._tick(fake)
    state, segments, warning = rendered[-1]
    assert state == "ACTIVE"
    assert segments
    assert warning is None  # No routine recovered banner.


def test_offscreen_guidance_records_only_for_fresh_stable_real_path():
    now = [10.0]
    fake = make_viewer(clock=lambda: now[0])
    fake._path_store = PathStore(timeout_sec=6.5, clock=lambda: now[0])
    viewer_node.ArPathViewerNode._on_path(
        fake,
        path_message(((0.1, 0.0, 0.0), (1.8, 0.0, 0.0))),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    guided = fake._writer.frames[-1]
    guided_orange = (
        (guided[50:128, 400:, 2] > 180)
        & (guided[50:128, 400:, 1] > 80)
        & (guided[50:128, 400:, 0] < 80)
    )
    assert np.count_nonzero(guided_orange) > 100

    fake._localization.reject("test localization degradation")
    viewer_node.ArPathViewerNode._tick(fake)
    unstable = fake._writer.frames[-1]
    unstable_orange = (
        (unstable[50:128, 400:, 2] > 180)
        & (unstable[50:128, 400:, 1] > 80)
        & (unstable[50:128, 400:, 0] < 80)
    )
    assert np.count_nonzero(unstable_orange) == 0

    fake._localization = LocalizationMonitor(
        LocalizationThresholds(recovery_samples=1, recovery_sec=0.0),
        clock=lambda: now[0],
    )
    fake._localization.observe(
        AmclObservation(
            0.0, 0.0, 0.0, tuple(np.eye(6).ravel() * 0.01), "map", 100.0
        ),
        100.0,
    )
    now[0] = 16.6
    viewer_node.ArPathViewerNode._tick(fake)
    stale = fake._writer.frames[-1]
    stale_orange = (
        (stale[50:128, 400:, 2] > 180)
        & (stale[50:128, 400:, 1] > 80)
        & (stale[50:128, 400:, 0] < 80)
    )
    assert np.count_nonzero(stale_orange) == 0


@pytest.mark.parametrize(
    "key_code",
    (ord("q"), ord("Q"), 0x00790000, 0x0000FFC7, 0x01000039),
)
def test_q_and_backend_specific_f10_codes_request_exit(key_code):
    assert viewer_node.is_exit_key(key_code)


def test_unrelated_or_missing_keys_do_not_request_exit():
    assert not viewer_node.is_exit_key(-1)
    assert not viewer_node.is_exit_key(ord("y"))
    # Extended backend codes which merely contain a q-like low byte are not
    # accepted; only the documented exact q/Q/F10 values may stop recording.
    assert not viewer_node.is_exit_key(0x01000071)


def test_d_key_toggles_debug_overlay_without_requesting_exit():
    assert viewer_node.is_debug_toggle_key(ord("d"))
    assert viewer_node.is_debug_toggle_key(ord("D"))
    assert not viewer_node.is_debug_toggle_key(ord("q"))


def test_perception_review_keys_map_only_to_read_only_display_layers():
    assert viewer_node.perception_toggle_key(ord("c")) == (
        "_perception_costmap_visible", "COSTMAP AR"
    )
    assert viewer_node.perception_toggle_key(ord("M")) == (
        "_perception_minimap_visible", "MINIMAP"
    )
    assert viewer_node.perception_toggle_key(ord("e"))[0] == (
        "_perception_explanation_visible"
    )
    assert viewer_node.perception_toggle_key(ord("A"))[0] == (
        "_perception_alert_visible"
    )
    assert viewer_node.perception_toggle_key(ord("q")) is None

    fake = make_viewer()
    fake._display = True
    fake._display_window = RecordingDisplayWindow(ord("d"))
    fake._session_log = MemorySessionLog()
    fake._log_gui = RecordingLogGui()
    viewer_node.ArPathViewerNode._tick(fake)
    process_latest_display_frame(fake)
    assert fake._debug_overlay
    assert not fake._shutdown_requested
    assert fake._display_window.statuses == [("UI DEBUG", True)]


def test_pause_suppresses_direction_guidance_on_the_next_frame(monkeypatch):
    guidance_values = []

    def render(image, segments, state, *args, **kwargs):
        guidance_values.append(kwargs.get("guidance"))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    fake._guidance_require_follower = True
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message()
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.1, 0.0, 0.0), (3.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert guidance_values[-1] is not None

    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake,
        reference_follower_message(activity=4, allowed=False),
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert guidance_values[-1] is None


def test_live_map_change_clears_map_bound_ui_but_preserves_mission_meter(
    monkeypatch,
):
    rendered_statuses = []

    def render(image, segments, state, *args, **kwargs):
        rendered_statuses.append(kwargs.get('operator_statuses'))
        return image.copy()

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    fake = make_viewer()
    fake._operation_mode = 'autonomous'
    fake._reference_enabled = True
    fake._reference_gate = ReferencePathGate(clock=lambda: 10.0)
    fake._map_transition_pending = False
    fake._map_selection_subscription = object()
    fake._map_transition_previous_identity = None
    fake._mission_last_view = None
    fake._mission_start_index = None
    fake._mission_ui_cached = None
    fake._stop_candidate_distance = None
    fake._stop_ui_distance = None
    fake._autonomous_session_identity = ('a' * 64, 8)
    fake._mission_started_monotonic = 5.0
    fake._session_distance_meter.observe(0.0, 0.0, 1.0)
    fake._session_distance_meter.observe(0.1, 0.0, 1.1)
    fake._session_distance_meter.observe(0.2, 0.0, 1.2)
    old_distance = fake._session_distance_meter.total_m()
    assert old_distance == pytest.approx(0.2)
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(route='a' * 64, generation=4)
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
    )

    invalid = reference_path_message(
        (), stamp=99.0, valid=False,
        reason='live_map_geometry_mismatch actual=A expected=B',
    )
    invalid.planner_generation = 2
    viewer_node.ArPathViewerNode._on_map_selection_state(fake, invalid)

    assert fake._map_transition_pending
    assert fake._path_store.snapshot() is None
    assert fake._waypoint_progress_gate.current_view is None
    assert fake._mission_last_view is None
    assert fake._session_distance_meter.total_m() == pytest.approx(old_distance)
    assert fake._mission_started_monotonic == 5.0
    viewer_node.ArPathViewerNode._tick(fake)
    assert 'MAP SWITCHING' in rendered_statuses[-1]
    assert 'NO PATH' not in rendered_statuses[-1]
    # Late old-map /plan samples cannot repopulate the green route cache.
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.0, 0.0, 0.0), (9.0, 0.0, 0.0)))
    )
    assert fake._path_store.snapshot() is None

    new_follower = reference_follower_message(
        route='b' * 64, generation=5, index=2
    )
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, new_follower
    )
    assert fake._map_transition_pending
    assert fake._session_distance_meter.total_m() == pytest.approx(old_distance)
    valid = reference_path_message(
        ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
        route='b' * 64, generation=5, index=2,
    )
    viewer_node.ArPathViewerNode._on_reference_path_state(fake, valid)
    # A valid reference result is not sufficient to prove the new map.
    assert fake._map_transition_pending
    assert fake._reference_gate.metadata is None
    ready = reference_path_message(
        (), stamp=99.5, route='b' * 64, generation=5, index=2,
    )
    ready.planner_generation = 2
    viewer_node.ArPathViewerNode._on_map_selection_state(fake, ready)
    assert not fake._map_transition_pending
    assert fake._mission_start_index == 2
    assert fake._session_distance_meter.total_m() == pytest.approx(old_distance)
    assert fake._mission_started_monotonic == 5.0

    # Even if the reference Planner subsequently fails, a fresh real /plan
    # can be accepted. A delayed pre-barrier /plan cannot revive old data.
    viewer_node.ArPathViewerNode._on_reference_path_state(
        fake, reference_path_message((), valid=False, reason='planning_failed')
    )
    old_path = path_message(((0., 0., 0.), (9., 0., 0.)), stamp=99.4)
    viewer_node.ArPathViewerNode._on_path(fake, old_path)
    assert fake._path_store.snapshot() is None
    new_path = path_message(((0., 0., 0.), (2., 0., 0.)), stamp=100.0)
    viewer_node.ArPathViewerNode._on_path(fake, new_path)
    snapshot = fake._path_store.snapshot()
    assert snapshot is not None
    viewer_node.ArPathViewerNode._on_path(fake, old_path)
    assert fake._path_store.snapshot() is snapshot
    assert not viewer_node.ArPathViewerNode._map_data_allowed(fake, 99.4)
    assert viewer_node.ArPathViewerNode._map_data_allowed(fake, 100.0)


def test_map_selection_ready_before_follower_ignores_old_route():
    fake = make_viewer()
    fake._operation_mode = 'autonomous'
    fake._reference_enabled = True
    fake._reference_gate = ReferencePathGate(clock=lambda: 10.0)
    fake._map_selection_subscription = object()
    invalid = reference_path_message((), stamp=98.0, valid=False,
                                     reason='live_map_content_mismatch')
    invalid.planner_generation = 2
    viewer_node.ArPathViewerNode._on_map_selection_state(fake, invalid)
    ready = reference_path_message((), stamp=99.0, route='b' * 64)
    ready.planner_generation = 2
    viewer_node.ArPathViewerNode._on_map_selection_state(fake, ready)
    assert fake._map_transition_pending
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(route='a' * 64))
    assert fake._map_transition_pending
    assert fake._autonomous_session_identity is None
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(route='b' * 64))
    assert not fake._map_transition_pending
    assert fake._autonomous_session_identity == ('b' * 64, 8)
    # An old durable map-wait sample cannot re-open a completed transition.
    viewer_node.ArPathViewerNode._on_map_selection_state(fake, invalid)
    assert not fake._map_transition_pending


def test_map_selection_detects_missed_invalid_epoch():
    fake = make_viewer()
    fake._operation_mode = 'autonomous'
    fake._reference_enabled = True
    fake._reference_gate = ReferencePathGate(clock=lambda: 10.0)
    first = reference_path_message((), stamp=98.0)
    first.planner_generation = 1
    viewer_node.ArPathViewerNode._on_map_selection_state(fake, first)
    assert not getattr(fake, '_map_transition_pending', False)
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0., 0., 0.), (9., 0., 0.)), stamp=98.5))
    second = reference_path_message((), stamp=99.0, route='b' * 64)
    second.planner_generation = 2
    viewer_node.ArPathViewerNode._on_map_selection_state(fake, second)
    assert fake._map_transition_pending
    assert fake._path_store.snapshot() is None
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(route='b' * 64))
    assert not fake._map_transition_pending


def test_consecutive_map_epochs_preserve_odometry_and_reject_old_inputs():
    """Resume a second route change in the opposite DDS delivery order."""
    fake = make_viewer()
    fake._reference_enabled = True
    fake._reference_gate = ReferencePathGate(clock=lambda: 10.0)
    fake._map_selection_subscription = object()
    now = [100.]
    fake._ros_now_sec = lambda: now[0]
    node = viewer_node.ArPathViewerNode
    node._on_reference_follower_state(fake, reference_follower_message())
    fake._session_distance_meter.observe(0., 0., 1.)
    fake._session_distance_meter.observe(.1, 0., 1.1)
    fake._session_distance_meter.observe(.2, 0., 1.2)
    assert fake._session_distance_meter.total_m() == pytest.approx(.2)
    started = fake._mission_started_monotonic

    for epoch, (route, follower_first) in enumerate((('b', False), ('c', True)), 2):
        start = now[0]
        invalid = reference_path_message((), stamp=start, valid=False)
        invalid.planner_generation = epoch
        node._on_map_selection_state(fake, invalid)
        assert fake._map_transition_pending
        ready = reference_path_message((), stamp=start + .2, route=route * 64)
        ready.planner_generation = epoch
        new = reference_follower_message(route=route * 64, stamp=start + .3,
                                         generation=epoch + 4)
        now[0] += .4
        if follower_first:
            node._on_reference_follower_state(fake, new)
            assert fake._map_transition_pending
            node._on_map_selection_state(fake, ready)
        else:
            node._on_map_selection_state(fake, ready)
            assert fake._map_transition_pending
            node._on_reference_follower_state(fake, new)
        assert not fake._map_transition_pending
        assert fake._autonomous_session_identity == (route * 64, 8)
        assert fake._session_distance_meter.total_m() == pytest.approx(.2)
        assert fake._mission_started_monotonic == started
        node._on_map_selection_state(fake, invalid)
        assert not fake._map_transition_pending
        assert not node._map_data_allowed(fake, start + .1)
        assert node._map_data_allowed(fake, start + .3)


def test_first_route_during_map_wait_starts_a_new_odom_session():
    fake = make_viewer()
    fake._operation_mode = 'autonomous'
    fake._map_transition_pending = True
    fake._autonomous_session_identity = None
    fake._mission_started_monotonic = None
    fake._route_completion = None
    fake._session_distance_meter.observe(0.0, 0.0, 1.0)
    fake._session_distance_meter.observe(0.1, 0.0, 1.1)
    fake._session_distance_meter.observe(0.2, 0.0, 1.2)
    assert fake._session_distance_meter.total_m() == pytest.approx(0.2)

    viewer_node.ArPathViewerNode._update_autonomous_travel_session(
        fake,
        reference_follower_message(route='b' * 64, generation=5, index=2),
    )

    assert fake._session_distance_meter.total_m() is None
    assert fake._session_distance_meter.diagnostics()['observed_m'] == 0.0
    assert fake._mission_started_monotonic is not None


def test_late_viewer_treats_map_route_wait_as_map_transition():
    fake = make_viewer()
    fake._operation_mode = 'autonomous'
    fake._map_transition_pending = False
    fake._reference_enabled = True
    fake._reference_gate = ReferencePathGate(clock=lambda: 10.0)
    fake._map_transition_previous_identity = None
    fake._mission_last_view = None
    fake._mission_start_index = None
    fake._mission_ui_cached = None
    fake._stop_candidate_distance = None
    fake._stop_ui_distance = None

    viewer_node.ArPathViewerNode._on_reference_path_state(
        fake,
        reference_path_message(
            (), valid=False,
            reason='waiting_for_follower_route_after_map_change',
        ),
    )

    assert fake._map_transition_pending
    assert fake._waypoint_progress_gate.current_view is None


def test_confirmed_physical_stop_is_shown_during_active_path(monkeypatch):
    captured = []

    def render(image, segments, state, *args, **kwargs):
        captured.append((state, kwargs.get('mission_display'),
                         kwargs.get('stop_display')))
        return image.copy()

    class StoppedGate:
        candidate_since = 10.0

        def is_stopped(self):
            return True

        def elapsed(self):
            return 1.25

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    fake = make_viewer()
    fake._operation_mode = 'autonomous'
    fake._map_transition_pending = False
    fake._mission_started_monotonic = 8.0
    fake._mission_start_index = 1
    fake._mission_last_view = None
    fake._mission_ui_cached = None
    fake._mission_ui_last_update = 0.0
    fake._stop_motion_gate = StoppedGate()
    fake._stop_candidate_distance = fake._session_distance_meter.live_snapshot()
    fake._stop_ui_distance = None
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message()
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.1, 0.0, 0.0), (3.0, 0.0, 0.0)))
    )

    viewer_node.ArPathViewerNode._tick(fake)

    assert captured[-1][0] in ('ACTIVE', 'PATH OUT OF VIEW')
    assert captured[-1][1] is not None
    assert captured[-1][2] is not None
    assert captured[-1][2].elapsed_sec == pytest.approx(1.25)


def test_confirmed_stop_remains_visible_when_mission_progress_is_stale(
    monkeypatch,
):
    captured = []

    def render(image, segments, state, *args, **kwargs):
        captured.append((kwargs.get('mission_display'),
                         kwargs.get('stop_display')))
        return image.copy()

    class StoppedGate:
        candidate_since = 10.0

        def is_stopped(self):
            return True

        def elapsed(self):
            return 1.5

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    fake = make_viewer()
    fake._operation_mode = 'autonomous'
    fake._mission_started_monotonic = 8.0
    fake._mission_last_view = None
    fake._stop_motion_gate = StoppedGate()
    fake._stop_candidate_distance = fake._session_distance_meter.live_snapshot()
    fake._stop_ui_distance = None
    fake._waypoint_progress_gate.clear('follower_state_stale')

    viewer_node.ArPathViewerNode._tick(fake)

    assert captured[-1][0] is None
    assert captured[-1][1] is not None
    assert captured[-1][1].elapsed_sec == pytest.approx(1.5)


def test_verified_rotation_bypasses_redundant_path_direction_debounce(monkeypatch):
    guidance_values = []

    def render(image, segments, state, *args, **kwargs):
        guidance_values.append(kwargs.get('guidance'))
        return image.copy()

    class TfRotationGate:
        def update(self, pose, now):
            return None

    class VerifiedOdomRotation:
        def direction(self, now):
            return 'ROTATE LEFT'

    monkeypatch.setattr(viewer_node, 'render_frame', render)
    fake = make_viewer()
    fake._rotation_guidance_enabled = True
    fake._rotation_motion_gate = TfRotationGate()
    fake._odom_rotation_gate = VerifiedOdomRotation()
    fake._guidance_stability = GuidanceStabilityGate(0.35)
    fake._guidance_require_follower = True
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message()
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.1, 0.0, 0.0), (3.0, 0.0, 0.0)))
    )

    viewer_node.ArPathViewerNode._tick(fake)

    assert guidance_values[-1] is not None
    assert guidance_values[-1].direction == 'ROTATE LEFT'


def test_pause_and_person_search_hide_green_path_and_report_hold(monkeypatch):
    calls = []

    def render(image, segments, state, *args, **kwargs):
        calls.append((state, list(segments), kwargs.get("navigation_status")))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message()
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.1, 0.0, 0.0), (3.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert calls[-1][0] in ("ACTIVE", "PATH OUT OF VIEW")

    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(activity=6, allowed=False)
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert calls[-1] == ("NAVIGATION HOLD", [], "PERSON SEARCH")


def test_disruptive_plan_update_is_hidden_until_confirmed(monkeypatch):
    now = [100.0]
    calls = []

    def render(image, segments, state, *args, **kwargs):
        calls.append((state, list(segments), kwargs.get("navigation_status")))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    fake._ros_now_sec = lambda: now[0]
    fake._path_transition_gate = PathTransitionGate(hold_sec=0.35)
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert calls[-1][0] in ("ACTIVE", "PATH OUT OF VIEW")

    now[0] = 100.1
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (1.0, 2.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    assert calls[-1] == ("REPLANNING", [], "PATH CHANGE CHECK")

    now[0] = 100.46
    viewer_node.ArPathViewerNode._tick(fake)
    assert calls[-1][0] in ("ACTIVE", "PATH OUT OF VIEW")


def test_keyboard_exit_records_frame_and_releases_resources_once(monkeypatch):
    fake = make_viewer()
    writer = fake._writer
    source = fake._image_source
    fake._display = True
    fake._display_window = RecordingDisplayWindow(ord("q"))
    display_window = fake._display_window
    fake._release_resources = lambda: viewer_node.ArPathViewerNode._release_resources(fake)
    fake._request_shutdown = lambda reason: viewer_node.ArPathViewerNode._request_shutdown(
        fake, reason
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    )
    shutdown_calls = []
    monkeypatch.setattr(
        viewer_node, "shutdown_ros_context", lambda: shutdown_calls.append(True)
    )

    viewer_node.ArPathViewerNode._tick(fake)
    process_latest_display_frame(fake)
    assert len(writer.frames) == 1
    # q requests ROS shutdown, but main() releases camera/writer/HighGUI only
    # after the executor callback has stopped.
    assert writer.release_count == 0
    assert source.close_count == 0
    assert len(display_window.frames) == 1
    assert display_window.frames[0].shape == (480, 640, 3)
    assert display_window.close_count == 0
    assert shutdown_calls == [True]
    fake._request_shutdown("duplicate")
    fake._release_resources()
    assert writer.release_count == 1
    assert source.close_count == 1
    assert display_window.close_count == 1


def test_window_manager_close_requests_normal_shutdown_without_inline_release(
    monkeypatch,
):
    class ClosedWindow(RecordingDisplayWindow):
        def show_and_poll(self, frame):
            self.frames.append(frame.copy())
            raise viewer_node.DisplayWindowClosed("AR Path Viewer window was closed")

    fake = make_viewer()
    writer = fake._writer
    source = fake._image_source
    fake._display = True
    fake._display_window = ClosedWindow()
    fake._request_shutdown = lambda reason: viewer_node.ArPathViewerNode._request_shutdown(
        fake, reason
    )
    shutdown_calls = []
    monkeypatch.setattr(
        viewer_node, "shutdown_ros_context", lambda: shutdown_calls.append(True)
    )
    shown = viewer_node.ArPathViewerNode._process_display_frame(
        fake, np.zeros((480, 640, 3), np.uint8)
    )
    assert not shown
    assert fake._shutdown_requested
    assert shutdown_calls == [True]
    assert writer.release_count == 0
    assert source.close_count == 0
    assert fake._display_window is None
    assert shutdown_calls == [True]


def test_log_view_copy_failure_and_control_bar_never_enter_recording(monkeypatch):
    fake = make_viewer()
    fake._display = True
    fake._display_window = RecordingDisplayWindow(
        actions=(viewer_node.ACTION_VIEW_LOG, viewer_node.ACTION_COPY_LOG)
    )
    fake._log_gui = RecordingLogGui(copy_success=False)
    fake._session_log = MemorySessionLog()
    fake._log_copy_max_chars = 100000
    fake._handle_display_action = lambda action: (
        viewer_node.ArPathViewerNode._handle_display_action(fake, action)
    )
    fake._log_info = lambda message: (
        fake._session_log.record("INFO", message), fake.logger.info(message)
    )
    fake._log_warning = lambda message: (
        fake._session_log.record("WARNING", message), fake.logger.warning(message)
    )

    viewer_node.ArPathViewerNode._tick(fake)
    process_latest_display_frame(fake)

    assert len(fake._writer.frames) == 1
    assert fake._writer.frames[0].shape == (480, 640, 3)
    assert len(fake._display_window.frames) == 1
    assert fake._display_window.frames[0].shape == (480, 640, 3)
    assert len(fake._log_gui.shown) == 1
    assert callable(fake._log_gui.shown[0][1])
    assert fake._log_gui.copied == [fake._session_log.text()]
    assert fake._display_window.statuses == [
        ("Log window opened", True),
        ("Log copy failed", False),
    ]
    assert not fake._shutdown_requested
    assert fake._log_gui.poll_count == 1
    assert any(
        level == "WARNING" and "clipboard unavailable" in message
        for level, message in fake._session_log.records
    )


def test_robot_view_action_toggles_recorded_composite_without_affecting_control():
    fake = make_viewer()
    fake._perception_minimap_enabled = True
    fake._perception_minimap_visible = True
    fake._robot_view_expanded = False
    fake._display = True
    fake._display_window = RecordingDisplayWindow(
        actions=(viewer_node.ACTION_TOGGLE_ROBOT_VIEW,)
    )
    fake._session_log = MemorySessionLog()
    fake._log_gui = RecordingLogGui()
    fake._handle_display_action = lambda action: (
        viewer_node.ArPathViewerNode._handle_display_action(fake, action)
    )

    viewer_node.ArPathViewerNode._tick(fake)
    process_latest_display_frame(fake)
    assert fake._robot_view_expanded
    viewer_node.ArPathViewerNode._tick(fake)

    assert len(fake._writer.frames) == 2
    # The second recorded frame contains the expanded right overlay; source
    # geometry and control topics are not touched by this display-only action.
    assert np.any(fake._writer.frames[1][130:460, 420:] !=
                  fake._writer.frames[0][130:460, 420:])
    assert not fake._shutdown_requested


def test_worker_tick_never_calls_highgui_and_main_thread_consumes_frame():
    fake = make_viewer()
    fake._display = True
    fake._display_window = RecordingDisplayWindow()
    worker_errors = []

    def tick_on_worker():
        try:
            viewer_node.ArPathViewerNode._tick(fake)
        except Exception as exc:  # pragma: no cover - asserted below
            worker_errors.append(exc)

    worker = threading.Thread(target=tick_on_worker)
    worker.start()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert worker_errors == []
    assert len(fake._writer.frames) == 1
    assert fake._display_window.frames == []

    process_latest_display_frame(fake)
    assert len(fake._display_window.frames) == 1


def test_frame_sync_wait_keeps_fresh_camera_visible_for_thirty_seconds(monkeypatch):
    """Untrusted exposure time suppresses AR, never the live camera image."""
    rendered = []

    def render(image, segments, state, *args, **kwargs):
        rendered.append((state, int(image[0, 0, 0]), list(segments)))
        return image.copy()

    class ChangingTimestampedSource(ImageSource):
        def __init__(self):
            super().__init__()
            self.index = 0
            self.frame_timestamp_monotonic = None
            self.frame_timestamp_kind = ""

        def read(self):
            self.index += 1
            # Values never include black.  A black rendered frame therefore
            # proves that the Viewer replaced a successful camera read.
            value = 20 + self.index % 200
            return np.full_like(self.image, value)

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    fake._image_source = ChangingTimestampedSource()
    fake._image_input_kind = "camera_timestamped"
    fake._costmap_camera_sync_settings = CostmapCameraSyncSettings()
    fake._perception_frame_delay = PerceptionFrameDelay(
        delay_sec=0.12, max_age_sec=0.30
    )
    fake._writer = CountingWriter()

    # 600 frames is 30 seconds at the configured 20 fps.  Hardware exposure
    # metadata is deliberately unavailable for the whole run.
    for _ in range(600):
        viewer_node.ArPathViewerNode._tick(fake)

    assert fake._writer.frame_count == 600
    assert len(rendered) == 600
    assert all(state == "FRAME SYNC WAIT" for state, _, _ in rendered)
    assert all(pixel >= 20 for _, pixel, _ in rendered)
    assert all(not segments for _, _, segments in rendered)
    assert fake._perception_frame_delay.pending_count == 0


def test_async_camera_gap_keeps_last_gui_frame_without_faking_timestamp():
    class PendingSource(ImageSource):
        temporary_empty = True
        last_read_metrics = None
        frame_timestamp_monotonic = None
        frame_timestamp_kind = ""

        def read(self):
            return None

    fake = make_viewer()
    fake._image_source = PendingSource()
    fake._last_image_frame_timing = object()
    previous_timing = fake._last_image_frame_timing

    viewer_node.ArPathViewerNode._tick(fake)

    assert fake._last_image_frame_timing is previous_timing
    assert fake._writer.frames == []
    assert fake._display_frames.wait_for_new(0, 0.0)[1] is None


def test_exact_tf_wait_keeps_preview_then_recovers_same_synchronized_frame(monkeypatch):
    """A retained candidate cannot freeze preview and is used only after TF."""
    rendered = []

    def render(image, segments, state, *args, **kwargs):
        rendered.append((state, int(image[0, 0, 0]), list(segments)))
        return image.copy()

    class CurrentFrameSource(ImageSource):
        def read(self):
            return np.full_like(self.image, 90)

    class RetainedFrameDelay:
        def __init__(self):
            timing = SimpleNamespace(
                usable=True, reason="v4l2_monotonic_soe", stamp_sec=100.1,
                monotonic_finished_sec=10.0,
            )
            self.item = DelayedFrame(
                image=np.full((480, 640, 3), 30, np.uint8), timing=timing
            )
            self.pending_count = 1
            self.discarded = 0
            self.consumed = False

        def add(self, image, timing):
            pass

        def peek(self, now):
            return self.item

        def peek_latest_eligible(self, now):
            # A one-frame test double has no older frames to skip.
            # Preserve the original frame and timestamp.
            return self.peek(now)

        def consume(self, item):
            assert item is self.item
            self.consumed = True
            self.pending_count = 0
            return True

        def clear(self):
            pass

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    fake._image_source = CurrentFrameSource()
    fake._image_input_kind = "simulation"
    fake._costmap_camera_sync_settings = CostmapCameraSyncSettings()
    fake._perception_frame_delay = RetainedFrameDelay()
    fake._base_frame = "robot/base_footprint"
    tf_ready = [False]

    def transform_at_image_time(_self, points, _frame, _stamp):
        if not tf_ready[0]:
            raise RuntimeError("exact image-time TF has not arrived")
        return np.asarray(points, dtype=np.float64)

    monkeypatch.setattr(
        viewer_node.ArPathViewerNode,
        "_points_in_base_at",
        transform_at_image_time,
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (4.0, 0.0, 0.0)))
    )

    viewer_node.ArPathViewerNode._tick(fake)

    assert rendered[-1] == ("FRAME SYNC WAIT", 90, [])
    assert not fake._perception_frame_delay.consumed

    tf_ready[0] = True
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1][0] == "ACTIVE"
    assert rendered[-1][1] == 30
    assert rendered[-1][2]
    assert fake._perception_frame_delay.consumed


def test_delayed_image_uses_only_path_generation_available_at_capture(monkeypatch):
    rendered = []

    def render(image, segments, state, *args, **kwargs):
        rendered.append((
            state, int(image[0, 0, 0]), list(segments), kwargs.get("detail", "")
        ))
        return image.copy()

    class ImageTimeDelay:
        def __init__(self):
            timing = SimpleNamespace(
                usable=True, reason="v4l2_monotonic_soe", stamp_sec=100.5,
                monotonic_finished_sec=10.0,
            )
            self.item = DelayedFrame(
                image=np.full((480, 640, 3), 30, np.uint8), timing=timing
            )
            self.pending_count = 1
            self.discarded = 0

        def add(self, image, timing):
            pass

        def peek(self, now):
            return self.item

        def peek_latest_eligible(self, now):
            # A one-frame test double has no older frames to skip.
            # Preserve the original frame and timestamp.
            return self.peek(now)

        def consume(self, item):
            self.pending_count = 0
            return True

        def clear(self):
            self.pending_count = 0

    monkeypatch.setattr(viewer_node, "render_frame", render)
    monkeypatch.setattr(
        viewer_node.ArPathViewerNode, "_points_in_base_at",
        lambda self, points, frame, stamp: np.asarray(points, np.float64),
    )
    fake = make_viewer()
    ros_now = [100.0]
    fake._ros_now_sec = lambda: ros_now[0]
    fake._image_input_kind = "simulation"
    fake._perception_frame_delay = ImageTimeDelay()
    fake._costmap_camera_sync_settings = CostmapCameraSyncSettings()
    fake._base_frame = "robot/base_footprint"
    fake._waypoint_progress_gate.update(
        reference_follower_message(stamp=100.0), 100.0, 0
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 0.0, 0.0), (4.0, 0.0, 0.0)), stamp=99.9)
    )
    old = fake._path_store.snapshot()
    ros_now[0] = 101.0
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((1.0, 1.0, 0.0), (4.0, 1.0, 0.0)), stamp=100.9)
    )
    fake._localization.observe(
        AmclObservation(
            0.0, 0.0, 0.0, tuple(np.eye(6).ravel() * 0.01), "map", 101.0
        ),
        101.0,
    )

    viewer_node.ArPathViewerNode._tick(fake)

    assert fake._path_store.snapshot().generation > old.generation
    assert rendered[-1][0] == "ACTIVE"
    assert rendered[-1][1] == 30
    assert rendered[-1][2], rendered[-1]
    assert "path_time=image_history" in rendered[-1][3]


def test_camera_read_failure_never_replays_a_buffered_delayed_frame(monkeypatch):
    rendered = []

    class FailedSource(ImageSource):
        def read(self):
            return None

    class OldFrameDelay:
        pending_count = 1
        discarded = 0

        def __init__(self):
            self.cleared = False

        def clear(self):
            self.cleared = True
            self.pending_count = 0

        def peek(self, _now):
            raise AssertionError("a failed current read must not replay old pixels")

    def render(image, segments, state, *args, **kwargs):
        rendered.append((state, int(np.max(image)), list(segments)))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    fake._image_source = FailedSource()
    fake._image_input_kind = "camera_timestamped"
    fake._costmap_camera_sync_settings = CostmapCameraSyncSettings()
    fake._perception_frame_delay = OldFrameDelay()

    viewer_node.ArPathViewerNode._tick(fake)

    assert fake._perception_frame_delay.cleared
    assert rendered[-1] == ("CAMERA UNAVAILABLE", 0, [])


def test_frame_sync_wait_live_preview_is_recorded_at_twenty_fps(
    monkeypatch, tmp_path
):
    class ChangingTimestampedSource(ImageSource):
        def __init__(self):
            super().__init__()
            self.index = 0
            self.frame_timestamp_monotonic = None
            self.frame_timestamp_kind = ""

        def read(self):
            self.index += 1
            frame = np.full_like(self.image, 35 + self.index)
            cv2.circle(frame, (40 + self.index * 5, 260), 14, (220, 180, 60), -1)
            return frame

    # Keep this test about the Viewer pipeline, not text rasterization.
    monkeypatch.setattr(
        viewer_node,
        "render_frame",
        lambda image, segments, state, *args, **kwargs: image.copy(),
    )
    fake = make_viewer()
    fake._image_source = ChangingTimestampedSource()
    fake._image_input_kind = "camera_timestamped"
    fake._costmap_camera_sync_settings = CostmapCameraSyncSettings()
    fake._perception_frame_delay = PerceptionFrameDelay(
        delay_sec=0.12, max_age_sec=0.30
    )
    output = tmp_path / "sync_wait_preview.mp4"
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 480)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 writer is unavailable")
    fake._writer = writer

    for _ in range(40):
        viewer_node.ArPathViewerNode._tick(fake)
    writer.release()
    fake._writer = None

    capture = cv2.VideoCapture(str(output))
    assert capture.isOpened()
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(20.0, abs=0.1)
    decoded = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded.append(frame)
    capture.release()
    assert len(decoded) == 40
    assert all(float(frame.mean()) > 20.0 for frame in decoded)
    assert not np.array_equal(decoded[0], decoded[-1])


def test_ui_state_changes_are_applied_to_the_next_complete_frame(monkeypatch):
    debug_values = []

    def render(image, segments, state, *args, **kwargs):
        debug_values.append(kwargs.get("debug_overlay"))
        return image.copy()

    monkeypatch.setattr(viewer_node, "render_frame", render)
    fake = make_viewer()
    fake._display = True
    fake._display_window = RecordingDisplayWindow(ord("d"))
    fake._log_gui = RecordingLogGui()

    viewer_node.ArPathViewerNode._tick(fake)
    process_latest_display_frame(fake)
    assert debug_values[-1] is False

    fake._display_window.key_code = -1
    viewer_node.ArPathViewerNode._tick(fake)
    process_latest_display_frame(fake, after_sequence=1)
    assert debug_values[-1] is True


def test_resource_release_is_rejected_off_main_thread():
    fake = make_viewer()
    fake._display = True
    fake._display_window = RecordingDisplayWindow()
    failures = []

    def release_on_worker():
        try:
            viewer_node.ArPathViewerNode._release_resources(fake)
        except RuntimeError as exc:
            failures.append(str(exc))

    worker = threading.Thread(target=release_on_worker)
    worker.start()
    worker.join()

    assert failures == ["Viewer GUI operation must run on the main thread"]
    assert fake._resources_released is False
    assert fake._image_source.close_count == 0
    assert fake._writer.release_count == 0
    assert fake._display_window.close_count == 0

    viewer_node.ArPathViewerNode._release_resources(fake)
    assert fake._image_source.close_count == 1
    assert fake._writer is None
    assert fake._display_window.close_count == 1


@pytest.mark.parametrize(("target_fps", "frame_count"), ((20.0, 20), (30.0, 30)))
def test_main_thread_ui_pumps_each_new_frame_while_worker_produces(
    monkeypatch, target_fps, frame_count
):
    fake = make_viewer()
    fake.context = object()
    fake._display = True
    fake._display_window = RecordingDisplayWindow()
    fake._log_gui = RecordingLogGui()
    fake._target_fps = target_fps
    fake._display_period_sec = 1.0 / target_fps
    executor_done = threading.Event()
    producer_errors = []

    monkeypatch.setattr(viewer_node.rclpy, "ok", lambda context=None: True)

    def produce():
        try:
            for value in range(frame_count):
                fake._display_frames.publish(
                    np.full((480, 640, 3), value, np.uint8)
                )
                deadline = __import__("time").monotonic() + 0.5
                while (
                    len(fake._display_window.frames) <= value
                    and __import__("time").monotonic() < deadline
                ):
                    __import__("time").sleep(0.001)
                if len(fake._display_window.frames) <= value:
                    raise TimeoutError("main-thread display did not consume frame")
        except Exception as exc:  # pragma: no cover - asserted below
            producer_errors.append(exc)
        finally:
            executor_done.set()

    producer = threading.Thread(target=produce)
    producer.start()
    viewer_node.ArPathViewerNode.run_main_thread_ui(fake, executor_done)
    producer.join(timeout=1.0)

    assert not producer.is_alive()
    assert producer_errors == []
    # A timeout may intentionally repaint the most recent frame to keep the
    # HighGUI event loop responsive even when the producer has a small gap.
    assert len(fake._display_window.frames) >= frame_count
    assert set(fake._display_window.thread_ids) == {threading.get_ident()}
    assert int(fake._display_window.frames[-1][0, 0, 0]) == frame_count - 1


def test_localization_tf_requires_a_fresh_timestamp():
    fake = make_viewer()
    fake._base_frame = "robot/base_footprint"
    fake._ros_now_sec = lambda: 100.0

    class Buffer:
        stamp = 100.0

        def lookup_transform(self, *args, **kwargs):
            seconds = int(self.stamp)
            return SimpleNamespace(
                header=SimpleNamespace(
                    stamp=SimpleNamespace(
                        sec=seconds,
                        nanosec=int((self.stamp - seconds) * 1e9),
                    )
                ),
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=0.0, y=0.0),
                    rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                ),
            )

    fake._tf_buffer = Buffer()
    available, detail, pose = viewer_node.ArPathViewerNode._check_localization_tf(fake)
    assert available
    assert detail == ""
    assert pose == (0.0, 0.0, 0.0)

    fake._tf_buffer.stamp = 90.0
    available, detail, pose = viewer_node.ArPathViewerNode._check_localization_tf(fake)
    assert not available
    assert "TF stale" in detail
    assert pose is None


def test_shutdown_uses_try_shutdown(monkeypatch):
    calls = []
    monkeypatch.setattr(viewer_node.rclpy, "try_shutdown", lambda: calls.append(True))
    viewer_node.shutdown_ros_context()
    assert calls == [True]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg unavailable")
@pytest.mark.parametrize('bitrate', (1500000, 3000000))
def test_viewer_recording_factory_uses_fragmented_mp4_and_logs_contract(tmp_path, bitrate):
    values = {
        "recording_backend": "fragmented_mp4",
        "recording_ffmpeg_binary": "ffmpeg",
        "recording_fragment_duration_sec": 0.5,
        "recording_fsync_interval_sec": 0.25,
        "recording_shutdown_timeout_sec": 3.0,
        "recording_mpeg4_bitrate_bps": bitrate,
    }
    records = []
    fake = SimpleNamespace(
        _intrinsics=SimpleNamespace(width=64, height=48),
        _str=lambda name: str(values[name]),
        _float=lambda name: float(values[name]),
        _int=lambda name: int(values[name]),
        _log_info=lambda message: records.append(("info", message)),
        _log_error=lambda message: records.append(("error", message)),
    )
    destination = tmp_path / "viewer.mp4"
    writer = viewer_node.ArPathViewerNode._make_writer(
        fake, str(destination), 20.0
    )
    assert writer is not None
    for value in range(15):
        assert writer.write(np.full((48, 64, 3), value, np.uint8))
        time.sleep(0.05)
    writer.release()
    assert writer.finalized
    assert any(
        level == "info" and "backend=ffmpeg_fragmented_mp4" in message
        and f"bitrate_bps={bitrate}" in message
        for level, message in records
    )
    capture = cv2.VideoCapture(str(destination))
    assert capture.isOpened()
    assert capture.read()[0]
    capture.release()


def test_viewer_recording_factory_disables_only_recording_without_ffmpeg(tmp_path):
    values = {
        "recording_backend": "fragmented_mp4",
        "recording_ffmpeg_binary": "missing-koko-ffmpeg",
        "recording_fragment_duration_sec": 1.0,
        "recording_fsync_interval_sec": 2.0,
        "recording_shutdown_timeout_sec": 3.0,
        "recording_mpeg4_bitrate_bps": 3000000,
    }
    records = []
    fake = SimpleNamespace(
        _intrinsics=SimpleNamespace(width=64, height=48),
        _str=lambda name: str(values[name]),
        _float=lambda name: float(values[name]),
        _int=lambda name: int(values[name]),
        _log_info=lambda message: records.append(("info", message)),
        _log_error=lambda message: records.append(("error", message)),
    )
    writer = viewer_node.ArPathViewerNode._make_writer(
        fake, str(tmp_path / "missing.mp4"), 20.0
    )
    assert writer is None
    assert any(
        level == "error" and "AR display continues without recording" in message
        for level, message in records
    )


def test_term_and_hup_handlers_only_request_main_thread_shutdown():
    fake = SimpleNamespace(_shutdown_requested=False)
    previous = viewer_node.install_termination_signal_handlers(fake)
    try:
        hup_handler = viewer_node.signal.getsignal(viewer_node.signal.SIGHUP)
        assert callable(hup_handler)
        hup_handler(viewer_node.signal.SIGHUP, None)
        assert fake._shutdown_requested
        assert fake._termination_signal_reason == "SIGHUP"
        # A later signal cannot replace the original diagnostic reason and no
        # writer/resource release is attempted from either signal callback.
        term_handler = viewer_node.signal.getsignal(viewer_node.signal.SIGTERM)
        term_handler(viewer_node.signal.SIGTERM, None)
        assert fake._termination_signal_reason == "SIGHUP"
    finally:
        viewer_node.restore_termination_signal_handlers(previous)
    for signum, handler in previous.items():
        assert viewer_node.signal.getsignal(signum) == handler


def test_unverified_finished_does_not_render_route_complete(monkeypatch):
    """An activity=9 event alone must not activate the completion card."""
    rendered = []

    def record(image, segments, state, *args, **kwargs):
        rendered.append((state, kwargs.get('navigation_status', ''),
                         kwargs.get('travel_distance_status', '')))
        return image.copy()

    monkeypatch.setattr(viewer_node, 'render_frame', record)
    fake = make_viewer()
    finished = reference_follower_message(
        index=8, number=10, generation=10, activity=9, allowed=False,
    )
    viewer_node.ArPathViewerNode._on_reference_follower_state(fake, finished)
    assert fake._route_completion is None
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1][1] != 'ROUTE COMPLETE'
    assert rendered[-1][2] == ''


def test_mismatched_finished_generation_never_renders_complete(monkeypatch):
    """A final goal from another generation cannot complete this route."""
    rendered = []

    def record(image, segments, state, *args, **kwargs):
        rendered.append(kwargs.get('navigation_status', ''))
        return image.copy()

    monkeypatch.setattr(viewer_node, 'render_frame', record)
    fake = make_viewer()
    navigating = reference_follower_message(
        index=7, number=10, generation=10, activity=1, allowed=True,
    )
    viewer_node.ArPathViewerNode._on_reference_follower_state(fake, navigating)
    wrong_finished = reference_follower_message(
        index=8, number=10, generation=11, activity=9, allowed=False,
    )
    viewer_node.ArPathViewerNode._on_reference_follower_state(fake, wrong_finished)
    assert fake._route_completion is None
    viewer_node.ArPathViewerNode._tick(fake)
    assert rendered[-1] != 'ROUTE COMPLETE'


def test_verified_follower_and_real_plan_feed_mission_hud(monkeypatch):
    calls = []

    def record(image, segments, state, *args, **kwargs):
        calls.append(kwargs)
        return image.copy()

    monkeypatch.setattr(viewer_node, 'render_frame', record)
    fake = make_viewer()
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(
            index=2, number=12, generation=4, activity=1, allowed=True,
        ),
    )
    viewer_node.ArPathViewerNode._on_path(
        fake, path_message(((0.1, 0.0, 0.0), (1.4, 0.0, 0.0)))
    )
    viewer_node.ArPathViewerNode._tick(fake)
    mission = calls[-1]['mission_display']
    # The Viewer joined at index 2, so earlier waypoints are not falsely
    # claimed as observed passes.
    assert mission.passed == 0
    assert mission.total == 6
    assert mission.next_number == 12
    assert mission.next_distance_m is not None


def test_person_search_ui_uses_dedicated_actual_worker_topic_state():
    fake = type('Fake', (), {})()
    fake._person_search_state_lock = threading.Lock()
    fake._person_search_active = False
    messages = []
    fake._log_info = messages.append
    fake._str = lambda _key: '/koko/person_search/active'
    fake.get_publishers_info_by_topic = lambda _topic: [SimpleNamespace(
        node_name='camera_all_in_one_person_search', node_namespace='/',
        topic_type='std_msgs/msg/Bool')]
    now = viewer_node.time.time_ns()
    viewer_node.ArPathViewerNode._on_person_search_active(
        fake, SimpleNamespace(data=True),
        {'source_timestamp': now - 1_000_000, 'received_timestamp': now},
    )
    assert fake._person_search_active is True
    assert messages == ['person_search_ui active=true']


@pytest.mark.parametrize('sync_wait', (False, True))
def test_measured_stop_reaches_recorded_pixels_even_without_image_tf(sync_wait):
    from ar_path_viewer.operator_ui import OperatorUiRenderer, StopMotionGate

    clock = [100.0]
    fake = make_viewer(clock=lambda: clock[0])
    fake._operation_mode = 'autonomous'
    fake._stop_motion_gate = StopMotionGate(clock=lambda: clock[0])
    fake._stop_observation_lock = threading.RLock()
    fake._stop_rx_count = fake._stop_fresh_count = 0
    fake._stop_last_age = fake._stop_last_stamp = None
    fake._stop_last_input = 'waiting_for_odometry'
    fake._str = lambda name: 'robot/odom' if name == 'rotation_odom_frame' else 'map'
    fake._ros_now_sec = lambda: clock[0]
    viewer_node.ArPathViewerNode._on_reference_follower_state(
        fake, reference_follower_message(stamp=clock[0])
    )
    assert fake._mission_started_monotonic is not None
    for stamp, x in ((99.7, 0.0), (99.8, 0.1), (99.9, 0.2)):
        fake._session_distance_meter.observe(x, 0.0, stamp)
    if sync_wait:
        fake._image_source.frame_timestamp_monotonic = None
        fake._image_source.frame_timestamp_kind = ''
        fake._image_input_kind = 'camera_timestamped'
        fake._costmap_camera_sync_settings = CostmapCameraSyncSettings()
        fake._perception_frame_delay = PerceptionFrameDelay(
            delay_sec=0.12, max_age_sec=0.30,
        )

    def send(t, *, vx=0.0, vy=0.0, wz=0.0, age=0.02, frame='robot/odom'):
        clock[0] = t
        msg = viewer_node.Odometry()
        msg.header.frame_id = frame
        stamp = int(round((t - age) * 1e9))
        msg.header.stamp.sec = stamp // 1_000_000_000
        msg.header.stamp.nanosec = stamp % 1_000_000_000
        msg.twist.twist.linear.x = vx
        msg.twist.twist.linear.y = vy
        msg.twist.twist.angular.z = wz
        viewer_node.ArPathViewerNode._on_stop_odom(fake, msg)

    for t in (100.0, 100.2, 100.4, 100.6):
        send(t)
    display, observed = viewer_node.ArPathViewerNode._stop_display_for_frame(fake)
    assert observed and display.elapsed_sec == pytest.approx(0.6)
    assert display.odom_distance_m == pytest.approx(0.2)
    viewer_node.ArPathViewerNode._tick(fake)
    if sync_wait:
        assert fake._diagnostics.current_state == 'FRAME SYNC WAIT'
    expected = np.zeros((480, 640, 3), np.uint8)
    OperatorUiRenderer().draw_mission(expected, None, display)
    roi = np.s_[349:397, 8:338]
    assert np.count_nonzero(expected[roi]) > 500
    assert np.array_equal(fake._writer.frames[-1][roi], expected[roi])

    # Physical rotation, lateral motion, stale samples and wrong frames must
    # never generate a stop card. A genuine stationary episode can restart.
    for t, kwargs in ((100.7, {'wz': 0.4}), (100.8, {'vy': 0.2}),
                      (100.9, {'age': 0.6}), (101.0, {'frame': 'map'})):
        send(t, **kwargs)
        assert viewer_node.ArPathViewerNode._stop_display_for_frame(fake) == (None, False)
    viewer_node.ArPathViewerNode._tick(fake)
    assert not np.array_equal(fake._writer.frames[-1][roi], expected[roi])
    for t in (101.1, 101.3, 101.5, 101.7):
        send(t)
    assert viewer_node.ArPathViewerNode._stop_display_for_frame(fake)[0] is not None
    clock[0] = 102.1
    assert viewer_node.ArPathViewerNode._stop_display_for_frame(fake) == (None, False)


def test_transport_wait_between_frames_retires_old_large_warning_candidate():
    from ar_path_viewer.navigation_notice import NavigationNoticeGate
    fake = make_viewer()
    fake._handoff_follower_name = 'koko_waypoint_follower'
    fake._navigation_notice = NavigationNoticeGate()
    fake._ros_now_sec = lambda: 100.0
    cls = viewer_node.ArPathViewerNode
    cls._on_reference_follower_state(fake, reference_follower_message())
    context = ('a' * 64, 8, 4, 1, 21)
    abort = '[WP:21] Nav2 aborted the waypoint: error_code=208 error_msg='
    fake._ros_now_sec = lambda: 100.1
    log = SimpleNamespace(name='koko_waypoint_follower', msg=abort, level=40,
                          stamp=SimpleNamespace(sec=100, nanosec=100000000))
    cls._on_follower_log(fake, log)
    assert fake._navigation_notice.failure_snapshot(context) is not None
    # No render occurs during loss and subsequent recovery of the parameter link.
    fake._ros_now_sec = lambda: 100.2
    cls._on_reference_follower_state(fake, reference_follower_message(
        stamp=100.2, activity=0, allowed=False))
    assert fake._navigation_notice.failure_snapshot(context) is None
    # A new abort arriving during the unverified wait remains a small notice.
    fake._ros_now_sec = lambda: 100.3
    log.stamp.nanosec = 300000000
    cls._on_follower_log(fake, log)
    assert fake._navigation_notice.failure_snapshot(context) is None
    assert fake._navigation_notice.snapshot(context)[0][1] == 'PLANNER FAILED'
    fake._ros_now_sec = lambda: 100.4
    cls._on_reference_follower_state(fake, reference_follower_message(
        stamp=100.4, activity=8, allowed=False))
    assert fake._navigation_notice.failure_snapshot(context) is None
    assert fake._route_completion is None


def test_verified_arrivals_survive_skips_and_freeze_in_result():
    from ar_path_viewer.result_display import ArrivalEvidence

    fake = make_viewer()
    fake._arrival_evidence = ArrivalEvidence()
    fake._handoff_follower_name = 'koko_waypoint_follower'
    now = [100.0]
    fake._ros_now_sec = lambda: now[0]

    def state(index, generation, number, activity=1, allowed=True):
        viewer_node.ArPathViewerNode._on_reference_follower_state(
            fake, reference_follower_message(stamp=now[0], index=index,
                                             generation=generation, number=number,
                                             activity=activity, allowed=allowed),
        )

    def notice(text, level):
        sec = int(now[0])
        viewer_node.ArPathViewerNode._on_follower_log(
            fake, SimpleNamespace(name='koko_waypoint_follower', msg=text,
                                  level=level, stamp=SimpleNamespace(
                                      sec=sec, nanosec=int((now[0] - sec) * 1e9))),
        )

    state(5, 20, 25)
    now[0] = 100.125
    notice('[WP:25] threshold reached at 0.30 m', 20)
    now[0] = 100.25
    state(6, 21, 26)
    now[0] = 100.375
    notice('[WP:26] Skipping failed waypoint and continuing to next waypoint '
           '(stop_on_failure=false)', 30)
    now[0] = 100.5
    state(7, 22, 27)
    now[0] = 100.625
    state(8, 22, 27, activity=9, allowed=False)
    result = fake._route_completion
    assert result['total'] == 3
    assert result['reached'] == 2 and result['reached_exact']
    now[0] = 101.0
    state(0, 23, 20)
    assert fake._route_completion is None
    assert fake._arrival_evidence.summary(('a' * 64, 8)).reached == 0
    assert result['reached'] == 2

def test_audit_stage2_person_search_rejects_old_ambiguous_and_reordered_samples(monkeypatch):
    fake = SimpleNamespace(
        _person_search_state_lock=threading.Lock(), _person_search_active=False,
        _person_search_last_source_ns=-1, _log_info=lambda _msg: None,
        _str=lambda _key: '/koko/person_search/active',
    )
    endpoint = SimpleNamespace(node_name='camera_all_in_one_person_search',
                               node_namespace='/', topic_type='std_msgs/msg/Bool')
    endpoints = [endpoint]
    fake.get_publishers_info_by_topic = lambda _topic: endpoints
    wall = 100_000_000_000
    monkeypatch.setattr(viewer_node.time, 'time_ns', lambda: wall)
    monkeypatch.setattr(viewer_node.time, 'monotonic', lambda: 20.0)
    def emit(active, ns):
        viewer_node.ArPathViewerNode._on_person_search_active(
            fake, SimpleNamespace(data=active),
            {'source_timestamp': ns, 'received_timestamp': wall})
    emit(True, wall - 2_000_000_000)
    assert not fake._person_search_active
    emit(True, wall - 400_000_000)
    assert fake._person_search_active
    assert fake._person_search_active_received_monotonic == pytest.approx(19.6)
    emit(False, wall - 300_000_000)
    emit(True, wall - 400_000_000)
    assert not fake._person_search_active
    endpoints.append(endpoint)
    emit(True, wall - 200_000_000)
    assert not fake._person_search_active
    endpoints.pop()
    emit(True, wall - 100_000_000)
    assert fake._person_search_active
