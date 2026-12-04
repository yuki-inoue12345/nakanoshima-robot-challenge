"""ROS 2 viewer node. This node creates subscriptions only, never publishers."""

import math
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import signal
import threading
import time
import traceback

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMessage
from rcl_interfaces.msg import Log
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from robotbase_waypoint_interfaces.msg import (
    ReferencePathState,
    WaypointFollowerState,
)
from tf2_ros import Buffer, TransformListener
from std_msgs.msg import Bool, String

from .camera_model import CameraUndistorter
from .costmap_overlay import (
    CostmapCameraSyncSettings,
    CostmapOverlaySettings,
    CostmapStore,
    CostmapTransformQueue,
    CostmapVisualDisplay,
    CostmapVisualHold,
    SynchronizedCostmap,
    align_costmap_to_image_time,
    estimate_image_frame_timing,
    project_costmap_points,
)
from .costmap_ready_history import CostmapReadyHistory
from .costmap_path_sync import (
    capture_costmap_path,
    check_costmap_path_pair,
    follower_goal_identity,
)
from .async_video_writer import AsyncPacedVideoWriter
from .fragmented_mp4_writer import FragmentedMp4Writer
from .costmap_alerts import (
    CostmapAlert,
    CostmapAlertGate,
    CostmapAlertHistoryGate,
    CostmapAlertSettings,
    evaluate_path_cost_alert,
    evaluate_forward_cost_alert,
    evaluate_robot_proximity_alert,
    prepare_costmap_alert_inputs,
)
from .costmap_explanation import (
    CostmapExplanationSettings,
    explain_costmap_and_path,
)
from .costmap_minimap import CostmapMinimap
from .diagnostics import DiagnosticReporter
from .display_dispatch import LatestDisplayFrame
from .display_window import (
    ACTION_COPY_LOG,
    ACTION_TOGGLE_ROBOT_VIEW,
    ACTION_VIEW_LOG,
    DisplayWindowClosed,
    DisplayWindow,
)
from .image_source import SimulationSource, make_image_source
from .guidance_stability import GuidanceStabilityGate
from .latest_image_source import LatestImageSource
from .ros_image_source import RosLatestImageSource
from .shared_image_source import ENV_PATH, SharedLatestImageSource
from .log_gui import LogGui
from .localization_loss import LocalizationLossGate
from .localization_monitor import (
    LocalizationMonitor,
    LocalizationThresholds,
    LocalizationWarningGate,
    amcl_message_to_observation,
)
from .offscreen_guidance import GuidanceSettings, OffscreenGuidance
from .rotation_motion import OdomRotationMotionGate, RotationMotionGate
from .odometry_distance import (
    OdomTravelDistanceMeter,
    SessionOdomTravelDistanceMeter,
)
from .path_adapter import PathStore, path_message_to_array
from .path_transition import PathTransitionGate
from .perception_frame_delay import PerceptionFrameDelay
from .projection import (
    DEFAULT_CAMERA_Y_M,
    CameraIntrinsics,
    CameraMount,
    ground_plane_view,
)
from .reference_path import ReferencePathGate
from .route_destination import destination_from_reference_state
from .handoff_notice import HandoffNoticeGate
from .mission_failure import FailureResult, NavigationFailureDisplayGate
from .navigation_notice import NavigationNoticeGate
from .result_display import ArrivalEvidence, CompletionMotionGate
from .elevator_observation import (
    ElevatorObservation, TOPIC as ELEVATOR_STATE_TOPIC, elevator_source_gid,
    message_timing,
)
from .crosswalk_wait import CrosswalkWaitGate
from .rendering import render_frame
from .session_log import SessionLog, resolve_session_paths
from .tf_adapter import transform_message_points
from .viewer_logic import PathDisplayGeometry, evaluate_path_state
from .waypoint_progress import WaypointProgressGate
from .operator_ui import (
    MissionDisplay,
    LocalizationStatusGate,
    ReplanningDisplayGate,
    StopDisplay,
    StopMotionGate,
)


class ArPathViewerNode(Node):
    def __init__(self) -> None:
        super().__init__("ar_path_viewer")
        self._shutdown_requested = False
        self._resources_released = False
        self._main_thread_id = threading.get_ident()
        self._ui_state_lock = threading.Lock()
        self._robot_view_expanded = False
        self._display_frames = LatestDisplayFrame()
        defaults = {
            # Selected explicitly by the camera owner wrapper, never inferred
            # from Launcher2 / Nav2 / Follower availability.
            "operation_mode": "autonomous",
            "path_topic": "/plan",
            "amcl_pose_topic": "/amcl_pose",
            "base_frame": "robot/base_footprint",
            "localization_global_frame": "map",
            "path_timeout_sec": 6.5,
            # Kept off until Phase 4 verifies production keepout/costmap parity.
            "reference_path_enabled": False,
            "reference_path_state_topic": "/ar/reference_path_state",
            "map_selection_state_topic": "",
            "reference_follower_state_topic": "/waypoint_follower/reference_state",
            "reference_path_timeout_sec": 6.5,
            "reference_follower_timeout_sec": 2.5,
            "person_search_active_topic": "/koko/person_search/active",
            "waypoint_distance_enabled": True,
            # Read-only perception overlay. Production remains opt-in until
            # the NUC topic contract and real C920 alignment are verified.
            "perception_costmap_enabled": False,
            # Review-only; keep exact-TF Costmap samples older than C920.
            "perception_costmap_camera_history_enabled": False,
            "perception_minimap_visual_hold_sec": 1.0,
            # Hide rarely visible floor dots only; keep Costmap sensing,
            # explanatory notices, and ROBOT VIEW independent.
            "perception_costmap_camera_overlay_enabled": False,
            "perception_costmap_topic": "/local_costmap/costmap",
            "perception_costmap_timeout_sec": 1.5,
            "perception_costmap_stamp_max_age_sec": 1.5,
            "perception_costmap_future_tolerance_sec": 0.5,
            "perception_costmap_tf_max_age_sec": 1.5,
            "perception_costmap_high_cost_min": 60,
            "perception_costmap_lethal_cost_min": 100,
            "perception_costmap_max_points_per_class": 450,
            "perception_costmap_max_grid_width_cells": 512,
            "perception_costmap_max_grid_height_cells": 512,
            "perception_costmap_max_grid_cells": 65536,
            "perception_costmap_plane_height_m": 0.02,
            "perception_costmap_tf_wait_timeout_sec": 1.5,
            "perception_costmap_max_pending_messages": 8,
            # OpenCV supplies no hardware exposure timestamp for the C920.
            # These conservative host-time and robot-motion limits therefore
            # gate all Costmap-derived camera overlays.
            "perception_camera_sync_max_age_sec": 0.40,
            "perception_camera_sync_max_capture_duration_sec": 0.12,
            "perception_camera_sync_max_frame_transport_age_sec": 0.12,
            "perception_camera_sync_max_translation_m": 0.20,
            "perception_camera_sync_max_rotation_deg": 15.0,
            "perception_camera_sync_clock_tolerance_sec": 0.02,
            "perception_camera_sync_future_tolerance_sec": 0.02,
            "perception_camera_sync_exact_tf_tolerance_sec": 0.005,
            # Default preserves the established exact-time delayed mode.
            # Review profiles may opt out to keep newest C920 video direct.
            "perception_camera_frame_delay_enabled": True,
            # Review-only: let the image-time TF arrive without blocking ROS.
            "perception_camera_frame_delay_sec": 0.12,
            "perception_camera_frame_max_age_sec": 0.30,
            "perception_costmap_alpha": 0.42,
            "perception_costmap_radius_px": 2,
            # Display-only continuation of a previously exact-time projection.
            # It never feeds alerts, explanations, or top-down analysis.
            "perception_costmap_visual_hold_sec": 0.30,
            "perception_minimap_enabled": False,
            "perception_minimap_size_px": 142,
            "perception_minimap_range_m": 3.0,
            "perception_alert_enabled": False,
            "perception_alert_path_corridor_width_m": 0.35,
            "perception_alert_nearby_lethal_distance_m": 0.30,
            "perception_alert_robot_half_length_m": 0.30,
            "perception_alert_robot_half_width_m": 0.29,
            # Longer verification: a frame of inflation is not a warning.
            "perception_alert_confirm_sec": 0.85,
            "perception_alert_forward_confirm_sec": 1.25,
            "perception_alert_forward_max_m": 1.50,
            "perception_alert_forward_half_width_m": 0.30,
            "perception_alert_forward_min_cost": 85,
            "perception_alert_forward_min_cells": 3,
            "perception_alert_release_sec": 0.40,
            "perception_explanation_enabled": False,
            "perception_explanation_forward_min_m": 0.40,
            "perception_explanation_forward_max_m": 2.50,
            "perception_explanation_center_half_width_m": 0.45,
            "perception_explanation_side_outer_width_m": 1.20,
            "perception_explanation_maximum_unknown_fraction": 0.25,
            "perception_explanation_low_cost_max_fraction": 0.08,
            "perception_explanation_blocked_lethal_fraction": 0.03,
            "perception_explanation_side_cost_min_fraction": 0.08,
            "perception_explanation_side_cost_difference": 0.04,
            "perception_explanation_minimum_region_cells": 80,
            "localization_pose_timeout_sec": 3.0,
            "localization_stamp_max_age_sec": 3.0,
            "localization_future_tolerance_sec": 1.5,
            "localization_tf_max_age_sec": 3.0,
            "localization_max_position_stddev_m": 0.75,
            "localization_max_yaw_stddev_rad": 0.75,
            "localization_jump_distance_m": 1.5,
            "localization_jump_yaw_rad": 1.2,
            "localization_max_linear_speed_mps": 1.5,
            "localization_max_angular_speed_radps": 2.0,
            "localization_stationary_hold_distance_m": 0.5,
            "localization_stationary_hold_yaw_rad": 0.5,
            "localization_recovery_samples": 1,
            "localization_recovery_sec": 2.0,
            "localization_warning_history_sec": 10.0,
            "width": 640,
            "height": 480,
            "fx": 525.0,
            "fy": 525.0,
            "cx": 319.5,
            "cy": 239.5,
            "camera_undistort": False,
            "camera_undistort_alpha": 0.0,
            "camera_distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
            "camera_x": 0.20,
            "camera_y": DEFAULT_CAMERA_Y_M,
            "camera_z": 0.6967,
            "camera_yaw_deg": 0.0,
            "camera_pitch_up_deg": 7.5,
            "camera_roll_deg": 0.0,
            "near_clip_m": 0.10,
            "path_display_mode": "elevated",
            "path_display_height_m": 0.50,
            "calibration_profile_label": "",
            "offscreen_guidance_enabled": True,
            "offscreen_guidance_lookahead_m": 1.5,
            "offscreen_guidance_min_remaining_m": 0.6,
            "offscreen_guidance_near_goal_m": 0.6,
            "offscreen_guidance_max_path_start_distance_m": 1.0,
            "offscreen_guidance_straight_angle_deg": 15.0,
            "offscreen_guidance_max_bearing_deg": 80.0,
            "offscreen_guidance_max_bearing_change_deg": 65.0,
            "guidance_require_follower_state": True,
            "guidance_direction_hold_sec": 0.35,
            "rotation_guidance_enabled": False,
            "rotation_odom_topic": "/odom/filtered",
            "rotation_odom_frame": "robot/odom",
            "final_waypoint_follower_node_name": "koko_waypoint_follower",
            "path_change_hold_sec": 0.35,
            "path_change_max_displacement_m": 0.60,
            "path_change_max_heading_deg": 35.0,
            "path_overlay_alpha": 0.82,
            "debug_overlay_default": False,
            "guidance_line_b": 0,
            "guidance_line_g": 165,
            "guidance_line_r": 255,
            "line_b": 0,
            "line_g": 255,
            "line_r": 0,
            "line_thickness": 5,
            "reference_line_b": 255,
            "reference_line_g": 255,
            "reference_line_r": 0,
            "reference_line_thickness": 3,
            "reference_dash_px": 14.0,
            "reference_gap_px": 9.0,
            "image_input_type": "simulation",
            "image_input_uri": "",
            "display": False,
            "display_width": 960,
            "display_height": 720,
            "output_video": "",
            "fps": 20.0,
            # One-file crash-tolerant MP4. Completed one-second fragments do
            # not depend on a trailer written during normal shutdown.
            "recording_backend": "fragmented_mp4",
            "recording_fragment_duration_sec": 1.0,
            # Fragment commits make the file structurally recoverable; this
            # separate cadence limits exposure to the OS write cache.
            "recording_fsync_interval_sec": 2.0,
            "recording_shutdown_timeout_sec": 3.0,
            # Compact mp4v profile; retain fMP4, resolution, FPS and one thread.
            # Set 3000000 to recover the previous recording quality profile.
            "recording_mpeg4_bitrate_bps": 1500000,
            "recording_ffmpeg_binary": "ffmpeg",
            "diagnostic_logging": True,
            "diagnostic_log_interval_sec": 5.0,
            "log_output": "",
            "log_output_dir": "~/ar_navigation_project/outputs",
            "log_max_entries": 4000,
            "log_copy_max_chars": 100000,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        self._config_error = ""
        self._camera_error = ""
        self._operation_mode = "autonomous"
        self._log_copy_max_chars = max(2000, self._int("log_copy_max_chars"))
        log_max_entries = max(100, self._int("log_max_entries"))
        self._session_paths = resolve_session_paths(
            self._str("output_video"),
            self._str("log_output"),
            self._str("log_output_dir"),
        )
        self._session_log = SessionLog(self._session_paths.log, log_max_entries)
        self._log_gui = LogGui()
        try:
            self._operation_mode = self._str("operation_mode").strip()
            if self._operation_mode not in ("autonomous", "manual_mapping"):
                raise ValueError(
                    "operation_mode must be autonomous or manual_mapping"
                )
            self._source_intrinsics = CameraIntrinsics(
                width=self._int("width"), height=self._int("height"),
                fx=self._float("fx"), fy=self._float("fy"),
                cx=self._float("cx"), cy=self._float("cy"),
            )
            self._source_intrinsics.validate()
            self._undistorter = None
            self._intrinsics = self._source_intrinsics
            if self._bool("camera_undistort"):
                self._undistorter = CameraUndistorter(
                    self._source_intrinsics,
                    self._float_list("camera_distortion_coefficients"),
                    self._float("camera_undistort_alpha"),
                )
                self._intrinsics = self._undistorter.description.output_intrinsics
            self._mount = CameraMount(
                x=self._float("camera_x"), y=self._float("camera_y"),
                z=self._float("camera_z"), yaw_deg=self._float("camera_yaw_deg"),
                pitch_up_deg=self._float("camera_pitch_up_deg"),
                roll_deg=self._float("camera_roll_deg"),
            )
            self._mount.validate()
            self._near = self._float("near_clip_m")
            self._path_display_geometry = PathDisplayGeometry(
                mode=self._str("path_display_mode"),
                height_m=self._float("path_display_height_m"),
            )
            self._path_display_geometry.validate()
            self._calibration_profile_label = self._str(
                "calibration_profile_label"
            ).strip()
            if (
                len(self._calibration_profile_label) > 24
                or any(ord(character) < 32 for character in self._calibration_profile_label)
            ):
                raise ValueError(
                    "calibration_profile_label must be at most 24 printable characters"
                )
            self._path_store = PathStore(self._float("path_timeout_sec"))
            self._reference_gate = ReferencePathGate(
                timeout_sec=self._float("reference_path_timeout_sec"),
                follower_timeout_sec=self._float(
                    "reference_follower_timeout_sec"
                ),
                expected_frame=self._str("localization_global_frame"),
            )
            self._waypoint_progress_gate = WaypointProgressGate(
                timeout_sec=self._float("reference_follower_timeout_sec"),
                expected_frame=self._str("localization_global_frame"),
            )
            self._guidance_settings = GuidanceSettings(
                enabled=self._bool("offscreen_guidance_enabled"),
                lookahead_m=self._float("offscreen_guidance_lookahead_m"),
                min_remaining_m=self._float(
                    "offscreen_guidance_min_remaining_m"
                ),
                near_goal_m=self._float("offscreen_guidance_near_goal_m"),
                max_path_start_distance_m=self._float(
                    "offscreen_guidance_max_path_start_distance_m"
                ),
                straight_angle_deg=self._float(
                    "offscreen_guidance_straight_angle_deg"
                ),
                max_bearing_deg=self._float(
                    "offscreen_guidance_max_bearing_deg"
                ),
                max_bearing_change_deg=self._float(
                    "offscreen_guidance_max_bearing_change_deg"
                ),
            )
            self._guidance_settings.validate()
            self._guidance_stability = GuidanceStabilityGate(
                self._float("guidance_direction_hold_sec")
            )
            self._rotation_guidance_enabled = self._bool(
                "rotation_guidance_enabled"
            )
            self._path_transition_gate = PathTransitionGate(
                hold_sec=self._float("path_change_hold_sec"),
                max_displacement_m=self._float(
                    "path_change_max_displacement_m"
                ),
                max_heading_change_deg=self._float(
                    "path_change_max_heading_deg"
                ),
            )
            self._path_alpha = self._float("path_overlay_alpha")
            if not 0.0 < self._path_alpha <= 1.0:
                raise ValueError("path_overlay_alpha must be in (0, 1]")
            self._perception_costmap_enabled = self._bool(
                "perception_costmap_enabled"
            )
            self._perception_costmap_visible = self._perception_costmap_enabled
            self._perception_costmap_camera_overlay_enabled = self._bool(
                "perception_costmap_camera_overlay_enabled"
            )
            self._costmap_settings = CostmapOverlaySettings(
                timeout_sec=self._float("perception_costmap_timeout_sec"),
                stamp_max_age_sec=self._float(
                    "perception_costmap_stamp_max_age_sec"
                ),
                future_tolerance_sec=self._float(
                    "perception_costmap_future_tolerance_sec"
                ),
                high_cost_min=self._int("perception_costmap_high_cost_min"),
                lethal_cost_min=self._int(
                    "perception_costmap_lethal_cost_min"
                ),
                max_points_per_class=self._int(
                    "perception_costmap_max_points_per_class"
                ),
                max_grid_width_cells=self._int(
                    "perception_costmap_max_grid_width_cells"
                ),
                max_grid_height_cells=self._int(
                    "perception_costmap_max_grid_height_cells"
                ),
                max_grid_cells=self._int("perception_costmap_max_grid_cells"),
                plane_height_m=self._float(
                    "perception_costmap_plane_height_m"
                ),
                tf_wait_timeout_sec=self._float(
                    "perception_costmap_tf_wait_timeout_sec"
                ),
                max_pending_messages=self._int(
                    "perception_costmap_max_pending_messages"
                ),
            )
            self._costmap_settings.validate()
            self._costmap_camera_sync_settings = CostmapCameraSyncSettings(
                max_costmap_age_sec=self._float(
                    "perception_camera_sync_max_age_sec"
                ),
                max_capture_duration_sec=self._float(
                    "perception_camera_sync_max_capture_duration_sec"
                ),
                max_frame_transport_age_sec=self._float(
                    "perception_camera_sync_max_frame_transport_age_sec"
                ),
                max_translation_m=self._float(
                    "perception_camera_sync_max_translation_m"
                ),
                max_rotation_deg=self._float(
                    "perception_camera_sync_max_rotation_deg"
                ),
                clock_tolerance_sec=self._float(
                    "perception_camera_sync_clock_tolerance_sec"
                ),
                future_tolerance_sec=self._float(
                    "perception_camera_sync_future_tolerance_sec"
                ),
                exact_tf_tolerance_sec=self._float(
                    "perception_camera_sync_exact_tf_tolerance_sec"
                ),
            )
            self._costmap_camera_sync_settings.validate()
            self._costmap_tf_max_age = self._float(
                "perception_costmap_tf_max_age_sec"
            )
            self._costmap_alpha = self._float("perception_costmap_alpha")
            self._costmap_radius = self._int("perception_costmap_radius_px")
            self._costmap_visual_hold_sec = self._float(
                "perception_costmap_visual_hold_sec"
            )
            self._perception_minimap_enabled = self._bool(
                "perception_minimap_enabled"
            )
            self._perception_minimap_visible = self._perception_minimap_enabled
            self._costmap_minimap_size = self._int(
                "perception_minimap_size_px"
            )
            self._costmap_minimap_range = self._float(
                "perception_minimap_range_m"
            )
            self._perception_alert_enabled = self._bool(
                "perception_alert_enabled"
            )
            self._perception_alert_visible = self._perception_alert_enabled
            self._costmap_alert_settings = CostmapAlertSettings(
                path_corridor_width_m=self._float(
                    "perception_alert_path_corridor_width_m"
                ),
                nearby_lethal_distance_m=self._float(
                    "perception_alert_nearby_lethal_distance_m"
                ),
                robot_half_length_m=self._float(
                    "perception_alert_robot_half_length_m"
                ),
                robot_half_width_m=self._float(
                    "perception_alert_robot_half_width_m"
                ),
                confirm_sec=self._float("perception_alert_confirm_sec"),
                release_sec=self._float("perception_alert_release_sec"),
                forward_max_m=self._float("perception_alert_forward_max_m"),
                forward_half_width_m=self._float(
                    "perception_alert_forward_half_width_m"
                ),
                forward_min_cost=self._int("perception_alert_forward_min_cost"),
                forward_min_cells=self._int("perception_alert_forward_min_cells"),
            )
            self._costmap_alert_settings.validate()
            self._costmap_alert_gate = CostmapAlertGate(
                self._costmap_alert_settings.confirm_sec,
                self._costmap_alert_settings.release_sec,
                clock=self._ros_now_sec,
                confirm_by_kind={
                    "forward": self._float("perception_alert_forward_confirm_sec"),
                    "high_path": self._float("perception_alert_forward_confirm_sec"),
                },
            )
            self._costmap_alert_history_gate = CostmapAlertHistoryGate(2.5)
            if (
                not math.isfinite(self._costmap_tf_max_age)
                or self._costmap_tf_max_age <= 0.0
            ):
                raise ValueError(
                    "perception_costmap_tf_max_age_sec must be positive"
                )
            if (
                not math.isfinite(self._costmap_alpha)
                or not 0.0 < self._costmap_alpha <= 1.0
                or self._costmap_radius < 1
                or not math.isfinite(self._costmap_visual_hold_sec)
                or self._costmap_visual_hold_sec < 0.0
            ):
                raise ValueError(
                    "invalid costmap overlay alpha, radius, or visual hold"
                )
            if (
                self._costmap_minimap_size < 80
                or not math.isfinite(self._costmap_minimap_range)
                or self._costmap_minimap_range <= 0.0
            ):
                raise ValueError("invalid costmap minimap settings")
            self._perception_explanation_enabled = self._bool(
                "perception_explanation_enabled"
            )
            self._perception_explanation_visible = (
                self._perception_explanation_enabled
            )
            self._costmap_explanation_settings = CostmapExplanationSettings(
                forward_min_m=self._float(
                    "perception_explanation_forward_min_m"
                ),
                forward_max_m=self._float(
                    "perception_explanation_forward_max_m"
                ),
                center_half_width_m=self._float(
                    "perception_explanation_center_half_width_m"
                ),
                side_outer_width_m=self._float(
                    "perception_explanation_side_outer_width_m"
                ),
                maximum_unknown_fraction=self._float(
                    "perception_explanation_maximum_unknown_fraction"
                ),
                low_cost_max_fraction=self._float(
                    "perception_explanation_low_cost_max_fraction"
                ),
                blocked_lethal_fraction=self._float(
                    "perception_explanation_blocked_lethal_fraction"
                ),
                side_cost_min_fraction=self._float(
                    "perception_explanation_side_cost_min_fraction"
                ),
                side_cost_difference=self._float(
                    "perception_explanation_side_cost_difference"
                ),
                minimum_region_cells=self._int(
                    "perception_explanation_minimum_region_cells"
                ),
            )
            self._costmap_explanation_settings.validate()
        except ValueError as exc:
            self._config_error = str(exc)
            self._log_error(f"Invalid configuration: {exc}")
            self._source_intrinsics = CameraIntrinsics()
            self._intrinsics = self._source_intrinsics
            self._undistorter = None
            self._mount = CameraMount()
            self._near = 0.10
            self._path_display_geometry = PathDisplayGeometry()
            self._calibration_profile_label = ""
            self._path_store = PathStore()
            self._reference_gate = ReferencePathGate()
            self._waypoint_progress_gate = WaypointProgressGate()
            self._guidance_settings = GuidanceSettings(enabled=False)
            self._guidance_stability = GuidanceStabilityGate(0.0)
            self._rotation_guidance_enabled = False
            self._path_transition_gate = PathTransitionGate(0.0)
            self._path_alpha = 1.0
            self._perception_costmap_enabled = False
            self._perception_costmap_visible = False
            self._perception_costmap_camera_overlay_enabled = False
            self._costmap_settings = CostmapOverlaySettings()
            self._costmap_camera_sync_settings = CostmapCameraSyncSettings()
            self._costmap_tf_max_age = 1.5
            self._costmap_alpha = 0.42
            self._costmap_radius = 2
            self._costmap_visual_hold_sec = 0.0
            self._perception_minimap_enabled = False
            self._perception_minimap_visible = False
            self._costmap_minimap_size = 142
            self._costmap_minimap_range = 3.0
            self._perception_alert_enabled = False
            self._perception_alert_visible = False
            self._costmap_alert_settings = CostmapAlertSettings()
            self._costmap_alert_gate = CostmapAlertGate(0.0)
            self._costmap_alert_history_gate = CostmapAlertHistoryGate(2.5)
            self._perception_explanation_enabled = False
            self._perception_explanation_visible = False
            self._costmap_explanation_settings = CostmapExplanationSettings()

        self._rotation_motion_gate = RotationMotionGate()
        self._odom_rotation_gate = OdomRotationMotionGate()
        self._odom_distance_meter = OdomTravelDistanceMeter()
        # Always measures physical travel since THIS viewer session began.
        # Does not depend on a temporarily missing legacy Follower heartbeat.
        self._session_distance_meter = SessionOdomTravelDistanceMeter()
        autonomous_ui = self._operation_mode == "autonomous"
        self._stop_motion_gate = StopMotionGate() if autonomous_ui else None
        self._completion_motion = CompletionMotionGate() if autonomous_ui else None
        self._arrival_evidence = ArrivalEvidence() if autonomous_ui else None
        self._stop_observation_lock = threading.RLock()
        self._stop_rx_count = 0
        self._stop_fresh_count = 0
        self._stop_last_age = None
        self._stop_last_stamp = None
        self._stop_last_input = 'waiting_for_odometry'
        self._localization_loss_odom = None
        self._localization_loss_odom_epoch = 0
        self._localization_loss = LocalizationLossGate() if autonomous_ui else None
        self._replanning_display_gate = (
            ReplanningDisplayGate(1.0) if autonomous_ui else None
        )
        self._localization_status_gate = (
            LocalizationStatusGate(2.0, 3.0) if autonomous_ui else None
        )
        self._handoff_notice = HandoffNoticeGate() if autonomous_ui else None
        self._navigation_notice = NavigationNoticeGate() if autonomous_ui else None
        self._navigation_failure_display = (
            NavigationFailureDisplayGate(20.0) if autonomous_ui else None
        )
        self._elevator_observation = ElevatorObservation() if autonomous_ui else None
        self._crosswalk_wait = CrosswalkWaitGate() if autonomous_ui else None
        self._handoff_follower_name = self._str('final_waypoint_follower_node_name')
        self._mission_started_monotonic = None
        self._mission_last_view = None
        self._mission_start_index = None
        self._mission_ui_cached = None
        self._mission_ui_last_update = 0.0
        self._stop_ui_distance = None
        self._stop_candidate_distance = None
        self._map_transition_pending = False
        self._map_transition_previous_identity = None
        self._map_failure_context = None
        self._map_selection_epoch = None
        self._map_selection_stamp = None
        self._map_selection_ready = None
        self._map_pending_follower = None
        self._map_transition_stamp = None
        self._map_render_epoch = 0
        self._map_transition_lock = threading.RLock()
        self._map_data_not_before = None
        self._person_search_active = False
        self._person_search_active_received_monotonic = 0.0
        self._person_search_last_source_ns = -1
        self._person_search_state_lock = (
            threading.Lock() if autonomous_ui else None
        )
        self._travel_session_lock = threading.RLock()
        self._autonomous_session_identity = None
        self._route_completion = None
        # Manual distance is READY on startup: camera may precede SLAM/teleop.
        # R starts from zero; the next R freezes the measured distance.
        # All mode transitions and accepted odom observations share this lock.
        self._mapping_phase = 'ready'
        self._mapping_start_stamp = float('inf')
        self._mapping_finished = None
        self._last_reported_rotation = None
        self._last_verified_final_goal = None
        self._final_waypoint_success = None
        self._costmap_ready_history = (
            CostmapReadyHistory()
            if self._perception_costmap_enabled and
            self._bool("perception_costmap_camera_history_enabled")
            else None
        )
        self._costmap_store = CostmapStore(self._costmap_settings)
        self._costmap_transform_queue = CostmapTransformQueue(
            self._costmap_settings
        )
        self._costmap_visual_hold = CostmapVisualHold(
            self._costmap_visual_hold_sec
        )
        self._last_costmap_visual_context = ""
        self._last_image_frame_timing = None
        self._minimap_visual_hold_sec = (
            self._float("perception_minimap_visual_hold_sec")
        )
        if (not math.isfinite(self._minimap_visual_hold_sec)
                or not 0.0 <= self._minimap_visual_hold_sec <= 2.0):
            self._config_error = (
                "invalid perception_minimap_visual_hold_sec"
            )
        self._perception_frame_delay = None
        # Camera-first review: never postpone the live C920 preview.
        # With delay disabled, Costmap must still pass the existing
        # exact-time, motion and freshness checks before use.
        if (self._perception_costmap_enabled and
                self._bool("perception_camera_frame_delay_enabled") and
                self._str("image_input_type").strip().lower() ==
                "camera_timestamped"):
            self._perception_frame_delay = PerceptionFrameDelay(
                delay_sec=self._float("perception_camera_frame_delay_sec"),
                max_age_sec=self._float("perception_camera_frame_max_age_sec"),
            )
        self._path_updated_until = 0.0

        try:
            self._image_input_kind = self._str("image_input_type").strip().lower()
            if self._image_input_kind == "ros_image":
                shared_path = os.environ.get(ENV_PATH, '')
                if shared_path and self._str("image_input_uri") == '/koko/c920/raw_image':
                    self._image_source = SharedLatestImageSource(
                        self, shared_path,
                        self._intrinsics.width, self._intrinsics.height,
                        metrics_enabled=self._bool("diagnostic_logging"),
                    )
                    self._log_info("camera_transport=shared_memory; legacy ros_callback metrics describe shared reads")
                else:
                    self._image_source = RosLatestImageSource(
                        self, self._str("image_input_uri"),
                        self._intrinsics.width, self._intrinsics.height,
                        metrics_enabled=self._bool("diagnostic_logging"),
                    )
            else:
                self._image_source = make_image_source(
                    self._image_input_kind, self._str("image_input_uri"),
                    self._intrinsics.width, self._intrinsics.height,
                    fps=self._float("fps"),
                )
            if self._image_input_kind == "camera_timestamped":
                self._image_source = LatestImageSource(self._image_source)
        except OSError as exc:
            self._camera_error = str(exc)
            self._log_error(f"Camera unavailable: {exc}")
            self._image_input_kind = "unavailable"
            self._image_source = SimulationSource(
                self._intrinsics.width, self._intrinsics.height
            )
        except ValueError as exc:
            self._config_error = str(exc)
            self._log_error(f"Invalid image input configuration: {exc}")
            self._image_input_kind = "unavailable"
            self._image_source = SimulationSource(
                self._intrinsics.width, self._intrinsics.height
            )

        try:
            self._diagnostics = DiagnosticReporter(
                self._bool("diagnostic_logging"),
                self.get_logger(),
                self._float("diagnostic_log_interval_sec"),
                record_sink=self._session_log.record,
            )
        except ValueError as exc:
            self._config_error = str(exc)
            self._log_error(f"Invalid diagnostic configuration: {exc}")
            self._diagnostics = DiagnosticReporter(False, self.get_logger())
        capture_rate_reason = str(getattr(
            self._image_source, 'capture_rate_reason', 'unverified'
        ))
        rate_message = (
            "camera_rate_configuration "
            f"viewer_target_fps={self._float('fps'):.3f} "
            f"input_type={self._image_input_kind!r} "
            "requested_capture_fps="
            f"{getattr(self._image_source, 'requested_capture_fps', None)} "
            "effective_capture_fps="
            f"{getattr(self._image_source, 'effective_capture_fps', None)} "
            "capture_rate_reason="
            f"{capture_rate_reason} "
            "display_api_timing_not_monitor_scanout=true"
        )
        if (
            self._image_input_kind == 'camera_timestamped'
            and capture_rate_reason != 'matched'
        ):
            self._log_warning(rate_message)
        else:
            self._log_info(rate_message)
        ground_view = ground_plane_view(self._mount, self._intrinsics)

        def geometry_value(value: float | None) -> str:
            return "none" if value is None else f"{value:.3f}"

        self._log_info(
            "camera_configuration "
            f"width={self._intrinsics.width} height={self._intrinsics.height} "
            f"fx={self._intrinsics.fx:.3f} fy={self._intrinsics.fy:.3f} "
            f"cx={self._intrinsics.cx:.3f} cy={self._intrinsics.cy:.3f} "
            f"source_fx={self._source_intrinsics.fx:.3f} "
            f"source_fy={self._source_intrinsics.fy:.3f} "
            f"source_cx={self._source_intrinsics.cx:.3f} "
            f"source_cy={self._source_intrinsics.cy:.3f} "
            f"undistort_enabled={self._undistorter is not None} "
            "distortion_coefficients="
            f"{self._float_list('camera_distortion_coefficients')} "
            f"camera_x={self._mount.x:.4f} camera_y={self._mount.y:.4f} "
            f"camera_z={self._mount.z:.4f} "
            f"camera_yaw_deg={self._mount.yaw_deg:.3f} "
            f"camera_pitch_up_deg={self._mount.pitch_up_deg:.3f} "
            f"camera_roll_deg={self._mount.roll_deg:.3f} "
            f"near_clip_m={self._near:.3f} "
            f"ground_horizon_v_px={geometry_value(ground_view.horizon_v_px)} "
            "ground_bottom_center_camera_distance_m="
            f"{geometry_value(ground_view.bottom_center_camera_distance_m)} "
            "ground_bottom_center_base_x_m="
            f"{geometry_value(ground_view.bottom_center_base_x_m)} "
            "ground_bottom_center_base_y_m="
            f"{geometry_value(ground_view.bottom_center_base_y_m)}"
        )
        self._log_info(
            "output_files "
            f"video={str(self._session_paths.video)!r} "
            f"log={str(self._session_paths.log)!r}"
        )
        self._log_info(
            "offscreen_guidance_configuration "
            f"enabled={self._guidance_settings.enabled} "
            f"lookahead_m={self._guidance_settings.lookahead_m:.3f} "
            f"min_remaining_m={self._guidance_settings.min_remaining_m:.3f} "
            f"near_goal_m={self._guidance_settings.near_goal_m:.3f} "
            "max_path_start_distance_m="
            f"{self._guidance_settings.max_path_start_distance_m:.3f} "
            f"straight_angle_deg={self._guidance_settings.straight_angle_deg:.3f} "
            f"max_bearing_deg={self._guidance_settings.max_bearing_deg:.3f} "
            "max_bearing_change_deg="
            f"{self._guidance_settings.max_bearing_change_deg:.3f}"
        )
        self._log_info(
            "path_display_configuration "
            f"mode={self._path_display_geometry.mode} "
            f"height_m={self._path_display_geometry.height_m:.3f} "
            f"calibration_profile={self._calibration_profile_label!r} "
            "preserves_nav2_xy=true guidance_uses_original_path=true"
        )
        if self._session_log.file_error:
            self._log_warning(
                "Automatic log file unavailable; in-memory log remains active: "
                f"{self._session_log.file_error}"
            )

        self._base_frame = self._str("base_frame")
        try:
            localization_thresholds = LocalizationThresholds(
                expected_frame=self._str("localization_global_frame"),
                pose_timeout_sec=self._float("localization_pose_timeout_sec"),
                stamp_max_age_sec=self._float("localization_stamp_max_age_sec"),
                future_tolerance_sec=self._float("localization_future_tolerance_sec"),
                tf_max_age_sec=self._float("localization_tf_max_age_sec"),
                max_position_stddev_m=self._float(
                    "localization_max_position_stddev_m"
                ),
                max_yaw_stddev_rad=self._float("localization_max_yaw_stddev_rad"),
                jump_distance_m=self._float("localization_jump_distance_m"),
                jump_yaw_rad=self._float("localization_jump_yaw_rad"),
                max_linear_speed_mps=self._float(
                    "localization_max_linear_speed_mps"
                ),
                max_angular_speed_radps=self._float(
                    "localization_max_angular_speed_radps"
                ),
                stationary_hold_distance_m=self._float(
                    "localization_stationary_hold_distance_m"
                ),
                stationary_hold_yaw_rad=self._float(
                    "localization_stationary_hold_yaw_rad"
                ),
                recovery_samples=self._int("localization_recovery_samples"),
                recovery_sec=self._float("localization_recovery_sec"),
            )
            self._localization = LocalizationMonitor(localization_thresholds)
            self._localization_warning_gate = LocalizationWarningGate(
                self._float("localization_warning_history_sec")
            )
        except ValueError as exc:
            self._config_error = self._config_error or str(exc)
            self._log_error(f"Invalid localization configuration: {exc}")
            self._localization = LocalizationMonitor()
            self._localization_warning_gate = LocalizationWarningGate()
        self._last_localization_warning_key = None
        self._color = (self._int("line_b"), self._int("line_g"), self._int("line_r"))
        self._reference_enabled = self._bool("reference_path_enabled")
        self._waypoint_distance_enabled = self._bool(
            "waypoint_distance_enabled"
        )
        self._reference_color = (
            self._int("reference_line_b"),
            self._int("reference_line_g"),
            self._int("reference_line_r"),
        )
        self._reference_thickness = self._int("reference_line_thickness")
        self._reference_dash_px = self._float("reference_dash_px")
        self._reference_gap_px = self._float("reference_gap_px")
        self._guidance_color = (
            self._int("guidance_line_b"),
            self._int("guidance_line_g"),
            self._int("guidance_line_r"),
        )
        self._thickness = self._int("line_thickness")
        self._display = self._bool("display")
        self._target_fps = self._float("fps")
        self._display_period_sec = 1.0 / max(1.0, self._target_fps)
        self._debug_overlay = self._bool("debug_overlay_default")
        self._guidance_require_follower = self._bool(
            "guidance_require_follower_state"
        )
        self._display_window = None
        if self._display:
            try:
                self._display_window = DisplayWindow(
                    self._int("display_width"), self._int("display_height")
                )
            except (AttributeError, RuntimeError, ValueError, cv2.error) as exc:
                self._display = False
                self._log_warning(
                    f"OpenCV display unavailable; recording continues: {exc}"
                )
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        # The 30 fps rendering timer is intentionally kept in the default
        # callback group.  Real/reference Path updates and Follower heartbeats
        # use one separate serial group: their ordering is preserved, while a
        # long render cannot delay receipt past the 2.5 s safety limit.  The
        # stores/gates read concurrently by the render callback are locked.
        self._route_callback_group = MutuallyExclusiveCallbackGroup()
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._subscription = None
        if self._operation_mode == "autonomous":
            self._subscription = self.create_subscription(
                PathMessage, self._str("path_topic"), self._on_path, qos,
                callback_group=self._route_callback_group,
            )
        self._costmap_subscription = None
        if self._perception_costmap_enabled:
            costmap_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self._costmap_subscription = self.create_subscription(
                OccupancyGrid,
                self._str("perception_costmap_topic"),
                self._on_local_costmap,
                costmap_qos,
            )
        reference_state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._reference_subscription = None
        if self._reference_enabled:
            self._reference_subscription = self.create_subscription(
                ReferencePathState,
                self._str("reference_path_state_topic"),
                self._on_reference_path_state,
                reference_state_qos,
                callback_group=self._route_callback_group,
            )
        self._map_selection_subscription = None
        map_selection_topic = self._str('map_selection_state_topic')
        if self._operation_mode == 'autonomous' and map_selection_topic:
            self._map_selection_subscription = self.create_subscription(
                ReferencePathState, map_selection_topic,
                self._on_map_selection_state, reference_state_qos,
                callback_group=self._route_callback_group,
            )
        # Both subscriptions are read-only. Follower /rosout is evidence
        # of the Follower's own arrival threshold, NOT route completion.
        self._odom_rotation_subscription = self.create_subscription(
            Odometry, self._str('rotation_odom_topic'),
            self._on_rotation_odom, 100,
        )
        # Keep historical odometry for distance and rotation unchanged. A
        # separate latest-only read-only subscription prevents the expensive
        # camera timer/default group from starving the physical-stop observer.
        self._stop_odom_subscription = None
        if autonomous_ui:
            self._stop_callback_group = MutuallyExclusiveCallbackGroup()
            stop_qos = QoSProfile(
                depth=1, history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self._stop_odom_subscription = self.create_subscription(
                Odometry, self._str('rotation_odom_topic'),
                self._on_stop_odom, stop_qos,
                callback_group=self._stop_callback_group,
            )
        self._person_search_active_subscription = None
        self._follower_log_subscription = None
        if self._operation_mode == "autonomous":
            # V8 repeats its actual worker state every 0.5 s. Do not request
            # retained Bool samples whose source could already have exited.
            search_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST, depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            self._person_search_active_subscription = self.create_subscription(
                Bool, self._str("person_search_active_topic"),
                self._on_person_search_active, search_qos,
            )
            self._follower_log_subscription = self.create_subscription(
                Log, '/rosout', self._on_follower_log, 100,
            )
        self._elevator_state_subscription = None
        if autonomous_ui:
            self._elevator_callback_group = MutuallyExclusiveCallbackGroup()
            elevator_qos = QoSProfile(
                depth=1, history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self._elevator_state_subscription = self.create_subscription(
                String, ELEVATOR_STATE_TOPIC, self._on_elevator_observation,
                elevator_qos, callback_group=self._elevator_callback_group,
            )
        self._reference_follower_subscription = None
        self._route_destination = None
        if self._reference_enabled or self._waypoint_distance_enabled:
            self._reference_follower_subscription = self.create_subscription(
                WaypointFollowerState,
                self._str("reference_follower_state_topic"),
                self._on_reference_follower_state,
                reference_state_qos,
                callback_group=self._route_callback_group,
            )
        # The robot AMCL publisher is RELIABLE + TRANSIENT_LOCAL.
        # Request its latest retained sample on Viewer startup; the monitor
        # still rejects latched samples with stale header timestamps.
        self._amcl_subscription = None
        if self._operation_mode == "autonomous":
            self._amcl_subscription = self.create_subscription(
                PoseWithCovarianceStamped,
                self._str("amcl_pose_topic"),
                self._on_amcl_pose,
                reference_state_qos,
            )
        output_video = "" if self._session_paths.video is None else str(
            self._session_paths.video
        )
        self._writer = self._make_writer(output_video, self._target_fps)
        self._timer = self.create_timer(self._display_period_sec, self._tick)
        self._log_info("AR Path Viewer started in read-only/subscriber-only mode")
        self._log_info(
            "reference_path_configuration "
            f"enabled={self._reference_enabled} "
            f"state_topic={self._str('reference_path_state_topic')!r} "
            f"follower_topic={self._str('reference_follower_state_topic')!r} "
            f"timeout_sec={self._reference_gate.path_store.timeout_sec:.3f} "
            f"follower_timeout_sec={self._reference_gate.follower_timeout_sec:.3f} "
            f"color_bgr={self._reference_color} style=dashed"
        )
        self._log_info(
            "waypoint_distance_configuration "
            f"enabled={self._waypoint_distance_enabled} "
            "label='PLAN LEFT' meaning=remaining_real_plan_polyline "
            "not_waypoint_distance=true"
        )
        self._log_info(
            "navigation_ui_configuration "
            f"debug_overlay={self._debug_overlay} toggle_key='D' "
            f"guidance_require_follower={self._guidance_require_follower} "
            f"direction_hold_sec={self._guidance_stability.hold_sec:.3f}"
        )
        self._log_info(
            "path_transition_configuration "
            f"hold_sec={self._path_transition_gate.hold_sec:.3f} "
            "max_displacement_m="
            f"{self._path_transition_gate.max_displacement_m:.3f} "
            "max_heading_deg="
            f"{self._path_transition_gate.max_heading_change_deg:.1f} "
            f"path_overlay_alpha={self._path_alpha:.2f} "
            "old_path_held=false"
        )
        self._log_info(
            "camera_preview_policy "
            f"delay_enabled={self._perception_frame_delay is not None} "
            f"costmap_enabled={self._perception_costmap_enabled} "
            "camera_source_timestamps_unchanged=true"
        )
        if self._perception_frame_delay is not None:
            self._log_info(
                "perception_frame_delay_configuration "
                f"enabled=true delay_sec="
                f"{self._perception_frame_delay.delay_sec:.3f} "
                f"max_age_sec={self._perception_frame_delay.max_age_sec:.3f} "
                "read_only=true"
            )
        self._log_info(
            "perception_costmap_configuration "
            f"enabled={self._perception_costmap_enabled} "
            f"topic={self._str('perception_costmap_topic')!r} "
            "message_type='nav_msgs/msg/OccupancyGrid' "
            f"timeout_sec={self._costmap_settings.timeout_sec:.3f} "
            f"high_cost_min={self._costmap_settings.high_cost_min} "
            f"lethal_cost_min={self._costmap_settings.lethal_cost_min} "
            f"max_points_per_class="
            f"{self._costmap_settings.max_points_per_class} "
            f"tf_wait_timeout_sec="
            f"{self._costmap_settings.tf_wait_timeout_sec:.3f} "
            f"max_pending={self._costmap_settings.max_pending_messages} "
            "semantic_labels='unknown,high_cost,lethal_cost' "
            "does_not_claim_camera_object_or_danger=true"
        )
        self._log_info(
            "perception_explanation_configuration "
            f"enabled={self._perception_explanation_enabled} "
            "inputs='local_costmap,real_plan' "
            "causal_planner_claim=false danger_label=false"
        )
        self._log_info(
            "perception_review_ui_configuration "
            f"minimap_enabled={self._perception_minimap_enabled} "
            f"alert_enabled={self._perception_alert_enabled} "
            "all_layers_opt_in=true exact_timestamp_tf=true"
        )

    def _str(self, name: str) -> str:
        return str(self.get_parameter(name).value)

    def _float(self, name: str) -> float:
        return float(self.get_parameter(name).value)

    def _int(self, name: str) -> int:
        return int(self.get_parameter(name).value)

    def _bool(self, name: str) -> bool:
        return bool(self.get_parameter(name).value)

    def _float_list(self, name: str) -> list[float]:
        return [float(value) for value in self.get_parameter(name).value]

    def _log_info(self, message: str) -> None:
        self._session_log.record("INFO", message)
        self.get_logger().info(message)

    def _log_warning(self, message: str) -> None:
        self._session_log.record("WARNING", message)
        self.get_logger().warning(message)

    def _log_error(self, message: str) -> None:
        self._session_log.record("ERROR", message)
        self.get_logger().error(message)

    def _make_writer(self, path: str, fps: float):
        if not path:
            return None
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        backend = self._str("recording_backend").strip()
        if backend != "fragmented_mp4":
            self._log_error(
                "Unsupported recording_backend="
                f"{backend!r}; recording disabled without unsafe fallback"
            )
            return None
        try:
            writer = FragmentedMp4Writer(
                destination,
                fps,
                (self._intrinsics.width, self._intrinsics.height),
                ffmpeg_binary=self._str("recording_ffmpeg_binary"),
                fragment_duration_sec=self._float(
                    "recording_fragment_duration_sec"
                ),
                fsync_interval_sec=self._float(
                    "recording_fsync_interval_sec"
                ),
                shutdown_timeout_sec=self._float(
                    "recording_shutdown_timeout_sec"
                ),
                bitrate_bps=self._int("recording_mpeg4_bitrate_bps"),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._log_error(
                "Cannot open crash-tolerant output video "
                f"{destination}: {type(exc).__name__}: {exc}; "
                "AR display continues without recording"
            )
            return None
        self._log_info(
            "recording_configuration "
            "backend=ffmpeg_fragmented_mp4 codec=mp4v "
            f"fragment_sec={writer.fragment_duration_sec:.3f} "
            f"fsync_sec={writer.fsync_interval_sec:.3f} "
            f"shutdown_timeout_sec={writer.shutdown_timeout_sec:.3f} "
            f"bitrate_bps={writer.bitrate_bps} "
            f"fps={fps:.3f} size={self._intrinsics.width}x"
            f"{self._intrinsics.height} path={str(destination)!r}"
        )
        return AsyncPacedVideoWriter(writer, fps)

    def _handle_display_action(self, action: str) -> None:
        ArPathViewerNode._require_main_thread(self)
        if action == ACTION_TOGGLE_ROBOT_VIEW:
            configured = bool(getattr(self, "_perception_minimap_enabled", False))
            if not configured:
                if self._display_window is not None:
                    self._display_window.set_status("ROBOT VIEW not configured", False)
                return
            lock = getattr(self, "_ui_state_lock", None)
            if lock is None:
                self._robot_view_expanded = not bool(getattr(
                    self, "_robot_view_expanded", False
                ))
                expanded = self._robot_view_expanded
            else:
                with lock:
                    self._robot_view_expanded = not bool(getattr(
                        self, "_robot_view_expanded", False
                    ))
                    expanded = self._robot_view_expanded
            self._log_info(f"robot_view expanded={expanded}")
            if self._display_window is not None:
                self._display_window.set_status(
                    f"ROBOT VIEW {'OPEN' if expanded else 'CLOSED'}", True
                )
            return
        if action == ACTION_VIEW_LOG:
            success, message = self._log_gui.show(
                self._session_log.text(), refresh_source=self._session_log.text
            )
            toast = "Log window opened" if success else "Log view failed"
        elif action == ACTION_COPY_LOG:
            try:
                content = self._session_log.copy_text(self._log_copy_max_chars)
                success, message = self._log_gui.copy(content)
            except Exception as exc:
                success = False
                message = f"ログコピー失敗: {type(exc).__name__}: {exc}"
            toast = "Log copied" if success else "Log copy failed"
        else:
            return
        if success:
            self._log_info(f"log_ui action={action} result=success detail={message}")
        else:
            self._log_warning(f"log_ui action={action} result=failure detail={message}")
        if self._display_window is not None:
            self._display_window.set_status(toast, success)

    def _require_main_thread(self) -> None:
        owner = getattr(self, "_main_thread_id", threading.get_ident())
        if threading.get_ident() != owner:
            raise RuntimeError("Viewer GUI operation must run on the main thread")

    def _ui_state_snapshot(self) -> dict[str, bool]:
        defaults = {
            "_display": False,
            "_debug_overlay": False,
            "_perception_costmap_visible": True,
            "_perception_explanation_visible": True,
            "_perception_minimap_visible": True,
            "_perception_alert_visible": True,
            "_robot_view_expanded": False,
        }
        lock = getattr(self, "_ui_state_lock", None)
        if lock is None:
            return {
                name: bool(getattr(self, name, default))
                for name, default in defaults.items()
            }
        with lock:
            return {
                name: bool(getattr(self, name, default))
                for name, default in defaults.items()
            }

    def _publish_display_frame(
        self, frame: np.ndarray,
        source_timestamp_monotonic_sec: float | None = None,
    ) -> None:
        if not ArPathViewerNode._ui_state_snapshot(self)["_display"]:
            return
        exchange = getattr(self, "_display_frames", None)
        if exchange is not None:
            exchange.publish(frame, source_timestamp_monotonic_sec)

    def _poll_log_gui(self) -> None:
        ArPathViewerNode._require_main_thread(self)
        log_gui = getattr(self, "_log_gui", None)
        if log_gui is not None:
            log_gui.poll()

    def _process_display_frame(self, frame: np.ndarray) -> bool:
        """Run every OpenCV/Tk GUI operation on the creating main thread."""
        ArPathViewerNode._require_main_thread(self)
        with getattr(self, "_ui_state_lock", threading.Lock()):
            display_enabled = bool(getattr(self, "_display", False))
            display_window = getattr(self, "_display_window", None)
        if not display_enabled or display_window is None:
            ArPathViewerNode._poll_log_gui(self)
            return False
        try:
            key_code = display_window.show_and_poll(frame)
        except DisplayWindowClosed as exc:
            self._log_info(str(exc))
            try:
                display_window.close()
            finally:
                lock = getattr(self, "_ui_state_lock", None)
                if lock is None:
                    self._display = False
                    self._display_window = None
                else:
                    with lock:
                        self._display = False
                        self._display_window = None
            self._request_shutdown("GUI window closed")
            ArPathViewerNode._poll_log_gui(self)
            return False
        except (AttributeError, RuntimeError, cv2.error) as exc:
            self._log_warning(
                f"OpenCV display failed; recording continues: {exc}"
            )
            try:
                display_window.close()
            finally:
                lock = getattr(self, "_ui_state_lock", None)
                if lock is None:
                    self._display = False
                    self._display_window = None
                else:
                    with lock:
                        self._display = False
                        self._display_window = None
            ArPathViewerNode._poll_log_gui(self)
            return False

        consume_actions = getattr(
            display_window, "consume_actions", lambda: []
        )
        for action in consume_actions():
            handler = getattr(self, "_handle_display_action", None)
            if handler is None:
                ArPathViewerNode._handle_display_action(self, action)
            else:
                handler(action)
        if (getattr(self, "_operation_mode", "autonomous") == "manual_mapping"
                and key_code is not None and
                (int(key_code) & 0xFFFFFFFF) in (ord('r'), ord('R'))):
            phase, snapshot = ArPathViewerNode._toggle_manual_mapping(self)
            label = (
                "MAPPING SESSION ENDED" if phase == "ended"
                else "MAPPING SESSION STARTED"
            )
            if display_window is not None:
                display_window.set_status(label, True)
        if is_debug_toggle_key(key_code):
            lock = getattr(self, "_ui_state_lock", None)
            if lock is None:
                self._debug_overlay = not self._debug_overlay
                debug_overlay = self._debug_overlay
            else:
                with lock:
                    self._debug_overlay = not self._debug_overlay
                    debug_overlay = self._debug_overlay
            mode = "DEBUG" if debug_overlay else "NORMAL"
            self._log_info(f"navigation UI mode changed to {mode}")
            display_window.set_status(f"UI {mode}", True)
        perception_toggle = perception_toggle_key(key_code)
        if perception_toggle is not None:
            attribute, label = perception_toggle
            configured = bool(getattr(
                self, attribute.replace("_visible", "_enabled"), False
            ))
            if configured:
                lock = getattr(self, "_ui_state_lock", None)
                if lock is None:
                    visible = not bool(getattr(self, attribute, True))
                    setattr(self, attribute, visible)
                else:
                    with lock:
                        visible = not bool(getattr(self, attribute, True))
                        setattr(self, attribute, visible)
                self._log_info(
                    f"perception UI layer={label} visible={visible}"
                )
                display_window.set_status(
                    f"{label} {'ON' if visible else 'OFF'}", True
                )
            else:
                display_window.set_status(f"{label} not configured", False)
        if is_exit_key(key_code):
            self._request_shutdown(
                f"keyboard q/Q/F10 key_code={int(key_code)}"
            )
        ArPathViewerNode._poll_log_gui(self)
        return True

    def run_main_thread_ui(self, executor_done: threading.Event) -> None:
        """Pump HighGUI on the main thread while ROS callbacks run elsewhere."""
        ArPathViewerNode._require_main_thread(self)
        sequence = 0
        last_frame = np.zeros(
            (self._intrinsics.height, self._intrinsics.width, 3), np.uint8
        )
        last_metadata = None
        period = float(getattr(self, "_display_period_sec", 0.05))
        exchange = getattr(self, "_display_frames", None)
        while (
            not self._shutdown_requested
            and not executor_done.is_set()
            and rclpy.ok(context=self.context)
        ):
            if exchange is not None:
                next_sequence, frame, metadata = (
                    exchange.wait_for_new_with_metadata(sequence, period)
                )
                new_frame = frame is not None
                sequence = next_sequence
                if frame is not None:
                    last_frame = frame
                    last_metadata = metadata
            else:
                executor_done.wait(period)
                new_frame = False
            if ArPathViewerNode._ui_state_snapshot(self)["_display"]:
                shown = ArPathViewerNode._process_display_frame(
                    self, last_frame
                )
                if shown:
                    self._diagnostics.camera_frame_presented(
                        new_frame=new_frame,
                        source_timestamp_monotonic_sec=(
                            None if last_metadata is None else
                            last_metadata.source_timestamp_monotonic_sec
                        ),
                        target_fps=getattr(self, "_target_fps", 20.0),
                    )
            else:
                ArPathViewerNode._poll_log_gui(self)

    def _on_path(self, message: PathMessage) -> None:
        raw_frame = str(getattr(getattr(message, "header", None), "frame_id", ""))
        raw_poses = getattr(message, "poses", ())
        stamp = getattr(getattr(message, "header", None), "stamp", None)
        header_stamp_sec = None
        if stamp is not None:
            header_stamp_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        self._diagnostics.path_received(raw_frame, len(raw_poses), header_stamp_sec)
        if not ArPathViewerNode._map_data_allowed(self, header_stamp_sec):
            self._diagnostics.path_discarded('map_generation_barrier')
            return
        previous = self._path_store.snapshot()
        try:
            points, frame = path_message_to_array(message)
            # An absent/zero header stamp is acceptable for route rendering,
            # but Costmap-versus-Path alerts will then fail closed.
            valid_stamp = (
                header_stamp_sec if header_stamp_sec is not None
                and math.isfinite(header_stamp_sec)
                and header_stamp_sec > 0.0 else None
            )
            snapshot = self._path_store.replace(
                points, frame, header_stamp_sec=valid_stamp,
                received_ros_sec=self._ros_now_sec(),
            )
            if len(points) == 0:
                self._diagnostics.path_discarded("empty Path; current route cleared")
            else:
                updated = previous is not None and len(previous.points) > 0
                self._diagnostics.path_accepted(
                    frame, len(points), snapshot.generation, updated
                )
                navigation = getattr(self, '_navigation_notice', None)
                if navigation is not None:
                    navigation.plan_accepted(
                        valid_stamp, self._ros_now_sec(),
                        ArPathViewerNode._navigation_mission_context(self),
                    )
        except ValueError as exc:
            # Do not keep showing a formerly valid route after an invalid update.
            self._path_store.clear()
            self._diagnostics.path_discarded(str(exc))

    def _refresh_map_localization_epoch(self) -> None:
        # AMCL and render callbacks share the default mutually-exclusive
        # group. Reset on that group rather than mutating the monitor from
        # the route callback group during a render.
        epoch = getattr(self, '_map_render_epoch', 0)
        if epoch == getattr(self, '_localization_map_epoch', 0):
            return
        self._localization_map_epoch = epoch
        self._localization.reset_for_map()
        loss = getattr(self, '_localization_loss', None)
        if loss is not None:
            loss.reset(getattr(self, '_map_data_not_before', None) or 0.0)
        warning_gate = getattr(self, '_localization_warning_gate', None)
        if warning_gate is not None:
            warning_gate.clear()
        self._last_localization_warning_key = None
        self._localization_ui_bad_since = None
        self._last_localization_warning_for_display = None
        self._last_localization_warning_checked_monotonic = 0.0
        status_gate = getattr(self, '_localization_status_gate', None)
        if status_gate is not None:
            status_gate.reset_for_map()

    def _on_amcl_pose(self, message: PoseWithCovarianceStamped) -> None:
        ArPathViewerNode._refresh_map_localization_epoch(self)
        if not ArPathViewerNode._map_data_allowed(
                self, ArPathViewerNode._message_stamp(message)):
            return
        observation = None
        now = self._ros_now_sec()
        try:
            observation = amcl_message_to_observation(message)
            status = self._localization.observe(observation, now)
        except (AttributeError, TypeError, ValueError) as exc:
            status = self._localization.reject(f"invalid AMCL message: {exc}")
        loss = getattr(self, '_localization_loss', None)
        if loss is not None:
            mission = ArPathViewerNode._navigation_mission_observation(self)
            context = None if mission is None else mission[0]
            old_loss = loss.snapshot(context, now)
            loss.observe(context, observation, status,
                         getattr(self, '_localization_loss_odom', None),
                         now, self._localization.thresholds)
            new_loss = loss.snapshot(context, now)
            if old_loss is None and new_loss is not None:
                self._log_warning('localization_loss_confirmed source=amcl_odom_disagreement')
        self._diagnostics.localization_update(
            status.state, status.detail, status.receive_count
        )

    def _on_local_costmap(self, message: OccupancyGrid) -> None:
        # Preserve the original costmap/render callback group. Serialize only
        # this rare update against map invalidation in the route group.
        lock = getattr(self, '_map_transition_lock', None)
        with lock if lock is not None else nullcontext():
            ArPathViewerNode._on_local_costmap_locked(self, message)

    def _on_local_costmap_locked(self, message: OccupancyGrid) -> None:
        if not ArPathViewerNode._map_data_allowed(
            self, ArPathViewerNode._message_stamp(message)
        ):
            self._diagnostics.costmap_update(False, 'map_generation_barrier')
            return
        transform_queue = getattr(self, "_costmap_transform_queue", None)
        if transform_queue is None:
            # Test harnesses and older composed construction paths may create
            # the store directly.  Preserve the same store clock and safety
            # settings rather than bypassing exact-time synchronization.
            transform_queue = CostmapTransformQueue(
                self._costmap_settings,
                clock=self._costmap_store.clock,
            )
            self._costmap_transform_queue = transform_queue
        previous_snapshot = self._costmap_store.snapshot
        accepted = self._costmap_store.update(message, self._ros_now_sec())
        queued = False
        snapshot = self._costmap_store.snapshot
        detail = self._costmap_store.reason
        if accepted and snapshot is not None:
            if (
                previous_snapshot is not None
                and previous_snapshot.frame_id != snapshot.frame_id
            ):
                visual_hold = getattr(self, "_costmap_visual_hold", None)
                if visual_hold is not None:
                    visual_hold.clear()
                self._last_costmap_visual_context = ""
            queued = transform_queue.submit(snapshot)
            if queued:
                ready_history = getattr(
                    self, "_costmap_ready_history", None
                )
                if ready_history is not None:
                    ready_history.invalidate_if_frame_changed(
                        snapshot.frame_id
                    )
                # Freeze the real /plan epoch at Costmap *receipt*, not at
                # late exact-time TF resolution. Keep separate bindings for
                # old ready and new pending Costmaps.
                bindings = getattr(self, "_costmap_path_bindings", None)
                if bindings is None:
                    bindings = {}
                    self._costmap_path_bindings = bindings
                key = (snapshot.frame_id, snapshot.stamp_sec)
                bindings[key] = capture_costmap_path(
                    snapshot.stamp_sec, snapshot.frame_id,
                    self._path_store.snapshot(),
                    follower_goal_identity(
                        getattr(self, "_waypoint_progress_gate", None),
                        self._ros_now_sec(),
                    ),
                )
                # Costmap windows are <2s. Limit long-running bookkeeping.
                while len(bindings) > 32:
                    bindings.pop(next(iter(bindings)))
                detail = (
                    f"frame={snapshot.frame_id!r} "
                    f"unknown_cells={snapshot.unknown_cells} "
                    f"high_cost_cells={snapshot.high_cost_cells} "
                    f"lethal_cost_cells={snapshot.lethal_cost_cells} "
                    f"sampled_cells={snapshot.sampled_cells}"
                )
            else:
                detail = transform_queue.reason
        elif detail.startswith("out_of_order_local_costmap_ignored"):
            # Preserve the newer store/ready pair. This old callback cannot
            # revive old geometry or invalidate fresh synchronized data.
            pass
        else:
            transform_queue.clear(detail)
            ready_history = getattr(self, "_costmap_ready_history", None)
            if ready_history is not None:
                ready_history.clear()
            getattr(self, "_costmap_path_bindings", {}).clear()
            visual_hold = getattr(self, "_costmap_visual_hold", None)
            if visual_hold is not None:
                visual_hold.clear()
            self._last_costmap_visual_context = ""
            alert_gate = getattr(self, "_costmap_alert_gate", None)
            if alert_gate is not None:
                alert_gate.clear()
        self._diagnostics.costmap_update(accepted and queued, detail)

    def _on_rotation_odom(self, message: Odometry) -> None:
        # Filtered odometry reports measured motion, never motor commands.
        now = self._ros_now_sec()
        stamp = (float(message.header.stamp.sec)
                 + float(message.header.stamp.nanosec) * 1e-9)
        # Historical odometry samples can arrive late when the ROS executor
        # is busy. They remain genuine measured positions and may be used for
        # session distance; stale data is still prohibited for live rotation.
        if (stamp > 0.0 and str(message.header.frame_id)
                == self._str('rotation_odom_frame')):
            session_meter = getattr(self, '_session_distance_meter', None)
            if session_meter is not None:
                if getattr(self, '_operation_mode', 'autonomous') == 'manual_mapping':
                    # R transitions and odom samples must be atomic as a pair.
                    # READY and ENDED do not collect movement at all.
                    with self._travel_session_lock:
                        if (self._mapping_phase == 'running'
                                and stamp >= self._mapping_start_stamp):
                            session_meter.observe(
                                message.pose.pose.position.x,
                                message.pose.pose.position.y, stamp,
                            )
                else:
                    # Keep autonomous session semantics unchanged.
                    session_meter.observe(
                        message.pose.pose.position.x,
                        message.pose.pose.position.y, stamp,
                    )
        if (stamp <= 0.0 or abs(now - stamp) > 0.75
                or str(message.header.frame_id)
                != self._str('rotation_odom_frame')):
            self._odom_rotation_gate.clear()
            return
        meter = getattr(self, '_odom_distance_meter', None)
        if meter is not None:
            # Only valid /odom/filtered timestamp and frame enter this meter.
            meter.observe(message.pose.pose.position.x,
                          message.pose.pose.position.y, stamp)
        direction = self._odom_rotation_gate.update(
            message.twist.twist.linear.x,
            message.twist.twist.angular.z,
            now,
        )
        if direction != self._last_reported_rotation:
            self._last_reported_rotation = direction
            if direction is not None:
                self._log_info(
                    f'measured_in_place_rotation direction={direction!r}'
                )

    def _on_stop_odom(self, message: Odometry) -> None:
        """Latest measured motion only; independent of camera and Path sync."""
        gate = self._stop_motion_gate
        if gate is None:
            return
        now = self._ros_now_sec()
        stamp = (float(message.header.stamp.sec)
                 + float(message.header.stamp.nanosec) * 1e-9)
        age = now - stamp
        with self._stop_observation_lock:
            self._stop_rx_count += 1
            self._stop_last_age = age
            self._stop_last_stamp = stamp
            previous_odom = getattr(self, '_localization_loss_odom', None)
            self._localization_loss_odom = None
            previous = gate.candidate_since
            if str(message.header.frame_id) != self._str('rotation_odom_frame'):
                self._stop_last_input = 'frame_mismatch'
                gate.clear()
                stopped = False
            elif not (stamp > 0.0 and 0.0 <= age <= gate.stale_sec):
                self._stop_last_input = 'stale_or_invalid_stamp'
                gate.clear()
                stopped = False
            else:
                self._stop_fresh_count += 1
                velocity = message.twist.twist
                # Include lateral motion in case a source supplies it.
                stopped = gate.update(
                    math.hypot(velocity.linear.x, velocity.linear.y),
                    velocity.angular.z, source_stamp=stamp,
                )
                self._stop_last_input = 'fresh'
                position = getattr(getattr(getattr(message, 'pose', None), 'pose', None),
                                   'position', None)
                if (position is not None and math.isfinite(position.x)
                        and math.isfinite(position.y) and math.isfinite(velocity.linear.x)
                        and math.isfinite(velocity.linear.y) and math.isfinite(velocity.angular.z)):
                    epoch = getattr(self, '_localization_loss_odom_epoch', 0)
                    if (previous_odom is None or not 0.0 < stamp - previous_odom[0] <= gate.stale_sec
                            or math.hypot(position.x - previous_odom[1], position.y - previous_odom[2])
                            > 1.5 * (stamp - previous_odom[0]) + .25):
                        epoch += 1
                    self._localization_loss_odom_epoch = epoch
                    self._localization_loss_odom = (stamp, position.x, position.y, epoch)
            completion_motion = getattr(self, '_completion_motion', None)
            if completion_motion is not None:
                moving = None
                if self._stop_last_input == 'fresh':
                    linear = math.hypot(velocity.linear.x, velocity.linear.y)
                    angular = velocity.angular.z
                    if math.isfinite(linear) and math.isfinite(angular):
                        moving = linear > gate.linear_mps or abs(angular) > gate.angular_rps
                completion_motion.observe(
                    getattr(self, '_route_completion', None),
                    moving=moving, stamp=stamp, now=now,
                )
            candidate = gate.candidate_since
            if candidate is None:
                self._stop_candidate_distance = None
                self._stop_ui_distance = None
            elif candidate != previous:
                self._stop_candidate_distance = (
                    self._session_distance_meter.live_snapshot()
                )
                self._stop_ui_distance = None
            if stopped and self._stop_ui_distance is None:
                self._stop_ui_distance = self._stop_candidate_distance

    def _stop_display_for_frame(self, reason='理由不明'):
        """Capture a coherent stop snapshot for any autonomous camera frame."""
        lock = getattr(self, '_stop_observation_lock', None)
        with lock if lock is not None else nullcontext():
            gate = getattr(self, '_stop_motion_gate', None)
            eligible = (
                getattr(self, '_operation_mode', 'autonomous') == 'autonomous'
                and getattr(self, '_route_completion', None) is None
                and getattr(self, '_mission_started_monotonic', None) is not None
            )
            last_stamp = getattr(self, '_stop_last_stamp', None)
            # Check source freshness at output as well as callback arrival.
            if gate is not None and last_stamp is not None:
                if not 0.0 <= self._ros_now_sec() - last_stamp <= gate.stale_sec:
                    gate.clear()
                    self._stop_candidate_distance = None
                    self._stop_ui_distance = None
            stopped = gate is not None and gate.is_stopped()
            elapsed = gate.elapsed() if stopped else None
            result = None
            if eligible and elapsed is not None:
                frozen = getattr(self, '_stop_ui_distance', None)
                if frozen is None:
                    frozen = (getattr(self, '_stop_candidate_distance', None)
                              or self._session_distance_meter.live_snapshot())
                    self._stop_ui_distance = frozen
                result = StopDisplay(
                    elapsed_sec=elapsed,
                    odom_distance_m=(frozen.observed_m if frozen.available else None),
                    odom_lower_bound=frozen.is_observed_lower_bound,
                    reason_japanese=reason,
                )
            elif gate is None or gate.candidate_since is None:
                self._stop_ui_distance = None
            diagnostic_args = (
                getattr(self, '_stop_rx_count', 0),
                getattr(self, '_stop_fresh_count', 0),
                getattr(self, '_stop_last_age', None),
                getattr(self, '_stop_last_input', 'unknown'),
                eligible, stopped, result is not None,
            )
        # Never hold the motion lock while writing diagnostic logs.
        diagnostic = getattr(self, '_diagnostics', None)
        if gate is not None and diagnostic is not None:
            diagnostic.stop_observation(*diagnostic_args)
        return result, stopped

    def _on_person_search_active(self, message: Bool, message_info) -> None:
        """Observe only fresh V8 worker activity; never control the worker."""
        if getattr(self, "_operation_mode", "autonomous") != "autonomous":
            return
        timing = message_timing(message_info)
        try:
            endpoints = self.get_publishers_info_by_topic(
                self._str("person_search_active_topic"))
            source_ok = (len(endpoints) == 1
                         and endpoints[0].node_name == 'camera_all_in_one_person_search'
                         and endpoints[0].node_namespace == '/'
                         and endpoints[0].topic_type == 'std_msgs/msg/Bool')
        except (AttributeError, RuntimeError, TypeError, ValueError):
            source_ok = False
        now_wall = time.time_ns()
        age = None if timing is None else (now_wall - timing[0]) / 1e9
        fresh = (source_ok and timing is not None
                 and timing[1] <= now_wall and 0.0 <= age <= 1.5)
        with self._person_search_state_lock:
            previous = self._person_search_active
            if fresh:
                if timing[0] <= getattr(self, '_person_search_last_source_ns', -1):
                    return  # Duplicate/reordered source sample cannot revive UI.
                self._person_search_last_source_ns = timing[0]
            active = bool(message.data) and fresh
            self._person_search_active = active
            self._person_search_active_received_monotonic = (
                time.monotonic() - age if fresh else 0.0)
        if active != previous:
            self._log_info(f"person_search_ui active={str(active).lower()}")

    def _on_elevator_observation(self, message: String, message_info) -> None:
        """Observe only the known onboard elevator state; no control or service."""
        gate = getattr(self, '_elevator_observation', None)
        if gate is None:
            return
        try:
            endpoints = self.get_publishers_info_by_topic(ELEVATOR_STATE_TOPIC)
            gid = elevator_source_gid(endpoints)
            timing = message_timing(message_info)
            if gid is None or timing is None:
                gate.invalidate_source()
                return
            gate.observe(
                message.data, self._ros_now_sec(), gid, timing[0], timing[1],
                time.time_ns(),
            )
        except (AttributeError, RuntimeError, ValueError, TypeError):
            gate.invalidate_source()

    def _elevator_status_for_frame(self):
        """A direct subsystem notice, not a causal STOPPED reason."""
        gate = getattr(self, '_elevator_observation', None)
        if (gate is None or getattr(self, '_operation_mode', 'autonomous') != 'autonomous'
                or getattr(self, '_route_completion', None) is not None
                or getattr(self, '_map_transition_pending', False)):
            return ()
        key = gate.snapshot(self._ros_now_sec())
        return (key,) if key is not None else ()

    def _navigation_status_for_frame(self):
        gate = getattr(self, '_navigation_notice', None)
        if (gate is None or getattr(self, '_operation_mode', 'autonomous') != 'autonomous'
                or getattr(self, '_route_completion', None) is not None
                or getattr(self, '_map_transition_pending', False)):
            return None, ()
        observation = ArPathViewerNode._navigation_mission_observation(self)
        context = None if observation is None else observation[0]
        token, recovery = gate.snapshot(context)
        statuses = (token[1],) if token else ()
        if recovery:
            statuses += ('RECOVERY ACTIVE',)
        loss = getattr(self, '_localization_loss', None)
        if loss is not None:
            state = loss.snapshot(context, self._ros_now_sec())
            if state is not None and state.fresh:
                statuses += ('LOCALIZATION LOST',)
        return token, statuses

    def _navigation_mission_observation(self, *, strict_stop=False):
        """Return one fresh Follower goal plus its explicit hold state.

        ``current_view`` deliberately disappears when the Follower enters a
        hold.  The last verified view and fresh activity are therefore read
        atomically so an abort immediately followed by HOLDING_STOP remains
        attributable to the same route/generation/Waypoint.
        """
        if (getattr(self, '_operation_mode', 'autonomous') != 'autonomous'
                or getattr(self, '_route_completion', None) is not None
                or getattr(self, '_mission_started_monotonic', None) is None):
            return None
        gate = getattr(self, '_waypoint_progress_gate', None)
        if gate is None:
            return None
        now = self._ros_now_sec()
        if strict_stop and hasattr(gate, 'failure_evidence'):
            view, hold = gate.failure_evidence(now)
        elif hasattr(gate, 'wait_evidence'):
            view, hold = gate.wait_evidence(now)
        else:
            view, hold = getattr(gate, 'current_view', None), None
        if view is None or not 0.0 <= now - view.stamp_sec <= gate.timeout_sec:
            return None
        if getattr(self, '_autonomous_session_identity', None) != (
                view.route_sha256, view.waypoint_count):
            return None
        context = (
            view.route_sha256, view.waypoint_count, view.goal_generation,
            view.next_index, view.next_number,
        )
        return context, hold, view

    def _handoff_failure_context(self, observation):
        """Preserve only the verified goal at an intentional map boundary.

        The existing map barrier removes old geometry and Follower views.
        A later *explicit* committed handoff failure may still refer to this
        boundary. Missing data alone never authorizes a warning.
        """
        if (getattr(self, '_operation_mode', 'autonomous') != 'autonomous'
                or getattr(self, '_route_completion', None) is not None
                or getattr(self, '_mission_started_monotonic', None) is None):
            return None
        if not getattr(self, '_map_transition_pending', False):
            return None if observation is None else (observation[0], observation[2].stamp_sec)
        bound = getattr(self, '_map_failure_context', None)
        if bound is None or getattr(self, '_autonomous_session_identity', None) != bound[0][:2]:
            return None
        if observation is not None and observation[0] != bound[0]:
            return None
        # A verified new active goal is positive evidence against old fault.
        if getattr(self._waypoint_progress_gate, 'current_view', None) is not None:
            return None
        return bound

    def _navigation_failure_for_frame(self, physically_stopped, *, excluded=False):
        """Keep aborts reversible; latch only a bound explicit elevator terminal fault."""
        display_gate = getattr(self, '_navigation_failure_display', None)
        notice = getattr(self, '_navigation_notice', None)
        handoff = getattr(self, '_handoff_notice', None)
        if display_gate is None or notice is None:
            return None
        observation = ArPathViewerNode._navigation_mission_observation(
            self, strict_stop=True,
        )
        boundary = ArPathViewerNode._handoff_failure_context(self, observation)
        handoff_evidence = (None if handoff is None or boundary is None
                            else handoff.failure_snapshot(boundary[0]))
        pending = getattr(self, '_map_transition_pending', False)
        if observation is None and handoff_evidence is None:
            display_gate.clear()
            notice.discard_failure()
            # Pending map transition deliberately withholds old geometry.
            # Retain only a bound explicit handoff event, never a generic abort.
            if handoff is not None and boundary is None:
                handoff.discard_failure()
            return None
        if handoff_evidence is not None:
            context = handoff_evidence[2]
            evidence = handoff_evidence
            # The source commits a terminal handoff hold before its ERROR log.
            # Use that positive evidence during the known map boundary, not
            # the absence of a heartbeat as evidence of termination.
            follower_stopped = pending or (observation is not None and observation[1] == 'STOPPED')
        else:
            context, hold, _view = observation
            evidence = notice.failure_snapshot(context)
            follower_stopped = hold == 'STOPPED'
        excluded = bool(excluded or (pending and handoff_evidence is None))
        lock = getattr(self, '_stop_observation_lock', None)
        with lock if lock is not None else nullcontext():
            stop_gate = getattr(self, '_stop_motion_gate', None)
            now = self._ros_now_sec()
            stamp = getattr(self, '_stop_last_stamp', None)
            verified = bool(physically_stopped and stop_gate is not None
                            and stamp is not None and 0.0 <= now - stamp <= stop_gate.stale_sec
                            and stop_gate.is_stopped())
            episode = stop_gate.candidate_since if verified else None
        terminal = (None if handoff is None or boundary is None
                    else handoff.terminal_snapshot(boundary[0]))
        if (terminal is not None and terminal[1] == 'ELEVATOR FAULT'
                and not pending and observation is not None
                and observation[1] == 'STOPPED' and verified):
            # HandoffNoticeGate requires the same route/goal/WP, fresh source
            # stamps and a preceding elevator request. The exact Follower log
            # commits finished=True; an elevator phase or timeout alone cannot
            # reach this path. UI exclusions must not undo a terminal result.
            ArPathViewerNode._latch_mission_failure(
                self, FailureResult(observation[2], terminal[1], terminal[0]),
            )
        loss_gate = getattr(self, '_localization_loss', None)
        loss = (None if loss_gate is None or handoff_evidence is not None else
                loss_gate.related_failure(evidence, context, now))
        display = display_gate.update(
            evidence, context, now=now,
            physically_stopped=verified and episode is not None,
            follower_stopped=follower_stopped,
            excluded=excluded or (loss is not None and not loss.fresh),
            immediate=handoff_evidence is not None, stop_episode=episode,
            max_gap_sec=.75, start_window_sec=8.0,
        )
        if display is not None and loss is not None:
            return replace(display, reason='LOCALIZATION LOST')
        return display

    def _frozen_failure_render_args(self):
        """Keep the terminal result visible even during camera/TF preview fallback."""
        result = getattr(self, '_route_completion', None)
        if (getattr(self, '_operation_mode', 'autonomous') != 'autonomous'
                or result is None or not result.get('failed')):
            return {}
        distance = result['distance']
        return {
            'navigation_status': 'NAVIGATION FAILED',
            'mission_display': MissionDisplay(
                passed=result['passed'], total=result['total'],
                next_number=result['waypoint_number'],
                odom_distance_m=distance.observed_m if distance.available else None,
                odom_lower_bound=distance.is_observed_lower_bound,
                elapsed_sec=result['elapsed_sec'], finished=True, failed=True,
                failure_reason=result['failure_reason'], reached=result.get('reached'),
                reached_exact=result.get('reached_exact', False),
            ),
        }

    def _navigation_mission_context(self):
        """Return the one fresh, actively navigating Follower goal identity."""
        if (getattr(self, '_operation_mode', 'autonomous') != 'autonomous'
                or getattr(self, '_route_completion', None) is not None
                or getattr(self, '_map_transition_pending', False)
                or getattr(self, '_mission_started_monotonic', None) is None):
            return None
        gate = getattr(self, '_waypoint_progress_gate', None)
        view = None if gate is None else gate.current_view
        if view is None:
            return None
        now = self._ros_now_sec()
        if not 0.0 <= now - view.stamp_sec <= gate.timeout_sec:
            return None
        if getattr(self, '_autonomous_session_identity', None) != (
                view.route_sha256, view.waypoint_count):
            return None
        return (
            view.route_sha256, view.waypoint_count, view.goal_generation,
            view.next_index, view.next_number,
        )

    def _latch_mission_failure(self, result):
        """Freeze a distinct failed-session result; never report normal completion."""
        view = result.view
        identity = (view.route_sha256, view.waypoint_count)
        with self._travel_session_lock:
            current = self._waypoint_progress_gate.current_view
            start = getattr(self, '_mission_start_index', None)
            started = getattr(self, '_mission_started_monotonic', None)
            if (self._route_completion is not None
                    or getattr(self, '_map_transition_pending', False)
                    or self._autonomous_session_identity != identity
                    or start is None or started is None
                    or not 0 <= start <= view.next_index < view.waypoint_count
                    or (current is not None and (
                        current.route_sha256 != view.route_sha256
                        or current.goal_generation != view.goal_generation
                        or current.next_index != view.next_index))):
                return
            snapshot = self._session_distance_meter.freeze()
            completed_at = time.monotonic()
            arrival = getattr(self, '_arrival_evidence', None)
            arrivals = None if arrival is None else arrival.summary(identity)
            self._route_completion = {
                'reached': None if arrivals is None else arrivals.reached,
                'reached_exact': arrivals is not None and arrivals.exact,
                'identity': identity,
                'goal_generation': view.goal_generation,
                'waypoint_number': view.next_number,
                'completed_ros_sec': self._ros_now_sec(),
                'completed_monotonic': completed_at,
                'elapsed_sec': max(0.0, completed_at - started),
                'total': view.waypoint_count - start,
                'passed': view.next_index - start,
                'distance': snapshot,
                'failed': True,
                'failure_reason': result.reason,
                'failure_evidence_stamp': result.stamp,
            }
            self._final_waypoint_success = None
            navigation = getattr(self, '_navigation_notice', None)
            if navigation is not None:
                navigation.clear(self._ros_now_sec())
        # Deliberately not route_completion_latched: failed runs are not
        # authorized for the existing destructive normal-completion compression.
        self._log_info(
            'route_failure_latched '
            f'route={view.route_sha256[:12]} goal_generation={view.goal_generation} '
            f'waypoint={view.next_number} reason={result.reason} '
            f'observed_m={snapshot.observed_m:.3f}'
        )

    def _on_follower_log(self, message: Log) -> None:
        """Observe explicit navigation/Follower notices and final arrival."""
        loss = getattr(self, '_localization_loss', None)
        if (loss is not None and str(message.name).lstrip('/') == 'amcl'
                and message.msg == 'initialPoseReceived' and message.level == 20):
            stamp = float(message.stamp.sec) + 1e-9 * float(message.stamp.nanosec)
            now = self._ros_now_sec()
            if 0.0 <= now - stamp <= 1.5:
                # An actual AMCL reset is a new localization attempt, not
                # proof of recovery. Retire only its correlated abort; keep
                # a separate confirmed controller/handoff fault intact.
                mission = ArPathViewerNode._navigation_mission_observation(self)
                nav = getattr(self, '_navigation_notice', None)
                if mission is not None and nav is not None:
                    context = mission[0]
                    if loss.related_failure(nav.failure_snapshot(context), context, now):
                        nav.discard_failure()
                loss.reset(stamp)
        arrival = getattr(self, '_arrival_evidence', None)
        if (arrival is not None and not getattr(self, '_map_transition_pending', False)
                and getattr(self, '_route_completion', None) is None):
            arrival.observe(
                message.name, message.msg, getattr(message, 'level', 0),
                float(message.stamp.sec) + 1e-9 * float(message.stamp.nanosec),
                self._ros_now_sec(), getattr(self, '_handoff_follower_name', ''),
                getattr(self, '_autonomous_session_identity', None),
            )
        navigation = getattr(self, '_navigation_notice', None)
        if navigation is not None and str(message.name).lstrip('/') in (
                'planner_server', 'controller_server', 'behavior_server', 'bt_navigator',
                getattr(self, '_handoff_follower_name', '').lstrip('/')):
            lock = getattr(self, '_map_transition_lock', None)
            with lock if lock is not None else nullcontext():
                if (not getattr(self, '_map_transition_pending', False)
                        and getattr(self, '_route_completion', None) is None):
                    context = ArPathViewerNode._navigation_mission_context(self)
                    observation = ArPathViewerNode._navigation_mission_observation(
                        self, strict_stop=True,
                    )
                    if observation is not None:
                        context, _hold, view = observation
                    else:
                        view = getattr(self._waypoint_progress_gate, 'current_view', None)
                    if loss is not None and str(message.name).lstrip('/') == 'planner_server':
                        stamp = float(message.stamp.sec) + 1e-9 * float(message.stamp.nanosec)
                        now = self._ros_now_sec()
                        old_loss = loss.snapshot(context, now)
                        loss.planner_start_outside(
                            message.name, message.msg, message.level, stamp, now,
                            context, self._localization.thresholds,
                        )
                        if old_loss is None and loss.snapshot(context, now) is not None:
                            self._log_warning('localization_loss_confirmed source=planner_start_outside')
                    navigation.observe(
                        message.name, message.msg, getattr(message, 'level', 0),
                        float(message.stamp.sec) + 1e-9 * float(message.stamp.nanosec),
                        self._ros_now_sec(), getattr(self, '_handoff_follower_name', ''),
                        context, None if view is None else view.stamp_sec,
                    )
                    if observation is None or observation[1] not in (None, 'STOPPED'):
                        # Keep ordinary event notices, but never retain a
                        # large-display candidate created during uncertain hold.
                        navigation.discard_failure()
        notice = getattr(self, '_handoff_notice', None)
        expected_name = getattr(self, '_handoff_follower_name', '')
        if (notice is not None and expected_name
                and str(message.name).lstrip('/') == expected_name.lstrip('/')):
            stamp = (float(message.stamp.sec)
                     + 1e-9 * float(message.stamp.nanosec))
            observation = ArPathViewerNode._navigation_mission_observation(self)
            handoff_context = ArPathViewerNode._handoff_failure_context(self, observation)
            notice.observe(
                message.name, message.msg, getattr(message, 'level', 0),
                stamp, self._ros_now_sec(), expected_name,
                None if handoff_context is None else handoff_context[0],
                None if handoff_context is None else handoff_context[1],
            )
        crosswalk = getattr(self, '_crosswalk_wait', None)
        if crosswalk is not None and expected_name and (
                str(message.name).lstrip('/') == expected_name.lstrip('/')):
            now = self._ros_now_sec()
            stamp = (float(message.stamp.sec)
                     + 1e-9 * float(message.stamp.nanosec))
            progress_gate = self._waypoint_progress_gate
            view, _hold = progress_gate.wait_evidence(now)
            crosswalk.observe(
                message.name, message.msg, getattr(message, 'level', 0),
                stamp, now, expected_name, view, progress_gate.timeout_sec,
                getattr(self, '_map_transition_pending', False),
            )
        if getattr(self, '_map_transition_pending', False):
            return
        verified = getattr(self, '_last_verified_final_goal', None)
        if verified is None:
            return
        now = self._ros_now_sec()
        _route, _generation, wp_number, wp_count, verified_at = verified
        if not 0.0 <= now - verified_at <= 7.0:
            return
        stamp = (float(message.stamp.sec)
                 + float(message.stamp.nanosec) * 1e-9)
        from .final_waypoint_log import verified_final_arrival
        distance = verified_final_arrival(
            message.name, message.msg, now - stamp,
            wp_number, wp_count,
            expected_node_name=self._str('final_waypoint_follower_node_name'),
        )
        if distance is None:
            return
        if getattr(self, '_final_waypoint_success', None) is not None:
            return
        self._final_waypoint_success = (now, wp_number)
        self._log_info(
            f'final_waypoint_threshold_verified waypoint={wp_number} '
            f'distance_m={distance:.2f} route_complete_claim=false'
        )
        meter = getattr(self, '_odom_distance_meter', None)
        if meter is not None and hasattr(meter, "diagnostics"):
            evidence = meter.diagnostics()
            self._log_info(
                'odom_distance_audit '
                f"observed_m={evidence['observed_m']:.3f} "
                f"accepted_steps={evidence['accepted_steps']} "
                f"rejected_gap={evidence['rejected_gap']} "
                f"rejected_jump={evidence['rejected_jump']} "
                f"rejected_bad_time={evidence['rejected_bad_time']} "
                f"stale_follower_events={evidence['stale_follower_events']}"
            )

        session_meter = getattr(self, '_session_distance_meter', None)
        if session_meter is not None and hasattr(session_meter, 'diagnostics'):
            evidence = session_meter.diagnostics()
            self._log_info(
                'session_odom_distance_audit scope=viewer_session '
                f"observed_m={evidence['observed_m']:.3f} "
                f"accepted_steps={evidence['accepted_steps']} "
                f"rejected_gap={evidence['rejected_gap']} "
                f"rejected_jump={evidence['rejected_jump']} "
                f"rejected_bad_time={evidence['rejected_bad_time']}"
            )

    def _on_reference_follower_state(
        self, message: WaypointFollowerState
    ) -> None:
        # Reject reordered messages before odometry, mission, completion or
        # reference-path consumers can observe the older snapshot.
        progress_gate = self._waypoint_progress_gate
        older = getattr(progress_gate, 'is_older_state', None)
        if older is not None and older(message):
            return
        meter = getattr(self, '_odom_distance_meter', None)
        if meter is not None:
            try:
                stamp = (float(message.header.stamp.sec)
                         + 1e-9 * float(message.header.stamp.nanosec))
                age = self._ros_now_sec() - stamp
                if (int(message.schema_version) == 1
                        and str(message.header.frame_id)
                        == self._str('localization_global_frame')
                        and 0.0 <= age <= 2.5):
                    meter.set_follower(str(message.route_sha256),
                                       int(message.waypoint_count),
                                       int(message.activity))
            except (AttributeError, TypeError, ValueError):
                pass  # Unverified state must never advance the meter.
        snapshot = self._path_store.snapshot()
        path_generation = 0 if snapshot is None else snapshot.generation
        progress_accepted = self._waypoint_progress_gate.update(
            message, self._ros_now_sec(), path_generation
        )
        # Retire old persistent abort evidence even if no camera frame was
        # rendered during this recovery or goal change. Do not mutate the
        # render-thread display timer from the ROS route callback.
        notice = getattr(self, '_navigation_notice', None)
        if notice is not None:
            observation = ArPathViewerNode._navigation_mission_observation(
                self, strict_stop=True,
            )
            if observation is None or observation[1] not in (None, 'STOPPED'):
                # An unverified wait or transition (including transport loss)
                # or other non-stop hold is positive evidence that continuous
                # verified stop cannot be established. Retire the old abort
                # even when no camera frame was rendered during this interval.
                notice.discard_failure()
            else:
                notice.failure_snapshot(observation[0])
        if getattr(self, '_map_transition_pending', False):
            # Follower heartbeats can still be delivered from the old route.
            # Stage only a validated candidate; it cannot change mission
            # ownership, distance, or final arrival until selection agrees.
            self._map_pending_follower = message if progress_accepted else None
        elif progress_accepted:
            self._update_autonomous_travel_session(message)
            self._mission_last_view = self._waypoint_progress_gate.current_view
            if getattr(self, '_mission_started_monotonic', None) is None:
                self._mission_started_monotonic = time.monotonic()
            destination = getattr(self, '_route_destination', None)
            if destination is not None and (
                destination.route_sha256 != str(message.route_sha256)
                or destination.waypoint_count != int(message.waypoint_count)
            ):
                self._route_destination = None
            if (str(message.navigation_mode) == 'to_pose'
                    and int(message.next_waypoint_index)
                    == int(message.waypoint_count) - 1):
                self._last_verified_final_goal = (
                    str(message.route_sha256),
                    int(message.goal_generation),
                    int(message.next_waypoint_number),
                    int(message.waypoint_count),
                    self._ros_now_sec(),
                )
            else:
                self._last_verified_final_goal = None
                self._final_waypoint_success = None
        elif (
            not getattr(self, '_map_transition_pending', False)
            and int(getattr(message, 'activity', -1))
            == WaypointFollowerState.ACTIVITY_FINISHED
        ):
            self._accept_verified_route_completion(message)
        if self._reference_enabled:
            accepted = self._reference_gate.update_follower(
                message, self._ros_now_sec()
            )
            self._diagnostics.reference_update(
                "follower_state",
                accepted,
                self._reference_gate.reason,
            )
        elif not progress_accepted:
            self._diagnostics.reference_update(
                "waypoint_progress",
                False,
                self._waypoint_progress_gate.reason,
            )
        ArPathViewerNode._try_finish_map_transition(self)

    def _toggle_manual_mapping(self):
        """R: READY/ENDED -> RUNNING; RUNNING -> ENDED, observation only.

        A mapping session begins on the first R, NOT at camera startup.
        This never stops the robot, teleop, SLAM or Launcher2.
        """
        if self._operation_mode != "manual_mapping":
            raise RuntimeError("manual mapping key used outside manual mode")
        with self._travel_session_lock:
            current = self._mapping_phase
            if current in ('ready', 'ended'):
                self._session_distance_meter.reset()
                self._mapping_finished = None
                self._mapping_start_stamp = float(self._ros_now_sec())
                self._mapping_phase = 'running'
                snapshot = None
                phase = 'running'
            elif current == 'running':
                snapshot = self._session_distance_meter.freeze()
                self._mapping_finished = snapshot
                self._mapping_phase = 'ended'
                phase = 'ended'
            else:
                raise RuntimeError(f'invalid mapping phase: {current}')
        if phase == 'ended':
            self._log_info(
                "manual_mapping_session_ended "
                f"observed_m={snapshot.observed_m:.3f} "
                f"accepted_steps={snapshot.accepted_steps} "
                f"lower_bound={snapshot.is_observed_lower_bound}"
            )
        else:
            self._log_info("manual_mapping_session_started")
        return phase, snapshot

    def _update_autonomous_travel_session(self, message) -> None:
        """Start/reset odometry only at a verified autonomous route epoch."""
        identity = (str(message.route_sha256), int(message.waypoint_count))
        generation = int(message.goal_generation)
        with self._travel_session_lock:
            completion = self._route_completion
            new_run = (
                completion is not None
                and (
                    identity != completion['identity']
                    or generation > completion['goal_generation']
                )
            )
            if self._autonomous_session_identity is None or (
                self._autonomous_session_identity != identity
            ) or new_run:
                map_transition = bool(
                    getattr(self, '_map_transition_pending', False)
                    and self._autonomous_session_identity is not None
                    and getattr(self, '_mission_started_monotonic', None)
                    is not None
                    and completion is None
                )
                # A floor/map boundary can legitimately replace the route
                # file while the physical mission continues.  Preserve only
                # the session odometry/time; progress stays hidden until a
                # new map-bound reference contract is verified.
                if not map_transition:
                    self._session_distance_meter.reset()
                self._autonomous_session_identity = identity
                if new_run:
                    navigation = getattr(self, '_navigation_notice', None)
                    if navigation is not None:
                        navigation.clear(self._ros_now_sec())
                    failure_display = getattr(
                        self, '_navigation_failure_display', None
                    )
                    if failure_display is not None:
                        failure_display.clear()
                    handoff = getattr(self, '_handoff_notice', None)
                    if handoff is not None:
                        # A valid source stamp may slightly lead receipt time.
                        # Retire through that evidence, not newer-run notices.
                        handoff.discard_failure(notice_through=(
                            max(completion['completed_ros_sec'], completion.get(
                                'failure_evidence_stamp', completion['completed_ros_sec']
                            )) if completion.get('failed') else None
                        ))
                self._route_completion = None
                self._mission_ui_cached = None
                self._final_waypoint_success = None
                self._mission_start_index = int(message.next_waypoint_index)
                arrival = getattr(self, '_arrival_evidence', None)
                if arrival is not None:
                    arrival.reset(identity, self._mission_start_index)
                if (
                    not map_transition
                    and (
                        new_run
                        or getattr(
                            self, '_mission_started_monotonic', None
                        ) is None
                    )
                ):
                    self._mission_started_monotonic = time.monotonic()
                if not map_transition:
                    lock = getattr(self, '_stop_observation_lock', None)
                    with lock if lock is not None else nullcontext():
                        stop_gate = getattr(self, '_stop_motion_gate', None)
                        if stop_gate is not None and hasattr(stop_gate, 'clear'):
                            stop_gate.clear()
                        self._stop_candidate_distance = None
                        self._stop_ui_distance = None
                self._log_info(
                    'autonomous_odom_session_started '
                    f'route={identity[0][:12]} waypoint_count={identity[1]} '
                    f'goal_generation={generation} '
                    f'map_transition={str(map_transition).lower()} '
                    f'odom_and_elapsed_preserved={str(map_transition).lower()}'
                )
            arrival = getattr(self, '_arrival_evidence', None)
            if arrival is not None:
                stamp = ArPathViewerNode._message_stamp(message)
                if stamp is not None:
                    arrival.goal(identity, int(message.next_waypoint_index),
                                 int(message.next_waypoint_number), generation, stamp)

    def _accept_verified_route_completion(self, message) -> None:
        """Latch completion and one immutable odometry result."""
        last_goal = self._last_verified_final_goal
        if last_goal is None:
            return
        route, generation, number, count, _verified_at = last_goal
        expected = (route, generation, number, count)
        actual = (
            str(message.route_sha256), int(message.goal_generation),
            int(message.next_waypoint_number), int(message.waypoint_count),
        )
        if (
            actual != expected
            or int(message.next_waypoint_index) != count
            or self._waypoint_progress_gate.navigation_hold_status(
                self._ros_now_sec()
            ) != 'ROUTE COMPLETE'
        ):
            return
        with self._travel_session_lock:
            if self._route_completion is not None:
                return
            snapshot = self._session_distance_meter.freeze()
            completed_at = time.monotonic()
            started_at = getattr(self, '_mission_started_monotonic', None)
            start_index = int(getattr(self, '_mission_start_index', 0))
            arrival = getattr(self, '_arrival_evidence', None)
            arrivals = None if arrival is None else arrival.summary(
                (route, count), complete=True, final_index=count - 1,
            )
            self._route_completion = {
                'identity': (route, count),
                'goal_generation': generation,
                'waypoint_number': number,
                'completed_ros_sec': self._ros_now_sec(),
                'completed_monotonic': completed_at,
                'elapsed_sec': (None if started_at is None
                                else max(0.0, completed_at - started_at)),
                'total': max(1, count - start_index),
                'distance': snapshot,
                'reached': None if arrivals is None else arrivals.reached,
                'reached_exact': arrivals is not None and arrivals.exact,
            }
        self._log_info(
            'route_completion_latched '
            f'route={route[:12]} goal_generation={generation} '
            f'waypoint={number} observed_m={snapshot.observed_m:.3f} '
            f'accepted_steps={snapshot.accepted_steps} '
            f'lower_bound={snapshot.is_observed_lower_bound}'
        )

    @staticmethod
    def _message_stamp(message) -> float | None:
        try:
            stamp = message.header.stamp
            value = float(stamp.sec) + 1e-9 * float(stamp.nanosec)
            return value if math.isfinite(value) and value > 0.0 else None
        except (AttributeError, TypeError, ValueError):
            return None

    def _map_data_allowed(self, stamp: float | None) -> bool:
        if getattr(self, '_map_transition_pending', False):
            return False
        barrier = getattr(self, '_map_data_not_before', None)
        return barrier is None or (stamp is not None and stamp > barrier)

    def _on_map_selection_state(self, message: ReferencePathState) -> None:
        """Observe the Supervisor selection, never the reference Path result."""
        if getattr(self, '_operation_mode', 'autonomous') != 'autonomous':
            return
        stamp = ArPathViewerNode._message_stamp(message)
        if (
            stamp is None or stamp > self._ros_now_sec() + 0.5
            or int(message.schema_version) != ReferencePathState.SCHEMA_VERSION
            or message.header.frame_id != 'map'
        ):
            return
        previous_stamp = getattr(self, '_map_selection_stamp', None)
        if previous_stamp is not None and stamp <= previous_stamp:
            return
        epoch = int(message.planner_generation)
        previous_epoch = getattr(self, '_map_selection_epoch', None)
        valid = bool(message.valid)
        if valid and (
            len(message.route_sha256) != 64
            or any(c not in '0123456789abcdef' for c in message.route_sha256)
            or int(message.waypoint_count) <= 0
        ):
            return
        self._map_selection_stamp = stamp
        self._map_selection_epoch = epoch
        changed = previous_epoch is not None and epoch != previous_epoch
        if not valid or changed or (previous_epoch is None and epoch > 1):
            self._map_selection_ready = None
            self._map_transition_stamp = stamp
            ArPathViewerNode._enter_map_transition(
                self, str(message.invalid_reason) or 'verified_map_epoch_changed'
            )
        if valid:
            self._map_selection_ready = (
                str(message.route_sha256), int(message.waypoint_count), stamp
            )
            ArPathViewerNode._try_finish_map_transition(self)

    def _try_finish_map_transition(self) -> None:
        if not getattr(self, '_map_transition_pending', False):
            return
        ready = getattr(self, '_map_selection_ready', None)
        current = self._waypoint_progress_gate.current_view
        follower = getattr(self, '_map_pending_follower', None)
        if ready is None or current is None or follower is None:
            return
        route, count, stamp = ready
        boundary = getattr(self, '_map_transition_stamp', None)
        if (route != current.route_sha256 or count != current.waypoint_count
                or not 0.0 <= self._ros_now_sec() - current.stamp_sec
                <= self._waypoint_progress_gate.timeout_sec
                or (boundary is not None and current.stamp_sec < boundary)):
            return
        # Session update must see pending=True to preserve same-mission
        # odometry/time, but only after the independent selection matched.
        self._update_autonomous_travel_session(follower)
        self._map_pending_follower = None
        self._map_data_not_before = stamp
        self._map_transition_pending = False
        self._map_failure_context = None
        handoff = getattr(self, '_handoff_notice', None)
        if handoff is not None:
            handoff.discard_failure()
        self._mission_start_index = current.next_index
        arrival = getattr(self, '_arrival_evidence', None)
        if arrival is not None:
            identity = (current.route_sha256, current.waypoint_count)
            arrival.reset(identity, current.next_index)
            arrival.goal(identity, current.next_index, current.next_number,
                         current.goal_generation, current.stamp_sec)
        self._mission_last_view = current
        self._mission_ui_cached = None
        self._log_info(
            'viewer_map_generation_verified source=supervisor_selection '
            f'route={route[:12]} goal_generation={current.goal_generation} '
            f'next_index={current.next_index}'
        )

    def _on_reference_path_state(self, message: ReferencePathState) -> None:
        if (
            bool(getattr(message, 'valid', False))
            and not ArPathViewerNode._map_data_allowed(
                self, ArPathViewerNode._message_stamp(message)
            )
        ):
            self._diagnostics.reference_update(
                'path_state', False, 'map_generation_barrier'
            )
            return
        accepted = self._reference_gate.update_reference(
            message, self._ros_now_sec()
        )
        invalid_reason = str(getattr(message, 'invalid_reason', ''))
        if (
            not bool(getattr(message, 'valid', False))
            and getattr(self, '_map_selection_subscription', None) is None
            and (
                invalid_reason.startswith('live_map_')
                or invalid_reason in (
                    'waiting_for_launcher_selection_after_live_map_change',
                    'waiting_for_follower_route_after_map_change',
                )
            )
        ):
            ArPathViewerNode._enter_map_transition(self, invalid_reason)
        try:
            destination = destination_from_reference_state(message)
        except (AttributeError, TypeError, ValueError):
            destination = None
        current_view = self._waypoint_progress_gate.current_view
        if (
            destination is not None
            and current_view is not None
            and destination.route_sha256 == current_view.route_sha256
            and destination.waypoint_count == current_view.waypoint_count
        ):
            previous = getattr(self, '_route_destination', None)
            self._route_destination = destination
            if previous != destination:
                self._log_info(
                    'final_waypoint_direct verified=true '
                    f'route={destination.route_sha256[:12]} '
                    f'waypoint={destination.waypoint_number} '
                    'meaning=map_plane_straight_line_not_nav2_path'
                )
        point_count = len(getattr(getattr(message, "path", None), "poses", ()))
        metadata = self._reference_gate.metadata
        detail = self._reference_gate.reason
        if accepted and metadata is not None:
            detail = (
                f"route={metadata.identity.route_sha256[:12]} "
                f"next_index={metadata.identity.next_index} "
                f"goal_generation={metadata.identity.goal_generation} "
                f"planner_generation={metadata.planner_generation} "
                f"points={point_count} "
                f"path_length_m={metadata.declared_length_m:.3f}"
            )
        self._diagnostics.reference_update("path_state", accepted, detail)

    def _enter_map_transition(self, reason: str) -> None:
        """Clear map-bound display state while preserving mission odometry/time."""
        lock = getattr(self, '_map_transition_lock', None)
        with lock if lock is not None else nullcontext():
            ArPathViewerNode._enter_map_transition_locked(self, reason)

    def _enter_map_transition_locked(self, reason: str) -> None:
        if getattr(self, '_operation_mode', 'autonomous') != 'autonomous':
            return
        if not getattr(self, '_map_transition_pending', False):
            observation = ArPathViewerNode._navigation_mission_observation(self)
            self._map_failure_context = (None if observation is None else
                                         (observation[0], observation[2].stamp_sec))
            failure_display = getattr(self, '_navigation_failure_display', None)
            if failure_display is not None:
                failure_display.clear()
            view = (
                self._waypoint_progress_gate.current_view
                or self._waypoint_progress_gate.last_verified_view
            )
            self._map_transition_previous_identity = (
                None if view is None else (
                    view.route_sha256, view.goal_generation,
                    view.waypoint_count,
                )
            )
            self._log_warning(
                'viewer_map_generation_invalidated '
                f'reason={reason} odom_and_elapsed_preserved=true'
            )
        self._map_transition_pending = True
        navigation = getattr(self, '_navigation_notice', None)
        if navigation is not None:
            navigation.clear(self._ros_now_sec())
        crosswalk = getattr(self, '_crosswalk_wait', None)
        if crosswalk is not None:
            crosswalk.clear(self._ros_now_sec())
        self._map_render_epoch = getattr(self, '_map_render_epoch', 0) + 1
        self._map_pending_follower = None
        self._waypoint_progress_gate.clear('map_generation_change_pending')
        self._path_store.clear()
        self._reference_gate.clear('map_generation_change_pending')
        self._route_destination = None
        self._last_verified_final_goal = None
        self._final_waypoint_success = None
        self._mission_last_view = None
        self._mission_start_index = None
        self._mission_ui_cached = None
        self._last_minimap_snapshot_ui = None
        self._last_costmap_visual_context = ''
        # Physical odometry is independent of map coordinates. Do not reset
        # a confirmed stop or its distance solely because the map changed.
        for name in ('_guidance_stability', '_path_transition_gate'):
            gate = getattr(self, name, None)
            if gate is not None:
                gate.clear()
        store = getattr(self, '_costmap_store', None)
        if store is not None:
            store.clear('map_generation_change_pending')
        queue = getattr(self, '_costmap_transform_queue', None)
        if queue is not None:
            queue.clear('map_generation_change_pending', reset_epoch=True)
        ready = getattr(self, '_costmap_ready_history', None)
        if ready is not None:
            ready.clear()
        getattr(self, '_costmap_path_bindings', {}).clear()
        visual_hold = getattr(self, '_costmap_visual_hold', None)
        if visual_hold is not None:
            visual_hold.clear()
        for name in ('_costmap_alert_gate', '_costmap_alert_history_gate'):
            gate = getattr(self, name, None)
            if gate is not None:
                gate.clear()

    def _ros_now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _points_in_base(self, points: np.ndarray, frame_id: str) -> np.ndarray:
        # Do not block the 30 fps rendering timer for an optional TF.
        # If TF is unavailable, existing fail-closed route gating hides it.
        transform = self._tf_buffer.lookup_transform(
            self._base_frame, frame_id, Time(), timeout=Duration(seconds=0.0)
        )
        return transform_message_points(points, transform)

    def _points_in_base_at(
        self, points: np.ndarray, frame_id: str, stamp_sec: float
    ) -> np.ndarray:
        """Transform geometry at an explicit sensor timestamp, never latest."""
        if frame_id == self._base_frame:
            return np.asarray(points, dtype=np.float64).copy()
        query_time = Time(nanoseconds=int(round(float(stamp_sec) * 1e9)))
        transform = self._tf_buffer.lookup_transform(
            self._base_frame,
            frame_id,
            query_time,
            timeout=Duration(seconds=0.0),
        )
        return transform_message_points(points, transform)

    def _costmap_arrays_in_base(
        self, snapshot
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform drawing and evidence cells with one timestamped TF."""
        if snapshot.frame_id == self._base_frame:
            return (
                snapshot.points.copy(),
                snapshot.analysis_points.copy(),
            )
        query_time = Time(nanoseconds=int(round(snapshot.stamp_sec * 1e9)))
        transform = self._tf_buffer.lookup_transform(
            self._base_frame,
            snapshot.frame_id,
            query_time,
            timeout=Duration(seconds=0.0),
        )
        stamp = transform.header.stamp
        stamp_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        age = self._ros_now_sec() - stamp_sec
        if stamp_sec <= 0.0 or age > self._costmap_tf_max_age:
            raise ValueError(
                f"costmap TF stale age={age:.3f}s "
                f"limit={self._costmap_tf_max_age:.3f}s"
            )
        if age < -self._costmap_settings.future_tolerance_sec:
            raise ValueError(
                f"costmap TF future offset={-age:.3f}s"
            )
        combined = np.concatenate(
            (snapshot.points, snapshot.analysis_points), axis=0
        )
        transformed = transform_message_points(combined, transform)
        split = snapshot.points.shape[0]
        return transformed[:split], transformed[split:]

    def _costmap_arrays_at_image_time(
        self, snapshot, image_timing, *, max_costmap_age_sec=None
    ):
        """Re-express Costmap cells in base at this image's host timestamp.

        The exact Costmap-time transform remains the admission prerequisite.
        A second exact lookup at the image timestamp prevents those old
        base-frame coordinates from being drawn on a later camera pose.
        """
        if snapshot.frame_id == self._base_frame:
            # Base-frame cells have no fixed-frame anchor with which to undo
            # intervening robot motion.  Refuse rather than assume stationary.
            raise ValueError("costmap_base_frame_cannot_be_time_reprojected")
        costmap_query = Time(
            nanoseconds=int(round(float(snapshot.stamp_sec) * 1e9))
        )
        image_query = Time(
            nanoseconds=int(round(float(image_timing.stamp_sec) * 1e9))
        )
        transform_at_costmap = self._tf_buffer.lookup_transform(
            self._base_frame,
            snapshot.frame_id,
            costmap_query,
            timeout=Duration(seconds=0.0),
        )
        transform_at_image = self._tf_buffer.lookup_transform(
            self._base_frame,
            snapshot.frame_id,
            image_query,
            timeout=Duration(seconds=0.0),
        )
        settings = self._costmap_camera_sync_settings
        if max_costmap_age_sec is not None:
            settings = replace(
                settings, max_costmap_age_sec=float(max_costmap_age_sec)
            )
        return align_costmap_to_image_time(
            snapshot,
            image_timing=image_timing,
            transform_at_costmap=transform_at_costmap,
            transform_at_image=transform_at_image,
            settings=settings,
        )

    def _check_localization_tf(
        self,
    ) -> tuple[bool, str, tuple[float, float, float] | None]:
        global_frame = self._localization.thresholds.expected_frame
        if global_frame == self._base_frame:
            return True, "", None
        try:
            # Never block the ROS render timer for an optional TF sample.
            # A missing transform fails closed and will be checked next tick.
            transform = self._tf_buffer.lookup_transform(
                global_frame,
                self._base_frame,
                Time(),
                timeout=Duration(seconds=0.0),
            )
        except Exception as exc:
            self._diagnostics.tf_failure(self._base_frame, global_frame, exc)
            return (
                False,
                f"source_frame={self._base_frame!r}, target_frame={global_frame!r}; "
                f"{type(exc).__name__}: {exc}",
                None,
            )
        stamp = transform.header.stamp
        stamp_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        if not ArPathViewerNode._map_data_allowed(self, stamp_sec):
            return False, "localization TF precedes map selection barrier", None
        age = self._ros_now_sec() - stamp_sec
        if stamp_sec <= 0.0 or age > self._localization.thresholds.tf_max_age_sec:
            return (
                False,
                f"localization TF stale: age={age:.3f}s "
                f"limit={self._localization.thresholds.tf_max_age_sec:.3f}s",
                None,
            )
        if age < -self._localization.thresholds.future_tolerance_sec:
            return (
                False,
                f"localization TF is in the future: offset={-age:.3f}s",
                None,
            )
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        quaternion = (rotation.x, rotation.y, rotation.z, rotation.w)
        norm = math.sqrt(sum(float(value) ** 2 for value in quaternion))
        if not math.isfinite(norm) or norm < 1e-9:
            return False, "localization TF has an invalid quaternion", None
        xq, yq, zq, wq = (float(value) / norm for value in quaternion)
        yaw = math.atan2(
            2.0 * (wq * zq + xq * yq),
            1.0 - 2.0 * (yq * yq + zq * zq),
        )
        tf_pose = (float(translation.x), float(translation.y), float(yaw))
        if not all(math.isfinite(value) for value in tf_pose):
            return False, "localization TF pose contains NaN or Inf", None
        return True, "", tf_pose

    def _localization_warning_for_frame(
        self,
        status,
        *,
        tf_checked: bool,
        tf_available: bool,
        tf_detail: str,
    ):
        gate = getattr(self, "_localization_warning_gate", None)
        if gate is None:
            gate = LocalizationWarningGate()
            self._localization_warning_gate = gate
        warning = gate.update(
            status,
            tf_checked=tf_checked,
            tf_available=tf_available,
            tf_detail=tf_detail,
        )
        key = None if warning is None else (warning.mode, warning.reason)
        previous = getattr(self, "_last_localization_warning_key", None)
        if key != previous:
            if warning is None:
                self._log_info("localization_warning cleared")
            elif warning.active:
                self._log_warning(
                    "localization_warning active=true "
                    f"reason={warning.reason!r} detail={warning.detail!r}"
                )
            else:
                self._log_info(
                    "localization_warning active=false history=true "
                    f"reason={warning.reason!r}"
                )
            self._last_localization_warning_key = key
        # Display only severe, sustained warnings. Keep ALL actual
        # localization/TF/Costmap validity gates and diagnostics unchanged.
        # Routine recovery history and short AMCL timing gaps are not banners.
        display_warning = None
        if warning is not None and warning.active:
            now_mono = time.monotonic()
            since = getattr(self, '_localization_ui_bad_since', None)
            if since is None:
                since = now_mono
                self._localization_ui_bad_since = since
            if now_mono - since >= 5.0:
                display_warning = warning
        else:
            self._localization_ui_bad_since = None
        self._last_localization_warning_for_display = display_warning
        self._last_localization_warning_checked_monotonic = time.monotonic()
        return display_warning

    def _display_minimap_snapshot(
        self, current, *, now: float, allow_recent: bool
    ):
        """Keep a short, explicitly historical top-down snapshot for UI only.

        No history is ever passed to semantic alerts, motion, TF, or paths.
        """
        if current is not None:
            self._last_minimap_snapshot_ui = (float(now), current)
            return current, ""
        if not allow_recent:
            self._last_minimap_snapshot_ui = None
            return None, ""
        cached = getattr(self, "_last_minimap_snapshot_ui", None)
        if cached is None:
            return None, ""
        age = float(now) - float(cached[0])
        hold_sec = getattr(self, "_minimap_visual_hold_sec", 1.0)
        if not math.isfinite(age) or not 0.0 <= age <= hold_sec:
            self._last_minimap_snapshot_ui = None
            return None, ""
        return cached[1], f"LAST SNAPSHOT {age:.1f}s"

    def _recent_alert_history_for_ui(self):
        """Render history in preview without calling it a live warning."""
        history_gate = getattr(self, "_costmap_alert_history_gate", None)
        if history_gate is None:
            return None
        return history_gate.update(
            None,
            evaluation_status="unconfirmed",
            goal_identity=follower_goal_identity(
                getattr(self, "_waypoint_progress_gate", None),
                self._ros_now_sec(),
            ),
        )

    def _tick(self) -> None:
        if self._shutdown_requested:
            return
        render_epoch = getattr(self, '_map_render_epoch', 0)
        ArPathViewerNode._refresh_map_localization_epoch(self)
        if render_epoch != getattr(self, '_last_render_map_epoch', 0):
            # An earlier in-flight render may have written derived UI history
            # just after the transition cleared it. Reset that history again
            # on the render thread, before using any new map-bound data.
            self._last_render_map_epoch = render_epoch
            self._last_minimap_snapshot_ui = None
            self._last_costmap_visual_context = ''
            for name in (
                '_guidance_stability', '_path_transition_gate',
                '_costmap_visual_hold', '_costmap_ready_history',
                '_costmap_alert_gate', '_costmap_alert_history_gate',
            ):
                gate = getattr(self, name, None)
                if gate is not None:
                    gate.clear()
        # GUI keyboard actions are written by the main thread.  Use one
        # coherent snapshot for the entire rendered frame instead of reading
        # those booleans repeatedly while the main thread can change them.
        ui_state = ArPathViewerNode._ui_state_snapshot(self)
        debug_overlay = ui_state["_debug_overlay"]
        operation_mode = getattr(self, "_operation_mode", "autonomous")
        autonomous_mode = operation_mode == "autonomous"
        robot_view_enabled = bool(
            autonomous_mode
            and
            getattr(self, "_perception_minimap_enabled", False)
            and ui_state["_perception_minimap_visible"]
        )
        robot_view_expanded = ui_state["_robot_view_expanded"]
        capture_started_monotonic = time.monotonic()
        previous_tick_started = getattr(self, "_last_tick_started_monotonic", None)
        tick_interval_sec = (
            None if previous_tick_started is None
            else capture_started_monotonic - float(previous_tick_started)
        )
        self._last_tick_started_monotonic = capture_started_monotonic
        capture_started_ros = self._ros_now_sec()
        captured_image = self._image_source.read()
        source_read_metrics = getattr(
            self._image_source, "last_read_metrics", None
        )
        # The timestamped camera is captured continuously by a bounded worker.
        # A timer firing between two physical frames is not a disconnect and
        # must not replay pixels with a fabricated new timestamp.  Keep the
        # already-presented GUI frame while TF and other ROS callbacks run.
        if (
            captured_image is None
            and bool(getattr(self._image_source, "temporary_empty", False))
        ):
            self._diagnostics.camera_timer_no_frame()
            return
        capture_finished_ros = self._ros_now_sec()
        capture_finished_monotonic = time.monotonic()
        previous_timing = getattr(self, "_last_image_frame_timing", None)
        image_timing = estimate_image_frame_timing(
            ros_started_sec=capture_started_ros,
            ros_finished_sec=capture_finished_ros,
            monotonic_started_sec=capture_started_monotonic,
            monotonic_finished_sec=capture_finished_monotonic,
            source_kind=(
                "camera_timestamped"
                if getattr(self, "_image_input_kind", "") == "ros_image"
                and getattr(self._image_source, "frame_timestamp_kind", "")
                == "v4l2_monotonic_soe"
                else getattr(self, "_image_input_kind", "simulation")
            ),
            settings=getattr(
                self,
                "_costmap_camera_sync_settings",
                CostmapCameraSyncSettings(),
            ),
            previous_stamp_sec=(
                None if previous_timing is None else previous_timing.stamp_sec
            ),
            previous_timing=previous_timing,
            source_timestamp_monotonic_sec=getattr(
                self._image_source, "frame_timestamp_monotonic", None
            ),
            timestamp_source=getattr(
                self._image_source, "frame_timestamp_kind", ""
            ),
        )
        captured_image_timing = image_timing
        self._last_image_frame_timing = image_timing
        # The newest successfully acquired image has a separate role from the
        # delayed image used for exact-time AR.  A missing/untrusted exposure
        # timestamp must suppress overlays, never replace valid C920 pixels
        # with a synthetic black frame.
        preview_image = captured_image
        if preview_image is not None:
            source_shape = (
                self._source_intrinsics.height,
                self._source_intrinsics.width,
            )
            if preview_image.shape[:2] != source_shape:
                preview_image = cv2.resize(
                    preview_image,
                    (
                        self._source_intrinsics.width,
                        self._source_intrinsics.height,
                    ),
                )
            if self._undistorter is not None:
                preview_image = self._undistorter.apply(preview_image)
        image = preview_image
        display_image_timing = image_timing
        waiting_for_delayed_frame = False
        frame_sync_wait_reason = ""
        delayed_frame = None
        retry_delayed_frame = False
        camera_pipeline_mode = "direct"
        # Manual mapping has no image-time navigation overlay to synchronize.
        # Keep its latest-only C920 preview direct instead of running the
        # autonomous perception delay queue.
        frame_delay = (
            getattr(self, "_perception_frame_delay", None)
            if autonomous_mode else None
        )
        if frame_delay is not None:
            camera_pipeline_mode = "preview_sync_wait"
            if preview_image is None:
                # Do not replay a buffered old frame when the current camera
                # acquisition failed.  CAMERA UNAVAILABLE is explicit.
                frame_delay.clear()
            elif not image_timing.usable:
                # An invalid acquired timestamp starts a new unsafe epoch.
                frame_delay.clear()
                waiting_for_delayed_frame = True
                frame_sync_wait_reason = image_timing.reason
            else:
                frame_delay.add(preview_image, image_timing)
            if preview_image is not None and image_timing.usable:
                delayed_frame = frame_delay.peek_latest_eligible(time.monotonic())
                if delayed_frame is not None:
                    image = delayed_frame.image
                    image_timing = delayed_frame.timing
                    display_image_timing = image_timing
                    camera_pipeline_mode = "synchronized"
                else:
                    waiting_for_delayed_frame = True
                    frame_sync_wait_reason = "image_time_tf_buffering"
        state = "NO PATH"
        detail = ""
        guidance = None
        waypoint_status = ""
        final_waypoint_status = ""
        navigation_status = ""
        base_localization_status = (
            self._localization.status() if autonomous_mode else None
        )
        localization_warning = None
        render_started_monotonic = time.monotonic()
        render_duration_sec = 0.0
        handoff_notice = getattr(self, '_handoff_notice', None)
        handoff_token = None
        handoff_drawn = []
        navigation_token = None
        navigation_notice = getattr(self, '_navigation_notice', None)
        localization_gate = getattr(self, '_localization_status_gate', None)
        localization_notice = None
        live_alert_for_output = None
        # STOPPED is a measured physical observation, not a projection.
        # Even the early FRAME SYNC WAIT branch must show it.
        early_stop_display = None
        early_physical_stop = False
        if (autonomous_mode and (image is None or self._camera_error
                or self._config_error or waiting_for_delayed_frame)):
            early_stop_display, early_physical_stop = (
                ArPathViewerNode._stop_display_for_frame(self)
            )
            if handoff_notice is not None:
                handoff_notice.snapshot()  # expire the displayed ordinary notice
            ArPathViewerNode._navigation_failure_for_frame(self, early_physical_stop)
        frozen_failure_args = ArPathViewerNode._frozen_failure_render_args(self)
        if image is None:
            image = np.zeros((self._intrinsics.height, self._intrinsics.width, 3), np.uint8)
            state = "CAMERA UNAVAILABLE"
            detail = "image source returned no frame"
            localization_warning = (
                ArPathViewerNode._localization_warning_for_frame(
                    self,
                    base_localization_status,
                    tf_checked=False,
                    tf_available=False,
                    tf_detail="",
                ) if autonomous_mode else None
            )
            frame = render_frame(
                image, [], state, debug_overlay=debug_overlay,
                localization_warning=(
                    localization_warning if autonomous_mode else None
                ),
                robot_view_enabled=robot_view_enabled,
                robot_view_expanded=robot_view_expanded,
                stop_display=early_stop_display,
                operation_mode=operation_mode,
                **frozen_failure_args,
            )
            render_duration_sec = time.monotonic() - render_started_monotonic
        elif self._camera_error:
            state = "CAMERA UNAVAILABLE"
            detail = self._camera_error
            localization_warning = (
                ArPathViewerNode._localization_warning_for_frame(
                    self,
                    base_localization_status,
                    tf_checked=False,
                    tf_available=False,
                    tf_detail="",
                ) if autonomous_mode else None
            )
            render_started_monotonic = time.monotonic()
            frame = render_frame(
                image, [], state, detail=detail,
                debug_overlay=debug_overlay,
                localization_warning=(
                    localization_warning if autonomous_mode else None
                ),
                robot_view_enabled=robot_view_enabled,
                robot_view_expanded=robot_view_expanded,
                stop_display=early_stop_display,
                operation_mode=operation_mode,
                **frozen_failure_args,
            )
            render_duration_sec = time.monotonic() - render_started_monotonic
        elif self._config_error:
            state = "INVALID CONFIG"
            detail = self._config_error
            localization_warning = (
                ArPathViewerNode._localization_warning_for_frame(
                    self,
                    base_localization_status,
                    tf_checked=False,
                    tf_available=False,
                    tf_detail="",
                ) if autonomous_mode else None
            )
            render_started_monotonic = time.monotonic()
            frame = render_frame(
                image, [], state, detail=detail,
                debug_overlay=debug_overlay,
                localization_warning=(
                    localization_warning if autonomous_mode else None
                ),
                robot_view_enabled=robot_view_enabled,
                robot_view_expanded=robot_view_expanded,
                stop_display=early_stop_display,
                operation_mode=operation_mode,
                **frozen_failure_args,
            )
            render_duration_sec = time.monotonic() - render_started_monotonic
        elif getattr(self, "_operation_mode", "autonomous") == "manual_mapping":
            # Camera-only display path. No AMCL, TF, Nav2 /plan, or Follower
            # is necessary; never reuse autonomous navigation geometry.
            with self._travel_session_lock:
                mapping_phase = self._mapping_phase
                mapping_result = self._mapping_finished
                # Immutable live snapshot; this must NOT freeze accumulation.
                live_result = (
                    self._session_distance_meter.live_snapshot()
                    if mapping_phase == 'running' else None
                )
            if mapping_phase == 'ready':
                state = "MAPPING READY"
                distance_ascii = ""
                distance_ja = ""
            elif mapping_phase == 'running':
                state = "MANUAL MAPPING"
                if live_result is not None and live_result.available:
                    distance_ascii, distance_ja = _travel_distance_labels(
                        live_result
                    )
                else:
                    distance_ascii = 'ODOM: WAITING FOR SAMPLES'
                    distance_ja = '距離計測中：データ待機'
            elif mapping_phase == 'ended' and mapping_result is not None:
                state = "MAPPING SESSION ENDED"
                distance_ascii, distance_ja = _travel_distance_labels(
                    mapping_result
                )
            else:
                # Impossible state is visibly fail-closed.
                state = "INVALID CONFIG"
                distance_ascii = ""
                distance_ja = ""
            frame = render_frame(
                image, [], state, debug_overlay=debug_overlay,
                travel_distance_status=distance_ascii,
                travel_distance_status_ja=distance_ja,
                operation_mode=operation_mode,
            )
            render_duration_sec = time.monotonic() - render_started_monotonic
        elif waiting_for_delayed_frame:
            # Show the current camera image while every AR layer remains
            # fail-closed.  This is a live preview, not a time-aligned frame.
            state = "FRAME SYNC WAIT"
            detail = (
                f"camera_live overlays_hidden reason={frame_sync_wait_reason}; "
                f"queue={frame_delay.pending_count} "
                f"discarded={frame_delay.discarded} "
                f"image_stamp={captured_image_timing.stamp_sec:.6f}"
            )
            # A short camera/TF synchronization wait is NOT a new AMCL
            # verification.  Retain a recent *verified* UI observation for
            # at most 0.5s; do not flip the warning gate without a TF check.
            localization_warning = getattr(
                self, "_last_localization_warning_for_display", None
            )
            last_checked = getattr(
                self, "_last_localization_warning_checked_monotonic", 0.0
            )
            if time.monotonic() - last_checked > 0.5:
                localization_warning = None
            recent_minimap, minimap_status = (
                ArPathViewerNode._display_minimap_snapshot(
                    self, None, now=time.monotonic(),
                    allow_recent=bool(base_localization_status.stable),
                ) if robot_view_enabled and robot_view_expanded else (None, "")
            )
            handoff_token = handoff_notice.snapshot() if handoff_notice else None
            early_statuses = ((handoff_token[1],) if handoff_token is not None
                              else ArPathViewerNode._elevator_status_for_frame(self))
            navigation_token, navigation_statuses = ArPathViewerNode._navigation_status_for_frame(self)
            early_statuses += navigation_statuses
            if 'LOCALIZATION LOST' in navigation_statuses:
                localization_warning = None  # authoritative loss banner
            render_started_monotonic = time.monotonic()
            frame = render_frame(
                image, [], state, detail=detail,
                debug_overlay=debug_overlay,
                localization_warning=localization_warning,
                costmap_minimap=recent_minimap,
                costmap_minimap_status=minimap_status,
                costmap_alert_history=(
                    ArPathViewerNode._recent_alert_history_for_ui(self)
                ),
                compact_costmap_alert=bool(
                    early_physical_stop and 'ELEVATOR WAIT' in early_statuses
                ),
                robot_view_enabled=robot_view_enabled,
                robot_view_expanded=robot_view_expanded,
                stop_display=early_stop_display,
                operator_statuses=early_statuses,
                operator_status_drawn=(handoff_drawn.append if handoff_token or navigation_token else None),
                operation_mode=operation_mode,
                **frozen_failure_args,
            )
            render_duration_sec = time.monotonic() - render_started_monotonic
        else:
            state, snapshot = self._path_store.state()
            segments = []
            reference_segments = []
            progress = None
            reference_enabled = bool(
                getattr(self, "_reference_enabled", False)
            )
            reference_state = "DISABLED"
            reference_snapshot = None
            reference_reason = "disabled_by_configuration"
            reference_gate = getattr(self, "_reference_gate", None)
            if reference_enabled and reference_gate is not None:
                reference_state, reference_snapshot, reference_reason = (
                    reference_gate.state(self._ros_now_sec())
                )
            costmap_enabled = bool(
                getattr(self, "_perception_costmap_enabled", False)
                and ui_state["_perception_costmap_visible"]
            )
            costmap_state = "DISABLED"
            costmap_snapshot = None
            costmap_reason = "disabled_by_configuration"
            costmap_projection = None
            costmap_visual_projection = None
            costmap_visual_age_sec = None
            costmap_display_projection = None
            costmap_display_hold_age = None
            costmap_display_mode = "hidden"
            costmap_analysis_points_base = None
            costmap_path_points_base = None
            costmap_reference_points_base = None
            costmap_minimap = None
            costmap_alert = None
            costmap_alert_history = None
            costmap_alert_evaluation = "unavailable"
            costmap_alert_reason = "disabled_by_configuration"
            costmap_alert_evidence = None
            alert_gate = getattr(self, "_costmap_alert_gate", None)
            if alert_gate is None:
                alert_gate = CostmapAlertGate(0.0, clock=self._ros_now_sec)
                self._costmap_alert_gate = alert_gate
            costmap_explanation = None
            costmap_explanation_reason = "disabled_by_configuration"
            path_points_base = None
            real_path_image_history = False
            reference_path_image_history = False
            if costmap_enabled:
                if delayed_frame is not None:
                    costmap_state, costmap_snapshot, costmap_reason = (
                        self._costmap_store.state_for_image(
                            image_timing.stamp_sec, self._ros_now_sec()
                        )
                    )
                else:
                    costmap_state, costmap_snapshot, costmap_reason = (
                        self._costmap_store.state(self._ros_now_sec())
                    )

            localization = base_localization_status
            tf_available = False
            tf_detail = ""
            tf_checked = bool(
                state == "ACTIVE"
                or reference_state == "ACTIVE"
                or costmap_state == "ACTIVE"
            )
            if tf_checked:
                tf_available, tf_detail, tf_pose = self._check_localization_tf()
                localization = self._localization.status(
                    freshness_confirmed=tf_available,
                    tf_pose=tf_pose,
                )
                self._diagnostics.localization_update(
                    localization.state,
                    localization.detail,
                    localization.receive_count,
                )
            localization_warning = ArPathViewerNode._localization_warning_for_frame(
                self,
                localization,
                tf_checked=tf_checked,
                tf_available=tf_available,
                tf_detail=tf_detail,
            )
            # Actual robot yaw, never a proposed/imagined rotate.
            rotation_gate = getattr(self, "_rotation_motion_gate", None)
            rotation_direction = (
                rotation_gate.update(
                    tf_pose if (
                        getattr(self, "_rotation_guidance_enabled", False)
                        and tf_available and localization is not None
                        and localization.stable
                    ) else None,
                    self._ros_now_sec(),
                )
                if rotation_gate is not None else None
            )
            # Independent real-odometry evidence remains available when TF
            # heading is too sparsely sampled to pass the TF-only gate.
            # All existing follower, stable-localization and Path authorization
            # requirements still apply before an orange cue is rendered.
            if (getattr(self, "_rotation_guidance_enabled", False)
                    and tf_available and localization is not None
                    and localization.stable):
                odom_gate = getattr(self, "_odom_rotation_gate", None)
                if odom_gate is not None:
                    rotation_direction = (
                        odom_gate.direction(self._ros_now_sec())
                        or rotation_direction
                    )

            # A *measured* /odom/filtered turn does not depend on Follower
            # goal/index or AMCL map localization. Never infer planned turns.
            # OdomRotationMotionGate already enforces source frame, velocity,
            # direction consistency and a fresh (<0.22 s) measurement.
            odom_gate = getattr(self, '_odom_rotation_gate', None)
            observed_rotation_status = (
                '' if odom_gate is None
                else (odom_gate.direction(self._ros_now_sec()) or '')
            )

            if state == "ACTIVE" and snapshot is not None:
                if (
                    delayed_frame is not None
                    and snapshot.received_ros_sec is not None
                    and snapshot.received_ros_sec > image_timing.stamp_sec
                ):
                    historical_state, historical = (
                        self._path_store.state_for_ros_time(
                            image_timing.stamp_sec
                        )
                    )
                    historical_authorized = bool(
                        historical_state == "ACTIVE"
                        and historical is not None
                        and self._waypoint_progress_gate.authorizes_plan(
                            self._ros_now_sec(), historical.generation
                        )
                    )
                    if historical_authorized:
                        snapshot = historical
                        real_path_image_history = True
                    else:
                        state = "FRAME SYNC WAIT"
                        detail = (
                            "real_path_newer_than_image offset="
                            f"{snapshot.received_ros_sec - image_timing.stamp_sec:.3f}s "
                            "image_time_history_unavailable"
                        )
                        snapshot = None
                        segments = []
                        guidance = None
                        progress = None
                if (
                    state == "ACTIVE" and snapshot is not None
                    and not localization.stable
                ):
                    state = localization.state
                    detail = localization.detail
                elif state == "ACTIVE" and snapshot is not None and not tf_available:
                    state = "TF UNAVAILABLE"
                    detail = tf_detail
                elif state == "ACTIVE" and snapshot is not None:
                    try:
                        evaluation = evaluate_path_state(
                            snapshot.points, snapshot.frame_id, self._base_frame,
                            (
                                self._points_in_base
                                if delayed_frame is None
                                else lambda points, frame_id: (
                                    ArPathViewerNode._points_in_base_at(
                                        self, points, frame_id,
                                        image_timing.stamp_sec,
                                    )
                                )
                            ),
                            self._mount, self._intrinsics, self._near,
                            display_geometry=self._path_display_geometry,
                            guidance_settings=self._guidance_settings,
                            on_tf_error=lambda exc: self._diagnostics.tf_failure(
                                snapshot.frame_id, self._base_frame, exc
                            ),
                        )
                        state = evaluation.state
                        if (
                            delayed_frame is not None
                            and evaluation.state == "TF UNAVAILABLE"
                        ):
                            retry_delayed_frame = True
                        segments = evaluation.segments
                        projection_stats = evaluation.stats
                        guidance = evaluation.guidance
                        progress = evaluation.progress
                        path_points_base = evaluation.points_base
                        transition = None
                        transition_gate = getattr(
                            self, "_path_transition_gate", None
                        )
                        if (
                            transition_gate is not None
                            and state in ("ACTIVE", "PATH OUT OF VIEW")
                        ):
                            transition = transition_gate.update(
                                snapshot.generation,
                                snapshot.points,
                                self._ros_now_sec(),
                            )
                        hold_status = self._waypoint_progress_gate.navigation_hold_status(
                            self._ros_now_sec()
                        )
                        if hold_status:
                            if transition_gate is not None:
                                transition_gate.clear()
                            self._guidance_stability.clear()
                            state = "NAVIGATION HOLD"
                            segments = []
                            guidance = None
                            progress = None
                            navigation_status = hold_status
                            detail = (
                                f"follower_hold={hold_status!r}; "
                                "real_path_hidden=true"
                            )
                        elif transition is not None and not transition.visible:
                            self._guidance_stability.clear()
                            state = "REPLANNING"
                            segments = []
                            guidance = None
                            progress = None
                            navigation_status = transition.status
                            detail = (
                                f"{transition.detail}; old_path_held=false; "
                                "real_path_hidden=true"
                            )
                        elif (
                            transition is not None
                            and transition.detail == "replan_confirmed"
                        ):
                            self._path_updated_until = self._ros_now_sec() + 1.0
                        if (
                            state in ("ACTIVE", "PATH OUT OF VIEW")
                            and self._waypoint_distance_enabled
                            and progress is not None
                        ):
                            waypoint_status = (
                                self._waypoint_progress_gate.label(
                                    self._ros_now_sec(),
                                    snapshot.generation,
                                    progress.remaining_path_m,
                                    progress.anchor_distance_m,
                                    self._guidance_settings
                                    .max_path_start_distance_m,
                                )
                                or ""
                            )
                            if waypoint_status:
                                # Show only verified NEXT WP /plan length.
                                # No map-plane FINAL WP DIRECT calculation/UI.
                                destination_label = (
                                    self._waypoint_progress_gate
                                    .destination_status(
                                        self._ros_now_sec(),
                                        snapshot.generation,
                                        progress.remaining_path_m,
                                        progress.anchor_distance_m,
                                        self._guidance_settings
                                        .max_path_start_distance_m,
                                    ) or ''
                                )
                                final_waypoint_status = (
                                    destination_label.split(' | ', 1)[0]
                                )
                        if (
                            state in ("ACTIVE", "PATH OUT OF VIEW")
                            and rotation_direction is not None
                            and self._waypoint_progress_gate
                            .authorizes_plan(
                                self._ros_now_sec(), snapshot.generation
                            )
                        ):
                            guidance = OffscreenGuidance(
                                rotation_direction,
                                70.0 if rotation_direction ==
                                "ROTATE LEFT" else -70.0,
                                (progress.remaining_path_m
                                 if progress is not None else 0.0),
                                (progress.endpoint_distance_m
                                 if progress is not None else 0.0),
                            )
                        if (
                            state in ("ACTIVE", "PATH OUT OF VIEW")
                            and guidance is not None
                        ):
                            authorized = (
                                not self._guidance_require_follower
                                or self._waypoint_progress_gate.authorizes_plan(
                                    self._ros_now_sec(), snapshot.generation
                                )
                            )
                            if not authorized:
                                self._guidance_stability.clear()
                                guidance = None
                            elif guidance.direction.startswith('ROTATE '):
                                # RotationMotionGate already requires a fresh,
                                # sustained measured yaw run. Applying the
                                # generic 0.35 s path-direction debounce again
                                # caused a measured ~0.9 s total lag.
                                self._guidance_stability.clear()
                            else:
                                stable = self._guidance_stability.update(
                                    guidance, self._ros_now_sec()
                                )
                                guidance = stable.guidance
                                navigation_status = stable.status
                        else:
                            self._guidance_stability.clear()
                        if projection_stats is not None:
                            self._diagnostics.projection_update(
                                snapshot.frame_id,
                                projection_stats.log_detail(),
                                projection_stats.out_of_view_reason,
                            )
                        if state == "PATH OUT OF VIEW" and projection_stats is not None:
                            self._diagnostics.offscreen_guidance(
                                snapshot.frame_id, evaluation.guidance_detail
                            )
                            guidance_suffix = (
                                f"; guide={guidance.direction}"
                                if guidance is not None
                                else "; guide=none"
                            )
                            detail = (
                                f"frame={snapshot.frame_id} "
                                f"{projection_stats.out_of_view_reason}; "
                                f"{projection_stats.compact_detail()}"
                                f"{guidance_suffix}"
                            )
                        elif state == "TF UNAVAILABLE":
                            detail = (
                                f"source_frame={snapshot.frame_id!r}, "
                                f"target_frame={self._base_frame!r}"
                            )
                        elif (
                            state not in ("REPLANNING", "NAVIGATION HOLD")
                            and projection_stats is not None
                        ):
                            detail = (
                                f"gen={snapshot.generation} frame={snapshot.frame_id} "
                                f"{projection_stats.compact_detail()}"
                            )
                            if real_path_image_history:
                                detail += " path_time=image_history"
                    except ValueError as exc:
                        state = "INVALID CONFIG"
                        detail = str(exc)
            elif state == "NO PATH":
                transition_gate = getattr(self, "_path_transition_gate", None)
                if transition_gate is not None:
                    transition_gate.clear()
                detail = self._diagnostics.no_path_detail()
            elif state == "PATH STALE" and snapshot is not None:
                transition_gate = getattr(self, "_path_transition_gate", None)
                if transition_gate is not None:
                    transition_gate.clear()
                age = max(0.0, self._path_store.age())
                detail = (
                    f"age={age:.3f}s timeout={self._path_store.timeout_sec:.3f}s "
                    f"generation={snapshot.generation}"
                )

            if reference_state == "ACTIVE" and reference_snapshot is not None:
                if (
                    delayed_frame is not None
                    and reference_snapshot.received_ros_sec is not None
                    and reference_snapshot.received_ros_sec
                    > image_timing.stamp_sec
                ):
                    historical_state, historical = (
                        reference_gate.state_for_ros_time(
                            image_timing.stamp_sec
                        )
                    )
                    if historical_state == "ACTIVE" and historical is not None:
                        reference_snapshot = historical
                        reference_path_image_history = True
                    else:
                        reference_reason = (
                            "reference_path_newer_than_image offset="
                            f"{reference_snapshot.received_ros_sec - image_timing.stamp_sec:.3f}s "
                            "image_time_history_unavailable"
                        )
                        reference_snapshot = None
                if reference_snapshot is None:
                    reference_segments = []
                elif localization is None or not localization.stable:
                    reference_reason = (
                        "localization_not_stable"
                        if localization is None
                        else localization.state
                    )
                elif not tf_available:
                    reference_reason = f"tf_unavailable {tf_detail}"
                else:
                    try:
                        reference_evaluation = evaluate_path_state(
                            reference_snapshot.points,
                            reference_snapshot.frame_id,
                            self._base_frame,
                            (
                                self._points_in_base
                                if delayed_frame is None
                                else lambda points, frame_id: (
                                    ArPathViewerNode._points_in_base_at(
                                        self, points, frame_id,
                                        image_timing.stamp_sec,
                                    )
                                )
                            ),
                            self._mount,
                            self._intrinsics,
                            self._near,
                            display_geometry=self._path_display_geometry,
                            on_tf_error=lambda exc: self._diagnostics.tf_failure(
                                reference_snapshot.frame_id,
                                self._base_frame,
                                exc,
                            ),
                        )
                    except ValueError as exc:
                        reference_reason = f"invalid_projection {exc}"
                    else:
                        reference_segments = reference_evaluation.segments
                        if (
                            delayed_frame is not None
                            and reference_evaluation.state == "TF UNAVAILABLE"
                        ):
                            retry_delayed_frame = True
                        reference_stats = reference_evaluation.stats
                        if reference_evaluation.state == "ACTIVE":
                            reference_reason = "visible"
                        elif reference_evaluation.state == "PATH OUT OF VIEW":
                            out_reason = (
                                "no_projectable_segment"
                                if reference_stats is None
                                else reference_stats.out_of_view_reason
                            )
                            reference_reason = f"out_of_view {out_reason}"
                        else:
                            reference_reason = reference_evaluation.state.lower()
                        if reference_path_image_history:
                            reference_reason += " image_time_history"
                        stats_detail = (
                            "stats=unavailable"
                            if reference_stats is None
                            else reference_stats.log_detail()
                        )
                        self._diagnostics.reference_projection(
                            reference_snapshot.frame_id,
                            bool(reference_segments),
                            f"{stats_detail} projected_segments="
                            f"{len(reference_segments)}",
                            reference_reason,
                        )

            if costmap_state == "ACTIVE" and costmap_snapshot is not None:
                if localization is None or not localization.stable:
                    costmap_reason = (
                        "localization_not_stable"
                        if localization is None
                        else localization.state
                    )
                    alert_gate.clear()
                elif not tf_available:
                    costmap_reason = f"localization_tf_unavailable {tf_detail}"
                    alert_gate.clear()
                else:
                    if delayed_frame is not None:
                        try:
                            drawing, analysis = self._costmap_arrays_in_base(
                                costmap_snapshot
                            )
                        except Exception as exc:
                            sync_state = "WAITING_TF"
                            synchronized = None
                            sync_reason = (
                                "waiting_for_costmap_exact_tf "
                                f"{type(exc).__name__}: {exc}"
                            )
                            retry_delayed_frame = True
                        else:
                            sync_state = "ACTIVE"
                            synchronized = SynchronizedCostmap(
                                snapshot=costmap_snapshot,
                                points_in_base=np.asarray(
                                    drawing, dtype=np.float64
                                ),
                                analysis_points_in_base=np.asarray(
                                    analysis, dtype=np.float64
                                ),
                                synchronized_at=time.monotonic(),
                            )
                            sync_reason = "history_exact_tf_ready"
                    else:
                        sync_state, synchronized, sync_reason = (
                            self._costmap_transform_queue.resolve(
                                self._ros_now_sec(), self._costmap_arrays_in_base
                            )
                        )
                    self._diagnostics.costmap_sync(
                        sync_state,
                        self._costmap_transform_queue.pending_count,
                        self._costmap_transform_queue.resolved_count,
                        self._costmap_transform_queue.expired_count,
                        sync_reason,
                    )
                    # Camera-first review: a newly resolved Costmap may
                    # be younger than this unchanged camera image.
                    # Pick an actual, previously exact-TF-ready grid.
                    ready_history = getattr(
                        self, "_costmap_ready_history", None
                    )
                    if ready_history is not None and delayed_frame is None:
                        if synchronized is not None:
                            ready_history.add(synchronized)
                        if image_timing.usable:
                            matched = ready_history.for_image(
                                image_timing.stamp_sec,
                                self._ros_now_sec(),
                                maximum_image_age_sec=(
                                    self._costmap_camera_sync_settings
                                    .max_costmap_age_sec
                                    + self._costmap_visual_hold_sec
                                ),
                                maximum_ros_age_sec=(
                                    self._costmap_settings.stamp_max_age_sec
                                ),
                            )
                            synchronized = matched
                        else:
                            synchronized = None
                        if synchronized is None:
                            sync_reason = (
                                "no_exact_ready_costmap_before_image"
                            )
                    if synchronized is None:
                        costmap_reason = sync_reason
                        if (image_timing.usable
                                and localization is not None
                                and localization.stable
                                and tf_available):
                            alert_gate.suspend()
                        else:
                            alert_gate.clear()
                    else:
                        costmap_snapshot = synchronized.snapshot
                        costmap_age = (
                            image_timing.stamp_sec - costmap_snapshot.stamp_sec
                        )
                        semantic_age_limit = (
                            self._costmap_camera_sync_settings.max_costmap_age_sec
                        )
                        configured_visual_hold = getattr(
                            self, "_costmap_visual_hold_sec",
                            getattr(
                                getattr(self, "_costmap_visual_hold", None),
                                "max_age_sec", 0.0,
                            ),
                        )
                        visual_age_limit = (
                            semantic_age_limit
                            + max(0.0, float(configured_visual_hold))
                        )
                        visual_only = bool(
                            costmap_age > semantic_age_limit
                            and costmap_age <= visual_age_limit
                        )
                        try:
                            camera_sync = (
                                ArPathViewerNode._costmap_arrays_at_image_time(
                                    self,
                                    costmap_snapshot,
                                    image_timing,
                                    max_costmap_age_sec=(
                                        visual_age_limit if visual_only else None
                                    ),
                                )
                            )
                        except Exception as exc:
                            # Suppress every Costmap-derived visual.  Keeping
                            # alerts or the mini-map while the camera alignment
                            # is unknown would still misrepresent "now".
                            costmap_reason = (
                                "camera_time_alignment_unavailable "
                                f"{type(exc).__name__}: {exc}"
                            )
                            costmap_analysis_points_base = None
                            if (image_timing.usable
                                    and isinstance(exc, ValueError)
                                    and str(exc).startswith((
                                        "costmap_camera_age_exceeded",
                                        "costmap_newer_than_image",
                                    ))
                                    and localization is not None
                                    and localization.stable):
                                alert_gate.suspend()
                            else:
                                alert_gate.clear()
                            if not isinstance(exc, ValueError):
                                retry_delayed_frame = (
                                    delayed_frame is not None
                                )
                        else:
                            points_in_base = camera_sync.points_in_base
                            if visual_only:
                                # This is an exact image-time reprojection of
                                # the last Costmap, but its cell contents exceed
                                # the semantic freshness limit. It is display
                                # evidence only: no alert, explanation, or
                                # minimap input is populated below.
                                if getattr(self, '_perception_costmap_camera_overlay_enabled', True):
                                    costmap_visual_projection = project_costmap_points(
                                        points_in_base,
                                        costmap_snapshot.classes,
                                        self._mount,
                                        self._intrinsics,
                                        self._near,
                                    )
                                costmap_visual_age_sec = costmap_age
                                costmap_reason = (
                                    "visual_only_exact_time_reprojection "
                                    f"age={costmap_age:.3f}s "
                                    f"semantic_limit={semantic_age_limit:.3f}s "
                                    f"translation={camera_sync.translation_m:.3f}m "
                                    f"rotation={camera_sync.rotation_deg:.2f}deg"
                                )
                            if not visual_only:
                                # Only the original semantic age limit can
                                # populate evidence consumed by warnings and
                                # route explanations.
                                costmap_analysis_points_base = (
                                    camera_sync.analysis_points_in_base
                                )
                                if getattr(self, '_perception_costmap_camera_overlay_enabled', True):
                                    costmap_projection = project_costmap_points(
                                        points_in_base,
                                        costmap_snapshot.classes,
                                        self._mount,
                                        self._intrinsics,
                                        self._near,
                                    )
                                if costmap_projection is None:
                                    costmap_reason = "camera_costmap_overlay_disabled"
                                else:
                                    costmap_reason = (
                                        "visible"
                                        if costmap_projection.visible_points > 0
                                        else "out_of_view"
                                    )
                                costmap_reason += (
                                    " camera_time_aligned "
                                    f"age={camera_sync.costmap_age_sec:.3f}s "
                                    f"translation={camera_sync.translation_m:.3f}m "
                                    f"rotation={camera_sync.rotation_deg:.2f}deg"
                                )
                                bound_path, pairing_reason = check_costmap_path_pair(
                                    getattr(
                                        self, "_costmap_path_bindings", {}
                                    ).get(
                                        (
                                            costmap_snapshot.frame_id,
                                            costmap_snapshot.stamp_sec,
                                        )
                                    ),
                                    costmap_stamp_sec=costmap_snapshot.stamp_sec,
                                    costmap_frame_id=costmap_snapshot.frame_id,
                                    current_path=snapshot,
                                    current_follower_identity=(
                                        follower_goal_identity(
                                            getattr(
                                                self,
                                                "_waypoint_progress_gate",
                                                None,
                                            ),
                                            self._ros_now_sec(),
                                        )
                                    ),
                                )
                                if bound_path is None:
                                    costmap_reason += (
                                        f" path_pair_rejected={pairing_reason}"
                                    )
                                else:
                                    try:
                                        costmap_path_points_base = (
                                            ArPathViewerNode._points_in_base_at(
                                                self,
                                                bound_path.points,
                                                bound_path.frame_id,
                                                image_timing.stamp_sec,
                                            )
                                        )
                                    except Exception as exc:
                                        costmap_path_points_base = None
                                        costmap_reason += (
                                            " path_image_tf_unavailable "
                                            f"{type(exc).__name__}: {exc}"
                                        )
                                if reference_snapshot is not None:
                                    try:
                                        costmap_reference_points_base = (
                                            ArPathViewerNode._points_in_base_at(
                                                self,
                                                reference_snapshot.points,
                                                reference_snapshot.frame_id,
                                                image_timing.stamp_sec,
                                            )
                                        )
                                    except Exception:
                                        # Reference geometry is optional on
                                        # the mini-map and never weakens the
                                        # real-path evidence gate.
                                        costmap_reference_points_base = None
                visible = (
                    0
                    if costmap_projection is None
                    else costmap_projection.visible_points
                )
                self._diagnostics.costmap_projection(
                    costmap_projection is not None,
                    costmap_snapshot.frame_id,
                    visible,
                    costmap_snapshot.sampled_cells,
                    costmap_reason,
                )
            elif costmap_enabled:
                if delayed_frame is None:
                    self._costmap_transform_queue.clear(costmap_reason)
                alert_gate.clear()

            # Rendering may briefly retain only the image pixels from the
            # last exact-time-confirmed projection. Semantic consumers below
            # continue to use the live variables above and therefore remain
            # fail-closed whenever current synchronization is unavailable.
            visual_hold = getattr(self, "_costmap_visual_hold", None)
            if visual_hold is None:
                # Preserve composed/test construction paths which predate the
                # display-only cache. A zero-second cache still passes a live
                # projection through and can never retain it as stale output.
                visual_hold = CostmapVisualHold(
                    getattr(self, "_costmap_visual_hold_sec", 0.0)
                )
                self._costmap_visual_hold = visual_hold
            live_visual_context = (
                "" if costmap_snapshot is None else costmap_snapshot.frame_id
            )
            # Only bridge the expected gap created by Costmap publication
            # cadence/freshness. Motion-limit, clock, frame, or TF failures
            # invalidate the projection instead of reusing old image pixels.
            if visual_hold is not None and costmap_projection is not None:
                display = visual_hold.confirm(
                    costmap_projection, live_visual_context
                )
                self._last_costmap_visual_context = live_visual_context
            elif costmap_visual_projection is not None:
                # Unlike the former pixel hold, this projection was recomputed
                # with exact TF at this image timestamp. Its old Costmap
                # contents are visibly labelled and never enter semantics.
                visual_hold.clear()
                display = CostmapVisualDisplay(
                    costmap_visual_projection,
                    "hold",
                    float(costmap_visual_age_sec or 0.0),
                )
            else:
                if visual_hold is not None:
                    visual_hold.clear()
                    self._last_costmap_visual_context = ""
                display = None
            if display is not None and display.projection is not None:
                costmap_display_projection = display.projection
                costmap_display_mode = display.mode
                if display.mode == "hold":
                    costmap_display_hold_age = display.age_sec
            display_reason = (
                costmap_reason
                if costmap_display_mode == "hidden"
                else (
                    "exact_time_synchronized"
                    if costmap_display_mode == "live"
                    else "last_exact_time_projection_visual_only"
                )
            )
            if costmap_enabled:
                self._diagnostics.costmap_visual_display(
                    costmap_display_mode,
                    0.0 if costmap_display_hold_age is None
                    else costmap_display_hold_age,
                    display_reason,
                )

            explanation_enabled = bool(
                getattr(self, "_perception_explanation_enabled", False)
                and ui_state["_perception_explanation_visible"]
                and debug_overlay
            )
            if explanation_enabled:
                if not costmap_enabled:
                    costmap_explanation_reason = "costmap_overlay_disabled"
                elif costmap_snapshot is None:
                    costmap_explanation_reason = costmap_reason
                elif costmap_projection is None:
                    costmap_explanation_reason = costmap_reason
                elif costmap_analysis_points_base is None:
                    costmap_explanation_reason = "costmap_tf_unavailable"
                elif costmap_path_points_base is None:
                    costmap_explanation_reason = "real_path_unavailable"
                elif localization is None or not localization.stable:
                    costmap_explanation_reason = "localization_not_stable"
                else:
                    decision = explain_costmap_and_path(
                        costmap_analysis_points_base,
                        costmap_snapshot.analysis_costs,
                        path_direction=(
                            None if guidance is None else guidance.direction
                        ),
                        viewer_state=state,
                        high_cost_min=self._costmap_settings.high_cost_min,
                        lethal_cost_min=self._costmap_settings.lethal_cost_min,
                        settings=self._costmap_explanation_settings,
                    )
                    costmap_explanation = decision.explanation
                    costmap_explanation_reason = decision.reason
                explanation_detail = (
                    ""
                    if costmap_explanation is None
                    else costmap_explanation.detail
                )
                self._diagnostics.costmap_explanation(
                    costmap_explanation is not None,
                    costmap_explanation_reason,
                    explanation_detail,
                )

            minimap_enabled = robot_view_enabled
            if (
                minimap_enabled
                and robot_view_expanded
                and costmap_analysis_points_base is not None
                and costmap_snapshot is not None
                and localization is not None
                and localization.stable
            ):
                costmap_minimap = CostmapMinimap(
                    points_in_base=costmap_analysis_points_base,
                    costs=costmap_snapshot.analysis_costs,
                    path_points_base=(
                        costmap_path_points_base
                        if state in ("ACTIVE", "PATH OUT OF VIEW")
                        else None
                    ),
                    high_cost_min=self._costmap_settings.high_cost_min,
                    lethal_cost_min=self._costmap_settings.lethal_cost_min,
                    reference_points_base=costmap_reference_points_base,
                )

            alert_enabled = bool(
                getattr(self, "_perception_alert_enabled", False)
                and ui_state["_perception_alert_visible"]
            )
            if alert_enabled:
                now_sec = self._ros_now_sec()
                path_updated_event = bool(
                    state in ("ACTIVE", "PATH OUT OF VIEW")
                    and now_sec <= getattr(self, "_path_updated_until", 0.0)
                )
                semantic_inputs_available = not (
                    costmap_analysis_points_base is None
                    or costmap_snapshot is None
                    or localization is None
                    or not localization.stable
                )
                candidate = None
                if semantic_inputs_available:
                    costmap_alert_evidence, evidence_reason = (
                        prepare_costmap_alert_inputs(
                            costmap_analysis_points_base,
                            costmap_snapshot.analysis_costs,
                        )
                    )
                    if costmap_alert_evidence is None:
                        semantic_inputs_available = False
                        costmap_alert_reason = evidence_reason
                if semantic_inputs_available:
                    # Robot-proximity evidence is a property of the fresh,
                    # exact-time Local Costmap.  It does not require a real
                    # Path, so a temporarily unavailable /plan must not hide
                    # a nearby lethal-cost cell.  This remains a neutral
                    # Costmap statement, not a person/collision claim.
                    candidate, costmap_alert_reason = (
                        evaluate_robot_proximity_alert(
                            costmap_analysis_points_base,
                            costmap_snapshot.analysis_costs,
                            lethal_cost_min=(
                                self._costmap_settings.lethal_cost_min
                            ),
                            settings=self._costmap_alert_settings,
                            prepared=costmap_alert_evidence,
                        )
                    )
                    if candidate is None:
                        # Earlier amber notice, from the SAME exact-time,
                        # fresh Costmap used above. Never infer a person.
                        candidate, costmap_alert_reason = (
                            evaluate_forward_cost_alert(
                                costmap_analysis_points_base,
                                costmap_snapshot.analysis_costs,
                                high_cost_min=self._costmap_settings.high_cost_min,
                                lethal_cost_min=self._costmap_settings.lethal_cost_min,
                                settings=self._costmap_alert_settings,
                                prepared=costmap_alert_evidence,
                            )
                        )
                if candidate is not None:
                    costmap_alert = alert_gate.update(candidate)
                    costmap_alert_evaluation = "unconfirmed"
                    if costmap_alert is None:
                        costmap_alert_reason = "confirmation_pending"
                    else:
                        costmap_alert_evaluation = "active"
                elif path_updated_event:
                    # Preserve the existing /plan event even when perception
                    # is unavailable. It reports only a confirmed generation
                    # change and makes no Costmap-causality claim. Fresh near-
                    # robot lethal evidence above takes precedence.
                    costmap_alert = CostmapAlert(
                        "PATH UPDATED", "path_updated",
                        "confirmed_real_plan_generation_change",
                    )
                    costmap_alert_reason = "confirmed_real_plan_update"
                    alert_gate.clear()
                elif not semantic_inputs_available:
                    # Missing image-time evidence is not evidence of
                    # safety, nor may it produce a live alert. A short
                    # gap can retain only a *pending* confirmation.
                    if (image_timing.usable
                            and localization is not None
                            and localization.stable and tf_available):
                        alert_gate.suspend()
                    else:
                        alert_gate.clear()
                    costmap_alert_reason = "synchronized_inputs_unavailable"
                elif (
                    state not in ("ACTIVE", "PATH OUT OF VIEW")
                    or costmap_path_points_base is None
                ):
                    alert_gate.clear()
                    costmap_alert_reason = (
                        "robot_proximity_clear_path_inputs_unavailable"
                    )
                else:
                    candidate, costmap_alert_reason = evaluate_path_cost_alert(
                        costmap_analysis_points_base,
                        costmap_snapshot.analysis_costs,
                        costmap_path_points_base,
                        high_cost_min=self._costmap_settings.high_cost_min,
                        lethal_cost_min=self._costmap_settings.lethal_cost_min,
                        settings=self._costmap_alert_settings,
                        prepared=costmap_alert_evidence,
                    )
                    if candidate is None:
                        # A complete exact-time robot/path evaluation found no
                        # alert. Any historical banner is explicitly marked
                        # CLEARED by CostmapAlertHistoryGate.
                        alert_gate.clear()
                        costmap_alert = None
                        costmap_alert_evaluation = "cleared"
                    else:
                        costmap_alert = alert_gate.update(candidate)
                        costmap_alert_evaluation = "unconfirmed"
                    if candidate is not None and costmap_alert is None:
                        costmap_alert_reason = "confirmation_pending"
                    elif costmap_alert is not None:
                        costmap_alert_evaluation = "active"
                history_gate = getattr(
                    self, "_costmap_alert_history_gate", None
                )
                if history_gate is None:
                    history_gate = CostmapAlertHistoryGate(2.5)
                    self._costmap_alert_history_gate = history_gate
                if candidate is not None and costmap_alert is None:
                    # A newly observed class is still passing the existing
                    # confirmation gate.  Never keep a lower-priority old
                    # card on screen while stronger current evidence is being
                    # evaluated; this does not bypass confirmation.
                    history_gate.clear()
                costmap_alert_history = history_gate.update(
                    costmap_alert,
                    evaluation_status=costmap_alert_evaluation,
                    goal_identity=follower_goal_identity(
                        getattr(self, "_waypoint_progress_gate", None),
                        self._ros_now_sec(),
                    ),
                )
                if costmap_alert is not None:
                    costmap_alert_history = None
                self._diagnostics.costmap_alert(
                    costmap_alert is not None,
                    costmap_alert_reason,
                    "" if costmap_alert is None else costmap_alert.detail,
                )
            else:
                alert_gate = getattr(self, "_costmap_alert_gate", None)
                if alert_gate is not None:
                    alert_gate.clear()
                history_gate = getattr(
                    self, "_costmap_alert_history_gate", None
                )
                if history_gate is not None:
                    history_gate.clear()

            if reference_enabled:
                metadata = (
                    None if reference_gate is None else reference_gate.metadata
                )
                age = (
                    0.0 if reference_gate is None else max(0.0, reference_gate.age())
                )
                reference_summary = (
                    f"ref={reference_reason} points="
                    f"{0 if reference_snapshot is None else len(reference_snapshot.points)} "
                    f"length_m={0.0 if metadata is None else metadata.declared_length_m:.2f} "
                    f"age={age:.2f}s segments={len(reference_segments)}"
                )
                if not reference_segments:
                    reference_frame = (
                        self._localization.thresholds.expected_frame
                        if reference_snapshot is None
                        else reference_snapshot.frame_id
                    )
                    self._diagnostics.reference_projection(
                        reference_frame,
                        False,
                        reference_summary,
                        reference_reason,
                    )
                detail = f"{detail}; {reference_summary}" if detail else reference_summary
            if costmap_enabled:
                costmap_summary = (
                    f"costmap={costmap_reason} sampled="
                    f"{0 if costmap_snapshot is None else costmap_snapshot.sampled_cells} "
                    "visible="
                    f"{0 if costmap_projection is None else costmap_projection.visible_points}"
                )
                if debug_overlay:
                    costmap_summary += (
                        f" image_stamp={image_timing.stamp_sec:.6f} "
                        "costmap_stamp="
                        f"{0.0 if costmap_snapshot is None else costmap_snapshot.stamp_sec:.6f} "
                        "path_gen="
                        f"{0 if snapshot is None else snapshot.generation}"
                    )
                detail = (
                    f"{detail}; {costmap_summary}"
                    if detail else costmap_summary
                )
            if explanation_enabled and debug_overlay:
                explanation_summary = (
                    "explanation="
                    f"{costmap_explanation_reason}"
                )
                detail = (
                    f"{detail}; {explanation_summary}"
                    if detail else explanation_summary
                )
            if retry_delayed_frame:
                # Keep this exact image/timestamp pair in the bounded delay
                # queue.  Do not draw paths or perception data using a newer
                # pose while waiting for the requested TF sample.
                state = "FRAME SYNC WAIT"
                detail = f"waiting_for_exact_image_time_tf; {costmap_reason}"
                segments = []
                reference_segments = []
                guidance = None
                waypoint_status = ""
                final_waypoint_status = ""
                navigation_status = ""
                costmap_projection = None
                costmap_display_projection = None
                costmap_display_hold_age = None
                costmap_explanation = None
                costmap_minimap = None
                costmap_alert = None
                # Keep the exact image/timestamp pair queued for a later TF
                # retry, but never freeze that old image on screen.  The live
                # preview remains visible with every unsynchronized overlay
                # suppressed.
                image = preview_image
                display_image_timing = captured_image_timing
                camera_pipeline_mode = "preview_tf_wait"
            elif delayed_frame is not None:
                frame_delay.consume(delayed_frame)
            if state == "FRAME SYNC WAIT":
                # A newer Path or any other image-time mismatch can reach this
                # state after a delayed candidate was selected.  Keep the
                # camera live and clear every overlay rather than presenting
                # an old synchronized image as though it were current.
                image = preview_image
                display_image_timing = captured_image_timing
                segments = []
                reference_segments = []
                guidance = None
                waypoint_status = ""
                final_waypoint_status = ""
                navigation_status = ""
                costmap_projection = None
                costmap_display_projection = None
                costmap_display_hold_age = None
                costmap_explanation = None
                costmap_minimap = None
                costmap_alert = None
                if camera_pipeline_mode == "synchronized":
                    camera_pipeline_mode = "preview_path_wait"
            with self._travel_session_lock:
                route_completion = self._route_completion
            if route_completion is not None:
                # This latch is independent of the following STOPPED heartbeat
                # and remains until a verified new route session starts.
                state = 'NAVIGATION HOLD'
                failed_result = bool(route_completion.get('failed', False))
                detail = ('verified_route_failure_latched' if failed_result
                          else 'verified_route_completion_latched')
                navigation_status = 'NAVIGATION FAILED' if failed_result else 'ROUTE COMPLETE'
                waypoint_status = ''
                final_waypoint_status = ''
                segments = []
                reference_segments = []
                guidance = None
            elif (navigation_status == 'ROUTE COMPLETE' or
                  self._waypoint_progress_gate.navigation_hold_status(
                      self._ros_now_sec()) == 'ROUTE COMPLETE'):
                # An unlatched FINISHED status is not independent confirmation.
                # Hide all geometry, but never advertise unverified completion.
                state = 'NAVIGATION HOLD'
                detail = 'unverified_finished_state_suppressed'
                navigation_status = 'STOPPED'
                waypoint_status = ''
                final_waypoint_status = ''
                segments = []
                reference_segments = []
                guidance = None
            final_success = getattr(self, "_final_waypoint_success", None)
            if final_success is not None:
                success_age = self._ros_now_sec() - final_success[0]
                if not 0.0 <= success_age <= 20.0:
                    self._final_waypoint_success = None
                elif (navigation_status not in ("ROUTE COMPLETE", "NAVIGATION FAILED")
                      and state not in ("ACTIVE", "PATH OUT OF VIEW")):
                    # The Follower's arrival threshold is not evidence
                    # that the next map or the entire route was completed.
                    state = "NAVIGATION HOLD"
                    detail = "follower_final_threshold_reached; route_unconfirmed"
                    navigation_status = "FINAL WP REACHED"
                    waypoint_status = ""
                    final_waypoint_status = ""
                    segments = []
                    reference_segments = []
                    guidance = None
            travel_distance_status = ''
            travel_distance_status_ja = ''
            if route_completion is not None:
                travel_distance_status, travel_distance_status_ja = (
                    _travel_distance_labels(route_completion['distance'])
                )
            elif navigation_status in ('ROUTE COMPLETE', 'FINAL WP REACHED'):
                meter = getattr(self, '_session_distance_meter', None)
                distance = None if meter is None else meter.total_m()
                if distance is not None:
                    # Session scope is explicit: never call this planned route
                    # length or infer movement from missing ROS observations.
                    quality = meter.diagnostics()
                    missing = any(quality[key] for key in (
                        'rejected_gap', 'rejected_jump', 'rejected_bad_time'
                    ))
                    label = ('SESSION ODOM MIN' if missing
                             else 'SESSION ODOM TRAVELED')
                    travel_distance_status = f'{label}: ~{distance:.1f} m'
            minimap_status = ""
            if robot_view_enabled and robot_view_expanded:
                costmap_minimap, minimap_status = (
                    ArPathViewerNode._display_minimap_snapshot(
                        self, costmap_minimap, now=time.monotonic(),
                        allow_recent=bool(
                            localization is not None and localization.stable
                            and state in (
                                "ACTIVE", "PATH OUT OF VIEW",
                                "FRAME SYNC WAIT", "REPLANNING",
                            )
                        ),
                    )
                )
            mission_display = None
            stop_display = None
            operator_statuses = []
            handoff_token = handoff_notice.snapshot() if handoff_notice else None
            if handoff_token is not None:
                operator_statuses.append(handoff_token[1])
            # A verified Follower completion/fault supersedes the elevator
            # heartbeat until its bounded notice expires. Never infer STOPPED.
            elevator_statuses = ()
            if handoff_token is None:
                elevator_statuses = ArPathViewerNode._elevator_status_for_frame(self)
                operator_statuses.extend(elevator_statuses)
            navigation_token, navigation_statuses = ArPathViewerNode._navigation_status_for_frame(self)
            operator_statuses.extend(navigation_statuses)
            person_lock = getattr(self, '_person_search_state_lock', None)
            if person_lock is None:
                person_search_active = False
            else:
                with person_lock:
                    person_search_active = bool(
                        self._person_search_active
                        and time.monotonic() - getattr(
                            self, '_person_search_active_received_monotonic', 0.0
                        ) <= 1.5
                    )
            stop_display, physical_stop = ArPathViewerNode._stop_display_for_frame(self)
            crosswalk_wait = False
            crosswalk = getattr(self, '_crosswalk_wait', None)
            if crosswalk is not None:
                now = self._ros_now_sec()
                progress_gate = self._waypoint_progress_gate
                view, hold = progress_gate.wait_evidence(now)
                crosswalk_wait = crosswalk.active(
                    view, hold, physical_stop,
                    now, progress_gate.timeout_sec,
                    getattr(self, '_map_transition_pending', False)
                    or route_completion is not None,
                )
                if crosswalk_wait:
                    operator_statuses.append('CROSSWALK WAIT')
            # Keep the localization warning as the single authoritative panel;
            # the new status HUD must not duplicate it.
            if localization_warning is None:
                if getattr(self, '_map_transition_pending', False):
                    # A confirmed Follower completion does not release the
                    # AR map-data barrier, but supersedes its switching notice.
                    if handoff_token is None:
                        operator_statuses.append("MAP SWITCHING")
                elif state in (
                    "NO PATH", "PATH STALE", "TF UNAVAILABLE", "LOCALIZING"
                ):
                    # Missing Path is expected during a confirmed timed hold.
                    # Keep all TF/localization and actual danger notices.
                    # A missing waypoint Path is also expected when the Follower
                    # independently reports a hold and the elevator is active.
                    # No ownership claim or suppression of localization/TF faults.
                    elevator_hold = bool(
                        elevator_statuses and state in ('NO PATH', 'PATH STALE')
                        and (
                            physical_stop
                            or self._waypoint_progress_gate.navigation_hold_status(
                                self._ros_now_sec()
                            ) in ('STOPPED', 'TASK WAIT', 'PAUSED')
                        )
                    )
                    if not (elevator_hold or (
                        crosswalk_wait and state in ('NO PATH', 'PATH STALE')
                    )):
                        operator_statuses.append(state)
                elif state == "LOCALIZATION UNSTABLE":
                    operator_statuses.append("LOCALIZATION UNSTABLE")
            if localization_gate is not None:
                localization_notice = localization_gate.update(bool(
                    localization is not None and localization.stable
                    and localization_warning is None
                    and 'LOCALIZATION LOST' not in navigation_statuses
                    and not getattr(self, '_map_transition_pending', False)
                ))
                if localization_notice is not None:
                    operator_statuses.append(localization_notice)
            replan_gate = getattr(self, '_replanning_display_gate', None)
            if replan_gate is not None and replan_gate.update(state == "REPLANNING"):
                operator_statuses.append("REPLANNING")
            navigation_failure_display = ArPathViewerNode._navigation_failure_for_frame(
                self,
                physical_stop,
                excluded=bool(
                    person_search_active
                    or crosswalk_wait
                    or ArPathViewerNode._elevator_status_for_frame(self)
                    or handoff_token is not None
                    or 'RECOVERY ACTIVE' in navigation_statuses
                    or 'WP SKIPPED' in navigation_statuses
                ),
            )
            # A formal terminal fault may have latched in this very frame.
            route_completion = getattr(self, '_route_completion', None)
            if route_completion is not None and route_completion.get('failed'):
                navigation_status = 'NAVIGATION FAILED'
            if 'LOCALIZATION LOST' in navigation_statuses:
                # The generic localization warning would otherwise obscure
                # the more specific banner and the large loss card forever.
                # Its diagnostics and all geometry gates are unchanged.
                localization_warning = None
            if navigation_failure_display is not None:
                # If danger/localization has priority over the central card,
                # retain a fault banner instead of silently hiding its reason.
                operator_statuses.append(navigation_failure_display.reason)
                if navigation_failure_display.reason in ('MAP SWITCH FAILED', 'ELEVATOR FAULT'):
                    operator_statuses = [item for item in operator_statuses if item != 'MAP SWITCHING']
            mission_view = (
                self._waypoint_progress_gate.current_view
                or self._waypoint_progress_gate.last_verified_view
                or getattr(self, '_mission_last_view', None)
            )
            odom_snapshot = self._session_distance_meter.live_snapshot()
            started = getattr(self, '_mission_started_monotonic', None)
            if route_completion is not None:
                frozen = route_completion['distance']
                total = route_completion['total']
                mission_display = MissionDisplay(
                    passed=route_completion.get('passed', total), total=total,
                    next_number=(route_completion['waypoint_number']
                                 if route_completion.get('failed') else None),
                    odom_distance_m=(frozen.observed_m if frozen.available else None),
                    odom_lower_bound=frozen.is_observed_lower_bound,
                    elapsed_sec=route_completion['elapsed_sec'],
                    finished=True,
                    failed=bool(route_completion.get('failed', False)),
                    failure_reason=route_completion.get('failure_reason', ''),
                    reached=route_completion.get('reached'),
                    reached_exact=route_completion.get('reached_exact', False),
                )
            if (
                route_completion is None
                and getattr(self, '_operation_mode', 'autonomous') == 'autonomous'
                and not getattr(self, '_map_transition_pending', False)
                and mission_view is not None
                and 0.0 <= self._ros_now_sec() - mission_view.stamp_sec
                <= self._waypoint_progress_gate.timeout_sec
            ):
                next_distance = (
                    progress.remaining_path_m
                    if progress is not None and state in ("ACTIVE", "PATH OUT OF VIEW")
                    else None
                )
                arrival = getattr(self, '_arrival_evidence', None)
                arrivals = None if arrival is None else arrival.summary(
                    (mission_view.route_sha256, mission_view.waypoint_count),
                )
                mission_display = MissionDisplay(
                    reached=None if arrivals is None else arrivals.reached,
                    reached_exact=arrivals is not None and arrivals.exact,
                    passed=max(
                        0, mission_view.next_index - int(getattr(
                            self, '_mission_start_index', mission_view.next_index
                        ))
                    ),
                    total=max(
                        1, mission_view.waypoint_count - int(getattr(
                            self, '_mission_start_index', mission_view.next_index
                        ))
                    ),
                    next_number=mission_view.next_number,
                    next_distance_m=next_distance,
                    odom_distance_m=(
                        odom_snapshot.observed_m if odom_snapshot.available else None
                    ),
                    odom_lower_bound=odom_snapshot.is_observed_lower_bound,
                    elapsed_sec=(
                        None if started is None else max(0.0, time.monotonic() - started)
                    ),
                )
                ui_now = time.monotonic()
                last_ui = getattr(self, '_mission_ui_last_update', 0.0)
                cached_ui = getattr(self, '_mission_ui_cached', None)
                if (navigation_failure_display is None and cached_ui is not None
                        and ui_now - last_ui < 0.25):
                    mission_display = cached_ui
                else:
                    self._mission_ui_cached = mission_display
                    self._mission_ui_last_update = ui_now
            if (mission_display is None and navigation_failure_display is not None
                    and route_completion is None):
                # A handoff can intentionally invalidate the current route
                # view. Only the already correlated failure context may
                # supply the old route's progress; never use a stale UI cache.
                context = navigation_failure_display.mission_context
                start = getattr(self, '_mission_start_index', None)
                passed = total = None
                arrivals = None
                if (context is not None and context[:2] == getattr(
                        self, '_autonomous_session_identity', None)
                        and type(start) is int and 0 <= start <= context[3] < context[1]):
                    passed, total = context[3] - start, context[1] - start
                    arrival = getattr(self, '_arrival_evidence', None)
                    arrivals = None if arrival is None else arrival.summary(context[:2])
                mission_display = MissionDisplay(
                    passed=passed, total=total,
                    next_number=navigation_failure_display.waypoint_number,
                    reached=None if arrivals is None else arrivals.reached,
                    reached_exact=arrivals is not None and arrivals.exact,
                    odom_distance_m=(odom_snapshot.observed_m if odom_snapshot.available else None),
                    odom_lower_bound=odom_snapshot.is_observed_lower_bound,
                    elapsed_sec=(None if started is None else max(0.0, time.monotonic() - started)),
                )
            if stop_display is not None:
                reason = "人物探索中" if person_search_active else "理由不明"
                if crosswalk_wait and not person_search_active:
                    reason = "横断歩道待機中"
                elif not person_search_active and navigation_status == "UPDATING ROUTE":
                    reason = "経路更新中"
                elif 'LOCALIZATION LOST' in navigation_statuses:
                    reason = '自己位置ロスト'
                elif navigation_failure_display is not None:
                    reason = {
                        'PLANNER FAILED': '経路生成失敗後',
                        'CONTROLLER FAILED': '経路追従失敗後',
                        'NAVIGATION FAILED': '走行失敗後',
                        'MAP SWITCH FAILED': 'マップ切替失敗',
                        'ELEVATOR FAULT': 'エレベーター異常',
                        'LOCALIZATION LOST': '自己位置ロスト',
                    }.get(navigation_failure_display.reason, '理由不明')
                elif not person_search_active:
                    elevator = getattr(self, '_elevator_observation', None)
                    elevator_reason = (
                        None if elevator is None else
                        elevator.stop_reason(self._ros_now_sec())
                    )
                    if elevator_reason is not None:
                        reason = elevator_reason
                stop_display = replace(stop_display, reason_japanese=reason)
            compact_costmap_alert = bool(
                physical_stop and handoff_token is None
                and 'ELEVATOR WAIT' in elevator_statuses
            )
            render_started_monotonic = time.monotonic()
            frame = render_frame(
                image,
                segments,
                state,
                self._color,
                self._thickness,
                detail=detail,
                guidance=guidance,
                guidance_color_bgr=self._guidance_color,
                reference_segments=reference_segments,
                reference_color_bgr=getattr(
                    self, "_reference_color", (255, 255, 0)
                ),
                reference_thickness=getattr(
                    self, "_reference_thickness", 3
                ),
                reference_dash_px=getattr(self, "_reference_dash_px", 14.0),
                reference_gap_px=getattr(self, "_reference_gap_px", 9.0),
                display_mode_label=" | ".join(filter(None, (
                    self._path_display_geometry.label,
                    self._calibration_profile_label,
                ))),
                waypoint_status=waypoint_status,
                final_waypoint_status=final_waypoint_status,
                navigation_status=navigation_status,
                observed_rotation_status=observed_rotation_status,
                travel_distance_status=travel_distance_status,
                travel_distance_status_ja=travel_distance_status_ja,
                debug_overlay=debug_overlay,
                path_alpha=getattr(self, "_path_alpha", 1.0),
                costmap_projection=(
                    costmap_display_projection
                    if getattr(self, "_perception_costmap_camera_overlay_enabled", True)
                    else None
                ),
                costmap_alpha=getattr(self, "_costmap_alpha", 0.42),
                costmap_radius_px=getattr(self, "_costmap_radius", 2),
                costmap_sync_hold_age_sec=(
                    costmap_display_hold_age
                    if getattr(self, "_perception_costmap_camera_overlay_enabled", True)
                    else None
                ),
                costmap_explanation=costmap_explanation,
                costmap_minimap=costmap_minimap,
                costmap_minimap_size_px=getattr(
                    self, "_costmap_minimap_size", 142
                ),
                costmap_minimap_range_m=getattr(
                    self, "_costmap_minimap_range", 3.0
                ),
                costmap_minimap_status=minimap_status,
                costmap_alert=costmap_alert,
                costmap_alert_history=costmap_alert_history,
                compact_costmap_alert=compact_costmap_alert,
                localization_warning=localization_warning,
                robot_view_enabled=robot_view_enabled,
                robot_view_expanded=robot_view_expanded,
                mission_display=mission_display,
                navigation_failure_display=navigation_failure_display,
                route_completion_panel=bool(
                    route_completion is not None
                    and (getattr(self, '_completion_motion', None) is None
                         or not self._completion_motion.dismissed(route_completion))
                ),
                stop_display=stop_display,
                operator_statuses=operator_statuses,
                operator_status_drawn=(
                    handoff_drawn.append if (
                        handoff_token is not None or localization_notice is not None
                        or navigation_token is not None
                    ) else None
                ),
                person_search_active=person_search_active,
                operation_mode=operation_mode,
            )
            live_alert_for_output = costmap_alert
            render_duration_sec = time.monotonic() - render_started_monotonic
        lock = getattr(self, '_map_transition_lock', None)
        with lock if lock is not None else nullcontext():
            if render_epoch != getattr(self, '_map_render_epoch', 0):
                # A map boundary arrived while this frame was being calculated.
                # Never submit its old map overlays to the recorder or display.
                return
            self._diagnostics.state_changed(state, detail)
            recorded = False
            writer_duration_sec = 0.0
            if self._writer is not None:
                writer_started = time.monotonic()
                write_result = self._writer.write(frame)
                # Existing test/custom writers follow cv2 and return None; only an
                # explicit False from the bounded async writer means rejection.
                recorded = write_result is not False
                writer_duration_sec = time.monotonic() - writer_started
            ArPathViewerNode._publish_display_frame(
                self,
                frame,
                getattr(
                    display_image_timing,
                    "source_timestamp_monotonic_sec",
                    None,
                ),
            )
            if live_alert_for_output is not None:
                history_gate = getattr(self, '_costmap_alert_history_gate', None)
                if history_gate is not None:
                    history_gate.mark_drawn(live_alert_for_output)
            if handoff_token is not None and handoff_drawn:
                handoff_notice.mark_drawn(handoff_token, handoff_drawn[0])
            if navigation_token is not None and handoff_drawn:
                navigation_notice.mark_drawn(navigation_token, handoff_drawn[0])
            if localization_notice is not None and handoff_drawn:
                localization_gate.mark_drawn(handoff_drawn[0])
        self._diagnostics.camera_pipeline(
            read_success=captured_image is not None,
            timestamp_usable=captured_image_timing.usable,
            timestamp_reason=captured_image_timing.reason,
            mode=(
                "unavailable" if captured_image is None
                else camera_pipeline_mode
            ),
            pending_frames=(
                0 if frame_delay is None else frame_delay.pending_count
            ),
            discarded_frames=(
                0 if frame_delay is None else frame_delay.discarded
            ),
            recorded=recorded,
            source_metrics=(
                None if captured_image is None and getattr(
                    self, "_image_input_kind", ""
                ) == "ros_image" else source_read_metrics
            ),
            tick_interval_sec=tick_interval_sec,
            tick_duration_sec=time.monotonic() - capture_started_monotonic,
            pre_render_duration_sec=max(
                0.0, render_started_monotonic - capture_finished_monotonic
            ),
            render_duration_sec=render_duration_sec,
            writer_duration_sec=writer_duration_sec,
            target_fps=getattr(self, "_target_fps", 20.0),
            recording_output_frames=(
                0 if self._writer is None
                else getattr(self._writer, "frames_written", 0)
            ),
            recording_duplicate_frames=(
                0 if self._writer is None
                else getattr(self._writer, "duplicate_frames_written", 0)
            ),
            recording_writer_metrics=self._writer,
            source_counter_supplier=getattr(self._image_source, "counter_snapshot", None),
        )

    def _request_shutdown(self, reason: str) -> None:
        if self._shutdown_requested:
            return
        self._shutdown_requested = True
        self._log_info(f"AR Path Viewer shutdown requested: {reason}")
        # Resource destruction (especially OpenCV HighGUI/Tk) belongs to the
        # creating main thread.  main() stops the executor, then destroys the
        # node there.  Shutting down the context wakes executor.spin().
        shutdown_ros_context()

    def _release_resources(self) -> None:
        ArPathViewerNode._require_main_thread(self)
        if self._resources_released:
            return
        self._resources_released = True
        display_frames = getattr(self, "_display_frames", None)
        if display_frames is not None:
            display_frames.close()
        self._image_source.close()
        if bool(getattr(self._image_source, "worker_alive", False)):
            self._log_warning(
                "Camera capture worker did not stop within the bounded timeout"
            )
        if self._writer is not None:
            self._writer.release()
            writer_error = str(getattr(self._writer, "error_reason", ""))
            if writer_error:
                self._log_warning(
                    f"Video writer shutdown status: {writer_error}"
                )
            else:
                self._log_info(
                    "Video writer shutdown status: finalized "
                    f"backend={getattr(self._writer, 'backend_name', 'unknown')} "
                    f"verified={getattr(self._writer, 'finalized', False)} "
                    f"frames={getattr(self._writer, 'frames_written', 0)} "
                    f"fsync_count={getattr(self._writer, 'fsync_count', 0)} "
                    "max_fsync_ms="
                    f"{1000.0 * getattr(self._writer, 'max_fsync_duration_sec', 0.0):.3f}"
                )
            directory_sync = getattr(self._writer, 'directory_sync_status', 'unavailable')
            if directory_sync.startswith('failed') or directory_sync == 'pending':
                self._log_warning(
                    f"Recording directory durability not confirmed: {directory_sync}"
                )
            self._writer = None
        if self._display_window is not None:
            self._display_window.close()
        log_gui = getattr(self, "_log_gui", None)
        if log_gui is not None:
            log_gui.close()
        session_log = getattr(self, "_session_log", None)
        if session_log is not None:
            session_log.close()

    def destroy_node(self):
        self._release_resources()
        return super().destroy_node()


def is_exit_key(key_code: int) -> bool:
    """Recognize q/Q and common Win32, GTK, and Qt F10 codes."""
    if key_code is None or key_code < 0:
        return False
    code = int(key_code) & 0xFFFFFFFF
    return code in {ord("q"), ord("Q"), 0x00790000, 0x0000FFC7, 0x01000039}


def _travel_distance_labels(snapshot) -> tuple[str, str]:
    """Return honest ASCII/Japanese labels for one frozen odometry result."""
    if snapshot is None:
        return '', ''
    if not snapshot.available:
        return 'ODOM DISTANCE: UNAVAILABLE', '走行距離：計測不可'
    if snapshot.is_observed_lower_bound:
        return (
            f'ODOM OBSERVED MIN: ~{snapshot.observed_m:.1f} m',
            f'走行距離（観測下限）：約 {snapshot.observed_m:.1f} m',
        )
    return (
        f'ODOM TRAVELED: ~{snapshot.observed_m:.1f} m',
        f'走行距離：約 {snapshot.observed_m:.1f} m',
    )


def is_debug_toggle_key(key_code: int) -> bool:
    """Use D/d for a backend-independent normal/debug overlay toggle."""
    if key_code is None or key_code < 0:
        return False
    return (int(key_code) & 0xFFFFFFFF) in {ord('d'), ord('D')}


def perception_toggle_key(key_code: int):
    """Map review-only UI keys without changing any Nav2 setting."""
    if key_code is None or key_code < 0:
        return None
    code = int(key_code) & 0xFFFFFFFF
    mapping = {
        ord('c'): ("_perception_costmap_visible", "COSTMAP AR"),
        ord('C'): ("_perception_costmap_visible", "COSTMAP AR"),
        ord('m'): ("_perception_minimap_visible", "MINIMAP"),
        ord('M'): ("_perception_minimap_visible", "MINIMAP"),
        ord('e'): ("_perception_explanation_visible", "EXPLANATION"),
        ord('E'): ("_perception_explanation_visible", "EXPLANATION"),
        ord('a'): ("_perception_alert_visible", "COST ALERT"),
        ord('A'): ("_perception_alert_visible", "COST ALERT"),
    }
    return mapping.get(code)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ArPathViewerNode()
    signal_handlers = install_termination_signal_handlers(node)
    # HighGUI requires window creation, imshow/waitKey, and destruction on one
    # thread (the process main thread on Qt/GTK).  ROS callbacks therefore run
    # in this background executor while the main thread pumps the GUI below.
    # Three workers keep render, the locked latest-only camera callback, and
    # the locked route/reference/TF callbacks independently schedulable.
    # Costmap remains in the render timer's mutually-exclusive default group:
    # CostmapStore/TransformQueue are intentionally single-owner structures.
    # HighGUI itself remains on this main thread.
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    executor_done = threading.Event()
    executor_failure: list[tuple[BaseException, str]] = []

    def spin_ros_callbacks() -> None:
        try:
            executor.spin()
        except ExternalShutdownException:
            # q/F10 or a sibling launch shutdown closes the ROS context.
            pass
        except BaseException as exc:  # reported and re-raised on main below
            executor_failure.append((exc, traceback.format_exc()))
        finally:
            executor_done.set()

    executor_thread = threading.Thread(
        target=spin_ros_callbacks,
        name="ar-path-viewer-ros-executor",
        daemon=False,
    )
    executor_thread.start()
    pending_failure: BaseException | None = None
    try:
        node.run_main_thread_ui(executor_done)
        signal_reason = getattr(node, "_termination_signal_reason", "")
        if signal_reason:
            node._log_info(
                "AR Path Viewer shutdown requested: " + signal_reason
            )
        if executor_failure:
            pending_failure, failure_traceback = executor_failure[0]
            node._log_error(
                "Unhandled ROS executor exception: "
                f"{type(pending_failure).__name__}: {pending_failure}\n"
                f"{failure_traceback}"
            )
    except KeyboardInterrupt:
        if rclpy.ok(context=node.context):
            node._request_shutdown("Ctrl+C")
    except Exception as exc:
        node._log_error(
            f"Unhandled exception: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        )
        pending_failure = exc
    finally:
        # Wake spin() before waiting for the worker.  Resource release is
        # deliberately postponed until the executor has stopped, so camera
        # read/render/write cannot race close()/release().
        shutdown_ros_context()
        try:
            executor.shutdown(timeout_sec=2.0)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        executor_thread.join(timeout=2.0)
        if executor_thread.is_alive():
            node._log_error(
                "ROS executor did not stop within 2.0s; a camera read or ROS "
                "callback may be blocked, and forced cleanup is not a normal "
                "shutdown result"
            )
            if pending_failure is None:
                pending_failure = RuntimeError("ROS executor shutdown timed out")
        try:
            node.destroy_node()
        except (KeyboardInterrupt, ExternalShutdownException):
            # launch may forward a second SIGINT while rclpy is already
            # destroying internal services. Viewer resources were released
            # first by the destroy_node override, so this is normal unwind.
            pass
        try:
            shutdown_ros_context()
        except KeyboardInterrupt:
            pass
        restore_termination_signal_handlers(signal_handlers)
    if pending_failure is not None:
        raise pending_failure


def shutdown_ros_context() -> None:
    """Idempotently shut down rclpy after node destruction."""
    rclpy.try_shutdown()


def install_termination_signal_handlers(node) -> dict[int, object]:
    """Turn TERM/HUP into a bounded main-loop exit, never resource cleanup.

    Python invokes these handlers on its main thread. They only set two Python
    fields; encoder finalization remains in the ordinary main-thread ``finally``
    path. SIGKILL and power loss are handled by fragmented MP4 independently.
    """
    previous: dict[int, object] = {}

    def request_exit(signum, _frame) -> None:
        if not getattr(node, "_shutdown_requested", False):
            node._termination_signal_reason = signal.Signals(signum).name
            node._shutdown_requested = True

    for signum in (signal.SIGHUP, signal.SIGTERM):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, request_exit)
    return previous


def restore_termination_signal_handlers(previous: dict[int, object]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, handler)
