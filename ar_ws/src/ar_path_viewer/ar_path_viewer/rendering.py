"""OpenCV rendering for viewer states and real projected path segments."""

from functools import lru_cache
import math
import textwrap
from typing import Iterable, Tuple

import cv2
import numpy as np

from .costmap_overlay import ProjectedCostmap
from .costmap_explanation import CostmapExplanation
from .costmap_alerts import CostmapAlert, CostmapAlertHistory
from .costmap_minimap import (
    CostmapMinimap,
    draw_robot_view_panel,
    draw_robot_view_tab,
)
from .display_window import draw_localized_label
from .localization_monitor import LocalizationWarning
from .offscreen_guidance import OffscreenGuidance
from .operator_ui import (
    MissionDisplay,
    OperatorUiRenderer,
    StopDisplay,
    _distance,
    _elapsed,
)


_OPERATOR_UI = OperatorUiRenderer()


VALID_STATES = {
    "ACTIVE",
    "NO PATH",
    "PATH STALE",
    "TF UNAVAILABLE",
    "CAMERA UNAVAILABLE",
    "FRAME SYNC WAIT",
    "PATH OUT OF VIEW",
    "LOCALIZING",
    "LOCALIZATION UNSTABLE",
    "REPLANNING",
    "NAVIGATION HOLD",
    "MAPPING READY",
    "MANUAL MAPPING",
    "MAPPING SESSION ENDED",
    "INVALID CONFIG",
}


# These are Nav2 cost classes, not a claim about camera-visible object type or
# generic danger.  BGR colors are deliberately distinct from green real Path,
# cyan reference Path, and orange direction guidance.
COSTMAP_UNKNOWN_BGR = (155, 135, 105)
COSTMAP_HIGH_BGR = (20, 190, 230)
COSTMAP_LETHAL_BGR = (205, 45, 235)


def draw_costmap_explanation(
    frame: np.ndarray,
    explanation: CostmapExplanation | None,
) -> None:
    """Draw one compact evidence label without covering the navigation card."""
    if explanation is None:
        return
    accent = {
        "low_cost": (80, 210, 170),
        "side_cost": COSTMAP_HIGH_BGR,
        "replanning": COSTMAP_HIGH_BGR,
        "blocked": COSTMAP_LETHAL_BGR,
    }.get(explanation.kind, (210, 210, 210))
    font = cv2.FONT_HERSHEY_SIMPLEX
    label = explanation.label[:38]
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, 0.50, 1
    )
    width = min(370, max(230, text_width + 22))
    left, top, height = 10, 50, 53
    layer = frame.copy()
    cv2.rectangle(
        layer, (left, top), (left + width, top + height), (18, 18, 18), -1
    )
    cv2.addWeighted(layer, 0.86, frame, 0.14, 0.0, frame)
    cv2.rectangle(frame, (left, top), (left + 5, top + height), accent, -1)
    cv2.putText(
        frame, "COSTMAP + PLAN", (left + 14, top + 16), font,
        0.34, (190, 190, 190), 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame, label, (left + 14, top + 38 + baseline // 2), font,
        0.50, accent, 1, cv2.LINE_AA,
    )


def draw_costmap_alert(
    frame: np.ndarray,
    alert: CostmapAlert | None,
    display_status: str = "LIVE",
) -> None:
    """Draw prominent, evidence-bound Nav2 Costmap information."""
    if alert is None:
        return
    accent = (
        (30, 30, 245)
        if alert.kind in ("nearby", "lethal_path")
        else COSTMAP_HIGH_BGR
    )
    if alert.kind == "path_updated":
        # This is an event, not Costmap danger evidence.  Keep it compact.
        label = alert.label[:38]
        cv2.rectangle(frame, (10, 109), (265, 145), (18, 18, 18), -1)
        cv2.rectangle(frame, (10, 109), (15, 145), COSTMAP_HIGH_BGR, -1)
        cv2.putText(frame, label, (24, 133), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, COSTMAP_HIGH_BGR, 1, cv2.LINE_AA)
        return
    label = alert.label[:38]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(label, font, 0.48, 1)
    detail_label = ""
    for prefix, title in (
        ("nearest_lethal_m=", "LETHAL CELL GAP"),
        ("path_distance_m=", "PATH GAP"),
        ("forward_cost_m=", "FRONT RANGE"),
    ):
        if alert.detail.startswith(prefix):
            try:
                detail_label = f"{title} {float(alert.detail[len(prefix):].split()[0]):.2f} m"
            except ValueError:
                detail_label = ""
            break
    if alert.detail == "confirmed_real_plan_generation_change":
        detail_label = "REAL /plan GENERATION CHANGED"
    left, top, width, height = 10, 104, min(465, frame.shape[1] - 20), 99
    layer = frame.copy()
    background = (20, 20, 95) if alert.kind in ("nearby", "lethal_path") else (10, 65, 85)
    cv2.rectangle(layer, (left, top), (left + width, top + height), background, -1)
    cv2.addWeighted(layer, 0.76, frame, 0.24, 0.0, frame)
    cv2.rectangle(frame, (left, top), (left + width, top + height), accent, 3)
    cv2.rectangle(frame, (left, top), (left + 8, top + height), accent, -1)
    # The triangle is font-independent; Japanese text has a safe ASCII fallback.
    triangle = np.asarray(((left + 19, top + 55), (left + 45, top + 9),
                           (left + 71, top + 55)), np.int32)
    cv2.fillConvexPoly(frame, triangle, accent, cv2.LINE_AA)
    cv2.putText(frame, "!", (left + 40, top + 46), font, 0.78,
                (20, 20, 20), 2, cv2.LINE_AA)
    lethal = alert.kind in ("nearby", "lethal_path")
    draw_localized_label(
        frame, (left + 82, top + 4, left + width - 8, top + 51),
        "危険！" if lethal else "注意",
        "LETHAL COSTMAP CELL" if lethal else "COSTMAP CAUTION",
        accent, 37,
    )
    reason_japanese = {
        "lethal_path": "経路付近に通行不可領域",
        "nearby": "ロボット近傍に通行不可領域",
        "high_path": "経路付近に高コスト領域",
        "forward": "ロボット前方に高コスト領域",
    }.get(alert.kind, "Nav2 Costmapによる判定")
    draw_localized_label(
        frame, (left + 12, top + 55, left + width - 8, top + 78),
        reason_japanese, label, (245, 245, 245), 19,
    )
    evidence_label = (
        f"NAV2 LOCAL COSTMAP | {detail_label} | NOT CAMERA DETECTION"
        if detail_label else "NAV2 LOCAL COSTMAP | NOT CAMERA DETECTION"
    )
    cv2.putText(
        frame, evidence_label, (left + 14, top + 93), font,
        0.29, (230, 230, 230), 1, cv2.LINE_AA,
    )
    if display_status in ("CLEARED", "UNCONFIRMED"):
        status_label = (
            "CLEARED - MINIMUM DISPLAY"
            if display_status == "CLEARED"
            else "CURRENT EVIDENCE UNAVAILABLE"
        )
        status_width = cv2.getTextSize(
            status_label, font, 0.28, 1
        )[0][0]
        cv2.rectangle(
            frame,
            (left + width - status_width - 13, top + 78),
            (left + width - 5, top + 97),
            (25, 25, 25), -1,
        )
        cv2.putText(
            frame, status_label,
            (left + width - status_width - 9, top + 92),
            font, 0.28, (190, 190, 190), 1, cv2.LINE_AA,
        )


def draw_compact_costmap_alert(
    frame: np.ndarray, alert: CostmapAlert | None,
) -> None:
    """Show live Costmap evidence without replacing an elevator wait banner."""
    if alert is None:
        return
    lethal = alert.kind in ('nearby', 'lethal_path')
    accent = (30, 30, 245) if lethal else COSTMAP_HIGH_BGR
    label = 'LETHAL COST' if lethal else 'HIGH COST'
    left = max(8, frame.shape[1] - 214)
    top, right, bottom = 50, frame.shape[1] - 10, 94
    layer = frame.copy()
    cv2.rectangle(layer, (left, top), (right, bottom), (18, 18, 18), -1)
    cv2.addWeighted(layer, 0.84, frame, 0.16, 0.0, frame)
    cv2.rectangle(frame, (left, top), (right, bottom), accent, 2)
    cv2.putText(
        frame, 'COSTMAP', (left + 10, top + 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (205, 205, 205), 1, cv2.LINE_AA,
    )
    draw_localized_label(
        frame, (left + 10, top + 17, right - 8, bottom - 3),
        '危険' if lethal else '注意', label, accent, 18,
    )


def draw_costmap_alert_history(
    frame: np.ndarray, history: CostmapAlertHistory | None
) -> None:
    """Draw a recent-event notice that cannot be mistaken for a live alert."""
    if history is None:
        return
    left, top = 10, 109
    width, height = min(370, frame.shape[1] - 20), 68
    accent = (80, 150, 205)
    layer = frame.copy()
    cv2.rectangle(
        layer, (left, top), (left + width, top + height), (28, 34, 42), -1
    )
    cv2.addWeighted(layer, 0.68, frame, 0.32, 0.0, frame)
    cv2.rectangle(frame, (left, top), (left + width, top + height), accent, 1)
    draw_localized_label(
        frame, (left + 12, top + 5, left + width - 8, top + 31),
        ("直前に注意を検出" if history.alert.kind in ("high_path", "forward")
         else "直前に危険を検出"),
        "PREVIOUS COSTMAP NOTICE", accent, 18,
    )
    status_ja = (
        "現在の判定：解除"
        if history.current_status == "CLEARED"
        else "現在の判定：未確認"
    )
    status_en = (
        "CURRENT: CLEARED"
        if history.current_status == "CLEARED"
        else "CURRENT: UNCONFIRMED"
    )
    draw_localized_label(
        frame, (left + 12, top + 32, left + width - 8, top + 57),
        status_ja, status_en, (215, 215, 215), 16,
    )
    cv2.putText(
        frame, f"HISTORY {history.age_sec:.1f}s", (left + width - 98, top + 64),
        cv2.FONT_HERSHEY_SIMPLEX, 0.27, (150, 150, 150), 1, cv2.LINE_AA,
    )


def draw_localization_warning(
    frame: np.ndarray, warning: LocalizationWarning | None
) -> None:
    """Draw current and recovered localization states without implying control."""
    if warning is None:
        return
    active = warning.active
    left, top = 10, 207
    width = min(400, frame.shape[1] - 20)
    height = 72 if active else 58
    accent = (35, 45, 245) if active else (80, 150, 205)
    background = (18, 18, 92) if active else (28, 34, 42)
    layer = frame.copy()
    cv2.rectangle(
        layer, (left, top), (left + width, top + height), background, -1
    )
    cv2.addWeighted(layer, 0.78 if active else 0.66, frame,
                    0.22 if active else 0.34, 0.0, frame)
    cv2.rectangle(frame, (left, top), (left + width, top + height), accent,
                  3 if active else 1)
    cv2.rectangle(frame, (left, top), (left + 7, top + height), accent, -1)
    unstable = active and warning.reason in (
        "AMCL UNCERTAINTY HIGH", "AMCL POSITION JUMP", "AMCL YAW JUMP",
        "LOCALIZATION UNSTABLE",
    )
    title = ("LOCALIZATION UNSTABLE" if unstable else
             "LOCALIZATION WARNING" if active else "RECENT LOCALIZATION WARNING")
    draw_localized_label(
        frame, (left + 12, top + 3, left + width - 12, top + 30),
        "自己位置不安定！" if unstable else
        "自己位置を確認できません" if active else "自己位置情報は復旧しました",
        title, accent, 20,
    )
    reason_japanese = (
        "位置推定の信頼性が低下" if unstable else
        "自己位置情報の更新が遅れています"
        if "STALE" in warning.reason
        else "位置情報の正確さを確認してください"
    )
    draw_localized_label(
        frame, (left + 12, top + 29, left + width - 12, top + 52),
        reason_japanese,
        warning.reason[:43], (245, 245, 245), 16,
    )
    if active:
        detail = warning.detail.replace("\n", " ")[:57]
        cv2.putText(
            frame, detail, (left + 15, top + 64), cv2.FONT_HERSHEY_SIMPLEX,
            0.28, (210, 210, 210), 1, cv2.LINE_AA,
        )
    else:
        cv2.putText(
            frame, f"RECOVERED {warning.age_sec:.1f}s AGO",
            (left + width - 144, top + 51), cv2.FONT_HERSHEY_SIMPLEX,
            0.27, (170, 170, 170), 1, cv2.LINE_AA,
        )


def draw_costmap_overlay(
    image: np.ndarray,
    projection: ProjectedCostmap | None,
    *,
    alpha: float = 0.42,
    radius_px: int = 2,
) -> np.ndarray:
    """Draw outlined ground patches below every navigation overlay layer."""
    if projection is None or projection.visible_points == 0:
        return image.copy()
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("costmap overlay alpha must be in (0, 1]")
    if radius_px < 1:
        raise ValueError("costmap marker radius must be positive")
    frame = image.copy()
    layer = frame.copy()
    outline = (12, 12, 12)

    # The previous implementation allocated and dilated six full 640x480
    # masks on every camera frame. Projection already bounds each class to a
    # small, configured sample, so drawing only those markers is materially
    # cheaper while preserving the same outlined ground-patch semantics.
    for x_value, y_value in projection.unknown_pixels:
        cv2.circle(
            layer, (int(x_value), int(y_value)), radius_px,
            COSTMAP_UNKNOWN_BGR, -1, cv2.LINE_8,
        )
    for x_value, y_value in projection.high_cost_pixels:
        center = (int(x_value), int(y_value))
        cv2.circle(layer, center, radius_px + 4, outline, -1, cv2.LINE_8)
        cv2.circle(
            layer, center, radius_px + 2,
            COSTMAP_HIGH_BGR, -1, cv2.LINE_8,
        )
    lethal_radius = radius_px * 2
    for x_value, y_value in projection.lethal_cost_pixels:
        center_x, center_y = int(x_value), int(y_value)
        for patch_radius, color in (
            (lethal_radius + 6, outline),
            (lethal_radius + 4, COSTMAP_LETHAL_BGR),
        ):
            diamond = np.asarray(
                (
                    (center_x, center_y - patch_radius),
                    (center_x + patch_radius, center_y),
                    (center_x, center_y + patch_radius),
                    (center_x - patch_radius, center_y),
                ),
                dtype=np.int32,
            )
            cv2.fillConvexPoly(layer, diamond, color, cv2.LINE_8)
    cv2.addWeighted(layer, alpha, frame, 1.0 - alpha, 0.0, frame)
    return frame


def _draw_segment_batch(
    frame: np.ndarray,
    segments: Iterable[Tuple[Tuple[int, int], Tuple[int, int]]],
    color_bgr: Tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw every real projected segment with fewer Python/OpenCV calls.

    A 2-point polyline is pixel-identical to cv2.line (including LINE_AA).
    Never connect adjacent segments, because clipping or Path invalidation
    may introduce gaps that must remain visible and truthful.
    """
    segment_list = list(segments)
    if not segment_list:
        return
    endpoints = np.asarray(segment_list, dtype=np.int32).reshape(-1, 2, 2)
    cv2.polylines(
        frame, endpoints, False, color_bgr, thickness, cv2.LINE_AA
    )


def direction_arrow_segments(
    segments: Iterable[Tuple[Tuple[int, int], Tuple[int, int]]],
    spacing_px: float = 90.0,
    minimum_path_px: float = 18.0,
    arrow_length_px: float = 18.0,
) -> list[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Place arrow shafts along visible projected segments without moving the path."""
    segment_list = list(segments)
    chains: list[list[Tuple[Tuple[int, int], Tuple[int, int]]]] = []
    current: list[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for start, end in segment_list:
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        if length < 1.0:
            continue
        if current and math.hypot(
            start[0] - current[-1][1][0], start[1] - current[-1][1][1]
        ) > 2.0:
            chains.append(current)
            current = []
        current.append((start, end))
    if current:
        chains.append(current)

    arrows: list[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for chain in chains:
        lengths = [
            math.hypot(end[0] - start[0], end[1] - start[1])
            for start, end in chain
        ]
        total = sum(lengths)
        if total < minimum_path_px:
            continue
        targets = list(np.arange(spacing_px, total + 1e-9, spacing_px))
        if not targets:
            targets = [total]
        elif total - targets[-1] >= spacing_px * 0.65:
            targets.append(total)
        # Targets ascend.  Reusing the segment cursor avoids walking the
        # entire green Path anew for every single direction arrow.
        walked = 0.0
        segment_index = 0
        for target_distance in targets:
            while (
                segment_index < len(chain) - 1
                and walked + lengths[segment_index] + 1e-9 < target_distance
            ):
                walked += lengths[segment_index]
                segment_index += 1
            start, end = chain[segment_index]
            length = lengths[segment_index]
            fraction = min(1.0, max(0.0, (target_distance - walked) / length))
            target = np.array(start, dtype=float) + fraction * (
                np.array(end, dtype=float) - np.array(start, dtype=float)
            )
            unit = (np.array(end, dtype=float) - np.array(start, dtype=float)) / length
            origin = target - unit * min(arrow_length_px, target_distance)
            arrows.append(
                (
                    tuple(np.rint(origin).astype(int)),
                    tuple(np.rint(target).astype(int)),
                )
            )
    return arrows


def dashed_line_segments(
    segments: Iterable[Tuple[Tuple[int, int], Tuple[int, int]]],
    dash_px: float = 14.0,
    gap_px: float = 9.0,
) -> list[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Split real projected segments into a stable dash pattern."""
    if dash_px <= 0.0 or gap_px < 0.0:
        raise ValueError("dash_px must be positive and gap_px non-negative")
    period = dash_px + gap_px
    phase = 0.0
    output = []
    for start, end in segments:
        start_x, start_y = float(start[0]), float(start[1])
        delta_x = float(end[0]) - start_x
        delta_y = float(end[1]) - start_y
        length = math.hypot(delta_x, delta_y)
        if length < 1.0:
            continue
        unit_x, unit_y = delta_x / length, delta_y / length
        distance = 0.0
        while distance < length - 1e-9:
            in_period = phase % period
            step = min(length - distance, period - in_period)
            if in_period < dash_px:
                visible = min(step, dash_px - in_period)
                if visible > 0.5:
                    dash_start_x = start_x + unit_x * distance
                    dash_start_y = start_y + unit_y * distance
                    output.append(
                        (
                            (round(dash_start_x), round(dash_start_y)),
                            (
                                round(dash_start_x + unit_x * visible),
                                round(dash_start_y + unit_y * visible),
                            ),
                        )
                    )
            distance += step
            phase += step
        # Projection clipping may split one continuous path by rounding only;
        # retaining phase prevents every source segment looking like a solid line.
    return output


def offscreen_arrow_geometry(
    width: int,
    height: int,
    guidance: OffscreenGuidance,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Place a fixed UI arrow; it is deliberately not a floor projection."""
    center_x = width // 2
    start_y = max(32, height - 26)
    end_y = max(18, start_y - max(54, int(round(height * 0.16))))
    maximum_horizontal = max(30, int(round(width * 0.18)))
    horizontal = int(round(
        -guidance.bearing_deg / 80.0 * maximum_horizontal
    ))
    end_x = int(np.clip(center_x + horizontal, 12, width - 13))
    return (center_x, start_y), (end_x, end_y)


def _draw_offscreen_guidance(
    frame: np.ndarray,
    guidance: OffscreenGuidance,
    color_bgr: Tuple[int, int, int],
) -> None:
    # Use the same immediately recognisable navigation card whether the real
    # Path is visible or outside the camera view.  The state banner still says
    # PATH OUT OF VIEW; the card never pretends to be projected geometry.
    _draw_direction_panel(frame, guidance, color_bgr)


def _draw_bottom_badge(
    frame: np.ndarray,
    label: str,
    color_bgr: Tuple[int, int, int],
    *,
    align_right: bool = False,
    offset_y: int = 0,
) -> None:
    if not label:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.50
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, scale, thickness
    )
    x = frame.shape[1] - text_width - 14 if align_right else 14
    x = max(8, x)
    y = frame.shape[0] - 14 - offset_y
    cv2.rectangle(
        frame,
        (x - 6, y - text_height - 6),
        (min(frame.shape[1] - 1, x + text_width + 6), y + baseline + 5),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame, label, (x, y), font, scale, color_bgr,
        thickness, cv2.LINE_AA,
    )


def _draw_direction_panel(
    frame: np.ndarray,
    guidance: OffscreenGuidance,
    color_bgr: Tuple[int, int, int],
) -> None:
    """Draw a prominent turn-shaped cue without inventing route geometry."""
    width, height = frame.shape[1], frame.shape[0]
    panel_width = min(228, max(188, int(round(width * 0.36))))
    panel_height = 74
    right = width - 10
    left = right - panel_width
    # Projected floor routes occupy the lower half of the C920 image.  Keeping
    # the fixed UI card below the state banner but above the floor preserves
    # both the green real Path and cyan reference Path.
    top = min(max(50, int(round(height * 0.11))), height - panel_height - 8)
    bottom = top + panel_height
    cv2.rectangle(frame, (left, top), (right, bottom), (18, 18, 18), -1)
    cv2.rectangle(frame, (left, top), (right, bottom), color_bgr, 2, cv2.LINE_AA)

    icon_left = left + 12
    icon_right = left + 72
    icon_center = (icon_left + icon_right) // 2
    arrow_bottom = bottom - 12
    arrow_turn_y = top + 26
    arrow_top = top + 11
    if guidance.direction in ('ROTATE LEFT', 'ROTATE RIGHT'):
        # Circular-arrow symbol means observed turn in place, not a
        # proposed Nav2 floor-path segment.
        clockwise = guidance.direction == 'ROTATE RIGHT'
        cv2.ellipse(
            frame, (icon_center, top + 39), (19, 19), 0,
            40, 315, color_bgr, 4, cv2.LINE_AA,
        )
        tip_x = icon_center + (14 if clockwise else -14)
        tip_y = top + 24
        cv2.arrowedLine(
            frame, (icon_center, top + 20), (tip_x, tip_y),
            color_bgr, 4, cv2.LINE_AA, tipLength=0.55,
        )
        label = guidance.direction
    elif guidance.direction == 'LEFT':
        cv2.line(
            frame, (icon_center, arrow_bottom), (icon_center, arrow_turn_y),
            color_bgr, 6, cv2.LINE_AA,
        )
        cv2.arrowedLine(
            frame, (icon_center, arrow_turn_y), (icon_left, arrow_turn_y),
            color_bgr, 6, cv2.LINE_AA, tipLength=0.42,
        )
        label = 'TURN LEFT'
    elif guidance.direction == 'RIGHT':
        cv2.line(
            frame, (icon_center, arrow_bottom), (icon_center, arrow_turn_y),
            color_bgr, 6, cv2.LINE_AA,
        )
        cv2.arrowedLine(
            frame, (icon_center, arrow_turn_y), (icon_right, arrow_turn_y),
            color_bgr, 6, cv2.LINE_AA, tipLength=0.42,
        )
        label = 'TURN RIGHT'
    else:
        cv2.arrowedLine(
            frame, (icon_center, arrow_bottom), (icon_center, arrow_top),
            color_bgr, 6, cv2.LINE_AA, tipLength=0.30,
        )
        label = 'GO STRAIGHT'
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.51 if guidance.direction.startswith('ROTATE') else 0.62
    thickness = 2
    (text_width, text_height), _ = cv2.getTextSize(label, font, scale, thickness)
    text_x = max(left + 82, right - text_width - 10)
    text_y = top + (panel_height + text_height) // 2 - 2
    cv2.putText(
        frame, label, (text_x, text_y), font, scale, color_bgr,
        thickness, cv2.LINE_AA,
    )


def _draw_navigation_status(frame: np.ndarray, label: str) -> None:
    if not label:
        return
    _draw_bottom_badge(frame, label, (180, 180, 180), align_right=True)


_FAILURE_JAPANESE = {
    'PLANNER FAILED': '経路生成失敗',
    'CONTROLLER FAILED': '経路追従失敗',
    'NAVIGATION FAILED': '自律走行失敗',
    'LOCALIZATION LOST': '自己位置ロスト',
    'MAP SWITCH FAILED': 'マップ切り替え失敗',
    'ELEVATOR FAULT': 'エレベーター異常',
}


def _result_rect(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, max(1, width - 16) / 460, max(1, height - 16) / 244)
    w, h = max(1, int(460 * scale)), max(1, int(244 * scale))
    left, top = (width - w) // 2, min(max(0, height - h), max(0, (height - h) // 2 - 16))
    return left, top, left + w, top + h


@lru_cache(maxsize=16)
def _result_card(failed, reason, terminal, progress, percent, reached,
                 reached_percent, reached_exact, wp, distance, elapsed):
    """Cache the result by displayed values, not raw frame or elapsed time."""
    accent = (100, 100, 255) if failed else (105, 255, 130)
    border = (40, 40, 250) if failed else (50, 240, 100)
    background = (14, 14, 68) if failed else (16, 45, 24)
    pale = (220, 220, 245) if failed else (220, 250, 230)
    muted = (165, 165, 215) if failed else (175, 205, 180)
    card = np.full((244, 460, 3), background, np.uint8)
    cv2.rectangle(card, (1, 1), (458, 242), border, 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put(text, x, y, color=pale, size=.55, thickness=1, max_width=420, align='left'):
        width = cv2.getTextSize(text, font, size, thickness)[0][0]
        if width > max_width:
            size *= max_width / width
            width = cv2.getTextSize(text, font, size, thickness)[0][0]
        if align == 'center':
            x -= width // 2
        elif align == 'right':
            x -= width
        cv2.putText(card, text, (x, y), font, size, color, thickness, cv2.LINE_AA)

    title = 'NAVIGATION FAILED' if failed else 'ROUTE COMPLETE'
    put(title, 230, 28, accent, .82, 2, align='center')
    if failed:
        draw_localized_label(card, (12, 33, 448, 61),
                             _FAILURE_JAPANESE.get(reason, '自律走行失敗'),
                             reason if reason in _FAILURE_JAPANESE else 'NAVIGATION FAILED',
                             pale, 22)
        draw_localized_label(card, (12, 61, 448, 82),
                             '走行異常終了' if terminal else '走行継続不能',
                             'RUN FAILED' if terminal else 'NAVIGATION CANNOT CONTINUE', pale, 16)
    else:
        draw_localized_label(card, (12, 38, 448, 80),
                             '走行終了', 'RUN FINISHED', pale, 26)
    cv2.line(card, (18, 88), (441, 88), muted, 1)
    put('MISSION PROGRESS', 18, 105, muted, .39, max_width=230)
    put(progress, 18, 127, pale, .66, 1, max_width=300)
    rate = '--%' if percent is None else f'{percent}%'
    put(rate, 442, 127, accent, .83, 2, max_width=135, align='right')
    cv2.rectangle(card, (18, 134), (441, 140), muted, -1)
    if percent is not None and percent > 0:
        cv2.rectangle(card, (18, 134), (18 + 423 * percent // 100, 140), border, -1)
    reached_rate = '--%' if reached_percent is None else f'{reached_percent}%'
    confirmed_only = reached_percent is not None and not reached_exact
    put(f'WP REACHED  {reached}  |  {reached_rate}', 18, 160, pale, .49,
        max_width=300 if confirmed_only else 424)
    if confirmed_only:
        draw_localized_label(card, (326, 146, 442, 163),
                             '到達確認済み', 'CONFIRMED', muted, 13)
    if failed and wp is not None:
        put(f'FAILED WP #{wp}', 18, 178, accent, .46, max_width=424)
    cv2.line(card, (18, 183), (441, 183), muted, 1)
    cv2.line(card, (230, 191), (230, 232), muted, 1)
    draw_localized_label(card, (18, 188, 220, 207), '走行距離', 'ODOM', muted, 14)
    draw_localized_label(card, (240, 188, 442, 207), '走行時間', 'TIME', muted, 14)
    put(distance, 119, 229, pale, .73, 2, max_width=202, align='center')
    put(elapsed, 341, 229, pale, .73, 2, max_width=202, align='center')
    return card


def _draw_result_card(frame, mission, failure=None):
    failed = failure is not None or bool(mission is not None and mission.failed)
    reason = (failure.reason if failure is not None else
              mission.failure_reason if mission is not None else '')
    valid = (mission is not None and type(mission.passed) is int
             and type(mission.total) is int and 0 <= mission.passed <= mission.total
             and mission.total > 0)
    progress = f'{mission.passed} / {mission.total} WP' if valid else '-- / -- WP'
    percent = 100 * mission.passed // mission.total if valid else None
    # Only the correlated failure evidence identifies a failed WP. A next
    # waypoint from an old cached progress card is not failure evidence.
    wp = (getattr(failure, 'waypoint_number', None) if failure is not None else
          mission.next_number if failed and mission is not None else None)
    reached_valid = (mission is not None and type(mission.reached) is int
                     and type(mission.total) is int and mission.total > 0
                     and 0 <= mission.reached <= mission.total)
    reached_exact = reached_valid and mission.reached_exact
    reached_percent = 100 * mission.reached // mission.total if reached_valid else None
    reached = (f'{mission.reached} / {mission.total} WP'
               if reached_valid else '-- / -- WP')
    card = _result_card(
        failed, reason, bool(mission is not None and mission.finished),
        progress, percent, reached, reached_percent, reached_exact,
        wp if type(wp) is int else None,
        _distance(mission.odom_distance_m, mission.odom_lower_bound) if mission else '-- m',
        _elapsed(mission.elapsed_sec) if mission else '--:--',
    )
    left, top, right, bottom = _result_rect(frame)
    if (bottom - top, right - left) != card.shape[:2]:
        card = cv2.resize(card, (right - left, bottom - top), interpolation=cv2.INTER_AREA)
    frame[top:bottom, left:right] = card


def render_frame(
    image: np.ndarray,
    segments: Iterable[Tuple[Tuple[int, int], Tuple[int, int]]],
    state: str,
    color_bgr: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 5,
    detail: str = "",
    guidance: OffscreenGuidance | None = None,
    guidance_color_bgr: Tuple[int, int, int] = (0, 165, 255),
    reference_segments: Iterable[
        Tuple[Tuple[int, int], Tuple[int, int]]
    ] = (),
    reference_color_bgr: Tuple[int, int, int] = (255, 255, 0),
    reference_thickness: int = 3,
    reference_dash_px: float = 14.0,
    reference_gap_px: float = 9.0,
    display_mode_label: str = "",
    waypoint_status: str = "",
    final_waypoint_status: str = "",
    navigation_status: str = "",
    debug_overlay: bool = True,
    path_alpha: float = 1.0,
    costmap_projection: ProjectedCostmap | None = None,
    costmap_alpha: float = 0.42,
    costmap_radius_px: int = 2,
    costmap_sync_hold_age_sec: float | None = None,
    costmap_explanation: CostmapExplanation | None = None,
    costmap_minimap: CostmapMinimap | None = None,
    costmap_minimap_size_px: int = 142,
    costmap_minimap_range_m: float = 3.0,
    costmap_minimap_status: str = "",
    costmap_alert: CostmapAlert | None = None,
    costmap_alert_history: CostmapAlertHistory | None = None,
    compact_costmap_alert: bool = False,
    localization_warning: LocalizationWarning | None = None,
    robot_view_enabled: bool = False,
    robot_view_expanded: bool = False,
    observed_rotation_status: str = '',
    travel_distance_status: str = '',
    travel_distance_status_ja: str = '',
    mission_display: MissionDisplay | None = None,
    navigation_failure_display=None,
    stop_display: StopDisplay | None = None,
    operator_statuses: Iterable[str] = (),
    person_search_active: bool = False,
    operation_mode: str = "autonomous",
    operator_status_drawn=None,
    route_completion_panel: bool = True,
) -> np.ndarray:
    if state not in VALID_STATES:
        raise ValueError(f"unsupported viewer state: {state}")
    if operation_mode not in ("autonomous", "manual_mapping"):
        raise ValueError("unsupported operation mode")
    if not math.isfinite(path_alpha) or not 0.0 < path_alpha <= 1.0:
        raise ValueError("path_alpha must be finite and in (0, 1]")
    if operation_mode == "manual_mapping":
        # This is the last, renderer-level mode boundary.  Manual mapping is
        # deliberately camera + recording + odometry-distance only.  Even if
        # a stale autonomous callback or a future caller accidentally passes
        # navigation UI data, none of it may reach the mapping image.
        segments = ()
        reference_segments = ()
        guidance = None
        observed_rotation_status = ""
        waypoint_status = ""
        final_waypoint_status = ""
        navigation_status = ""
        costmap_projection = None
        costmap_sync_hold_age_sec = None
        costmap_explanation = None
        costmap_minimap = None
        costmap_alert = None
        costmap_alert_history = None
        localization_warning = None
        robot_view_enabled = False
        robot_view_expanded = False
        mission_display = None
        navigation_failure_display = None
        stop_display = None
        operator_statuses = ()
        person_search_active = False
    terminal_failure = bool(
        navigation_status == 'NAVIGATION FAILED' and mission_display is not None
        and mission_display.finished and mission_display.failed
    )
    if terminal_failure:
        # Presentation only. The caller still evaluates/logs live safety data.
        # A frozen result is not a reversible warning and cannot be dismissed
        # by movement, a stale route, or a retained Costmap alert.
        state = 'NAVIGATION HOLD'
        segments = reference_segments = ()
        guidance = None
        waypoint_status = final_waypoint_status = observed_rotation_status = ''
        costmap_projection = costmap_explanation = costmap_minimap = None
        costmap_sync_hold_age_sec = None
        costmap_alert = costmap_alert_history = localization_warning = None
        robot_view_enabled = False
        operator_statuses = ()
        person_search_active = False
        navigation_failure_display = None
        route_completion_panel = True
    displayed_alert = costmap_alert
    displayed_alert_status = "LIVE"
    if (not compact_costmap_alert and displayed_alert is None
            and costmap_alert_history is not None):
        minimum_sec = (
            2.5 if costmap_alert_history.alert.kind in ("nearby", "lethal_path")
            else 2.0
        )
        if costmap_alert_history.age_sec <= minimum_sec:
            displayed_alert = costmap_alert_history.alert
            displayed_alert_status = costmap_alert_history.current_status
    failed = terminal_failure
    if navigation_status == "NAVIGATION FAILED" and not failed:
        navigation_status = ""
    complete = navigation_status == "ROUTE COMPLETE" or failed
    large_completion = bool(
        complete and route_completion_panel
        and displayed_alert is None and localization_warning is None
    )
    large_navigation_failure = bool(
        navigation_failure_display is not None and not complete
        and displayed_alert is None and localization_warning is None
    )
    hold_visible = costmap_sync_hold_age_sec is not None
    effective_costmap_alpha = (
        min(costmap_alpha * 0.46, 0.24)
        if hold_visible else costmap_alpha
    )
    frame = draw_costmap_overlay(
        image,
        costmap_projection,
        alpha=effective_costmap_alpha,
        radius_px=costmap_radius_px,
    )
    segment_list = list(segments)
    reference_list = list(reference_segments)
    reference_dashes = dashed_line_segments(
        reference_list, reference_dash_px, reference_gap_px
    )
    # Batch identical two-point OpenCV strokes.  Preserve the original
    # halo-before-dash order, AA, thickness, and *exact* projected endpoints.
    # No interpolation, extrapolation, re-timing, or geometry simplification.
    _draw_segment_batch(
        frame, reference_dashes, (18, 18, 18), reference_thickness + 3
    )
    _draw_segment_batch(
        frame, reference_dashes, reference_color_bgr, reference_thickness
    )
    if state == "ACTIVE":
        route_layer = frame.copy()
        _draw_segment_batch(route_layer, segment_list, color_bgr, thickness)
        for start, end in direction_arrow_segments(segment_list):
            cv2.arrowedLine(
                route_layer, start, end, color_bgr, thickness, cv2.LINE_AA,
                tipLength=0.4,
            )
        if path_alpha < 1.0:
            cv2.addWeighted(
                route_layer, path_alpha, frame, 1.0 - path_alpha, 0.0, frame
            )
        else:
            frame = route_layer
        if guidance is not None:
            _draw_direction_panel(frame, guidance, guidance_color_bgr)
    elif state == "PATH OUT OF VIEW" and guidance is not None:
        _draw_offscreen_guidance(frame, guidance, guidance_color_bgr)
    if state == "PATH OUT OF VIEW" and not segment_list:
        # This is a screen-space status, never fabricated floor geometry.
        _draw_bottom_badge(
            frame, "REAL PATH OUT OF VIEW", (210, 210, 210),
            align_right=True, offset_y=34,
        )
    if (
        observed_rotation_status in ('ROTATE LEFT', 'ROTATE RIGHT')
        and state in (
            'ACTIVE', 'PATH OUT OF VIEW', 'REPLANNING',
            'NAVIGATION HOLD',
        )
    ):
        # Independent observation of physical yaw, NOT a route proposal.
        # Remains visible while a genuine Goal switch temporarily hides /plan.
        _draw_direction_panel(
            frame,
            OffscreenGuidance(
                observed_rotation_status,
                70.0 if observed_rotation_status == 'ROTATE LEFT' else -70.0,
                0.0, 0.0,
            ),
            guidance_color_bgr,
        )
    if (final_waypoint_status and mission_display is None
            and state in ("ACTIVE", "PATH OUT OF VIEW")):
        _draw_bottom_badge(
            frame, final_waypoint_status, (230, 230, 230),
        )
    if (navigation_status and navigation_status != "PERSON SEARCH FAULT" and not failed
            and (not complete or (large_completion and mission_display is None)) and state in (
                "ACTIVE", "PATH OUT OF VIEW", "REPLANNING", "NAVIGATION HOLD",
            )):
        _draw_navigation_status(frame, navigation_status)
    if (travel_distance_status
            and (navigation_status == 'FINAL WP REACHED'
                 or (large_completion and not failed and mission_display is None))):
        # Accumulated robot/odom displacement; never a planned path distance.
        _draw_bottom_badge(
            frame, travel_distance_status, (200, 245, 225), offset_y=30,
        )
    if (state == "NAVIGATION HOLD"
            and navigation_status == "FINAL WP REACHED"):
        # Follower-confirmed final waypoint threshold only; not route success.
        cx, cy = frame.shape[1] // 2, frame.shape[0] // 2
        left, right = max(8, cx - 226), min(frame.shape[1] - 8, cx + 226)
        top, bottom = max(58, cy - 43), min(frame.shape[0] - 50, cy + 43)
        layer = frame.copy()
        cv2.rectangle(layer, (left, top), (right, bottom),
                      (40, 43, 57), -1)
        cv2.addWeighted(layer, 0.88, frame, 0.12, 0.0, frame)
        cv2.rectangle(frame, (left, top), (right, bottom),
                      (40, 184, 240), 2)
        cv2.putText(frame, "FINAL WAYPOINT REACHED",
                    (left + 24, top + 37), cv2.FONT_HERSHEY_SIMPLEX,
                    0.63, (70, 211, 252), 2, cv2.LINE_AA)
        cv2.putText(frame, "ROUTE / MAP SWITCH NOT CONFIRMED",
                    (left + 30, top + 63), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (226, 226, 226), 1, cv2.LINE_AA)
    if large_navigation_failure:
        # Suppress the duplicate only when the large warning is actually drawn.
        operator_statuses = tuple(
            item for item in operator_statuses if item != navigation_failure_display.reason
        )
    elif state == "NAVIGATION HOLD" and large_completion and mission_display is None:
        # Only an explicit, validated FINISHED state authorizes this panel.
        center_x = frame.shape[1] // 2
        center_y = frame.shape[0] // 2
        left = max(8, center_x - 229)
        right = min(frame.shape[1] - 8, center_x + 229)
        top = max(52, center_y - 72)
        bottom = min(frame.shape[0] - 38, center_y + 72)
        layer = frame.copy()
        cv2.rectangle(layer, (left, top), (right, bottom),
                      (16, 45, 24), -1)
        cv2.addWeighted(layer, 0.87, frame, 0.13, 0.0, frame)
        cv2.rectangle(frame, (left, top), (right, bottom),
                      (50, 240, 100), 2)
        cv2.putText(
            frame, "ROUTE COMPLETE", (left + 38, top + 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (100, 255, 130), 2,
            cv2.LINE_AA,
        )
        has_frozen_result = (
            mission_display is not None and mission_display.finished
            and not mission_display.failed
        )
        draw_localized_label(
            frame, (left + 18, top + 43, right - 18,
                    top + (76 if has_frozen_result else 86)),
            '走行終了', 'RUN FINISHED', (210, 255, 220), 26,
        )
        if travel_distance_status:
            draw_localized_label(
                frame, (left + 14, top + (78 if has_frozen_result else 91),
                        right - 14, top + 104 if has_frozen_result else bottom - 9),
                travel_distance_status_ja or travel_distance_status,
                travel_distance_status, (225, 250, 230), 19,
            )
        if has_frozen_result:
            elapsed = _elapsed(mission_display.elapsed_sec)
            draw_localized_label(
                frame, (left + 14, top + 106, right - 14, bottom - 9),
                f'走行時間：{elapsed}', f'TIME {elapsed}', (225, 250, 230), 19,
            )
    if (complete and not large_completion
            and (mission_display is None or frame.shape != (480, 640, 3))):
        # Fallback for non-640x480 callers without a frozen MissionDisplay.
        _draw_bottom_badge(frame, "NAVIGATION FAILED" if failed else "ROUTE COMPLETE",
                           (100, 100, 255) if failed else (200, 245, 225))
        _draw_bottom_badge(frame, travel_distance_status, (200, 245, 225),
                           offset_y=30)
    if state == "MAPPING READY":
        # Camera may start long before teleop/SLAM: no distance counted yet.
        _draw_bottom_badge(
            frame, "MAPPING READY | R: START MEASUREMENT",
            (180, 225, 250),
        )
    elif state == "MANUAL MAPPING":
        # Show OBSERVED odom distance on every rendered camera frame.
        _draw_bottom_badge(
            frame, "MEASURING | R: END MEASUREMENT", (180, 225, 250),
        )
        if travel_distance_status:
            draw_localized_label(
                frame,
                (12, max(1, frame.shape[0] - 85),
                 max(14, frame.shape[1] - 12),
                 max(2, frame.shape[0] - 42)),
                travel_distance_status_ja or travel_distance_status,
                travel_distance_status, (220, 245, 255), 23,
            )
    elif state == "MAPPING SESSION ENDED":
        center_x = frame.shape[1] // 2
        center_y = frame.shape[0] // 2
        left = max(8, center_x - 245)
        right = min(frame.shape[1] - 8, center_x + 245)
        top = max(52, center_y - 73)
        bottom = min(frame.shape[0] - 38, center_y + 73)
        layer = frame.copy()
        cv2.rectangle(layer, (left, top), (right, bottom), (24, 43, 62), -1)
        cv2.addWeighted(layer, 0.87, frame, 0.13, 0.0, frame)
        cv2.rectangle(frame, (left, top), (right, bottom),
                      (155, 220, 250), 2)
        cv2.putText(
            frame, "MAPPING SESSION ENDED", (left + 12, top + 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.67, (180, 235, 255),
            2, cv2.LINE_AA,
        )
        draw_localized_label(
            frame, (left + 15, top + 42, right - 15, top + 87),
            '地図作成の計測終了', 'MAPPING ENDED', (220, 245, 255), 22,
        )
        if travel_distance_status:
            draw_localized_label(
                frame, (left + 12, top + 92, right - 12, bottom - 10),
                travel_distance_status_ja or travel_distance_status,
                travel_distance_status, (220, 245, 255), 18,
            )
        _draw_bottom_badge(
            frame, "R: START NEW DISTANCE SESSION", (180, 225, 250)
        )
    if (not debug_overlay and not segment_list and not reference_list
            and state in (
                "REPLANNING", "NO PATH", "PATH STALE",
                "NAVIGATION HOLD", "TF UNAVAILABLE",
            ) and not navigation_status):
        _draw_bottom_badge(
            frame, "NO VERIFIED LIVE ROUTE", (195, 195, 195),
            align_right=True,
        )
    if debug_overlay:
        draw_costmap_explanation(frame, costmap_explanation)
    if robot_view_enabled:
        if robot_view_expanded:
            draw_robot_view_panel(
                frame, costmap_minimap, range_m=costmap_minimap_range_m,
                status=costmap_minimap_status,
            )
        draw_robot_view_tab(frame, robot_view_expanded)
    new_large_result = bool(large_navigation_failure or (
        state == 'NAVIGATION HOLD' and large_completion and mission_display is not None
    ))
    if new_large_result:
        _draw_result_card(frame, mission_display,
                          navigation_failure_display if large_navigation_failure else None)
    # Safety information is foreground; the review panel must not cover it.
    if compact_costmap_alert:
        draw_compact_costmap_alert(frame, displayed_alert)
    else:
        draw_costmap_alert(frame, displayed_alert, displayed_alert_status)
    # The independent recent-alert panel was intentionally retired.  The
    # history gate remains available to diagnostics; it is never presented as
    # a current alert.
    draw_localization_warning(frame, localization_warning)
    reserved = []
    if displayed_alert is not None and not compact_costmap_alert:
        reserved.append((10, 104, min(475, frame.shape[1] - 10), 203))
    if localization_warning is not None:
        reserved.append((10, 207, min(410, frame.shape[1] - 10), 280))
    if new_large_result:
        reserved.append(_result_rect(frame))
    elif large_completion or state.startswith("MAPPING"):
        reserved.append((80, 160, 560, 320))
    selected_status, status_rect = _OPERATOR_UI.draw_status(
        frame,
        operator_statuses,
        reserved=tuple(reserved),
        person_search=person_search_active,
    )
    if operator_status_drawn is not None and status_rect is not None:
        operator_status_drawn(selected_status)
    if not large_completion and not state.startswith("MAPPING"):
        _OPERATOR_UI.draw_mission(
            frame, mission_display, stop_display, reserved=tuple(reserved)
        )
    label_color = (0, 220, 0) if state == "ACTIVE" else (0, 180, 255)
    detail_lines = (
        textwrap.wrap(detail, width=68)[:2]
        if debug_overlay and detail else []
    )
    box_bottom = 42 + 24 * len(detail_lines)
    cv2.rectangle(
        frame, (8, 8), (max(8, frame.shape[1] - 8), box_bottom), (20, 20, 20), -1
    )
    if debug_overlay:
        cv2.putText(frame, state, (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, label_color, 2, cv2.LINE_AA)
    else:
        # Normal navigation stays in English. Japanese is reserved for
        # urgent Costmap and localization warning panels below.
        cv2.putText(
            frame, "KOKO NAVI", (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
            0.66, (235, 235, 235), 2, cv2.LINE_AA,
        )
        if state in ("CAMERA UNAVAILABLE", "INVALID CONFIG") and frame.shape[1] >= 500:
            cv2.putText(
                frame,
                "CAMERA ERROR" if state == "CAMERA UNAVAILABLE" else "CONFIG ERROR",
                (235, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, (30, 170, 255), 1, cv2.LINE_AA,
            )
    right_edge = frame.shape[1] - 18
    if display_mode_label and debug_overlay:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        mode_thickness = 1
        (mode_width, _), _ = cv2.getTextSize(
            display_mode_label, font, scale, mode_thickness
        )
        cv2.putText(
            frame,
            display_mode_label,
            (max(18, right_edge - mode_width), 34),
            font,
            scale,
            (210, 210, 210),
            mode_thickness,
            cv2.LINE_AA,
        )
        right_edge -= mode_width + 18
    if reference_list and debug_overlay:
        label = "REFERENCE"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.52
        label_thickness = 2
        (label_width, _), _ = cv2.getTextSize(
            label, font, scale, label_thickness
        )
        cv2.putText(
            frame,
            label,
            (max(18, right_edge - label_width), 34),
            font,
            scale,
            reference_color_bgr,
            label_thickness,
            cv2.LINE_AA,
        )
        right_edge -= label_width + 18
    if costmap_projection is not None and debug_overlay:
        if hold_visible:
            hold_age = max(0.0, float(costmap_sync_hold_age_sec))
            label = f"SYNC HOLD | LAST SYNC {hold_age:.2f} s"
        else:
            label = "LOCAL COSTMAP | LIVE SYNC"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.43
        label_thickness = 1
        (label_width, _), _ = cv2.getTextSize(
            label, font, scale, label_thickness
        )
        cv2.putText(
            frame,
            label,
            (max(18, right_edge - label_width), 34),
            font,
            scale,
            COSTMAP_HIGH_BGR,
            label_thickness,
            cv2.LINE_AA,
        )
    for index, line in enumerate(detail_lines):
        cv2.putText(frame, line, (18, 58 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (230, 230, 230), 1, cv2.LINE_AA)
    return frame
