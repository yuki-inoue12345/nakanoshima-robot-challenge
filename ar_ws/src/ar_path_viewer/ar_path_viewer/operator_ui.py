"""Cached, display-only operator UI for verified navigation observations.

This module deliberately has no ROS dependency and never infers control state.
Callers must supply immutable snapshots that have already passed the Viewer
safety gates.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Iterable

import cv2
import numpy as np

from .display_window import draw_localized_label


@dataclass(frozen=True)
class MissionDisplay:
    passed: int | None = None
    total: int | None = None
    next_number: int | None = None
    next_distance_m: float | None = None
    odom_distance_m: float | None = None
    odom_lower_bound: bool = False
    elapsed_sec: float | None = None
    finished: bool = False
    failed: bool = False
    failure_reason: str = ""
    reached: int | None = None
    reached_exact: bool = False


@dataclass(frozen=True)
class StopDisplay:
    elapsed_sec: float | None = None
    odom_distance_m: float | None = None
    odom_lower_bound: bool = False
    reason_japanese: str = "理由不明"


@dataclass(frozen=True)
class StatusDefinition:
    japanese: str
    english: str
    level: str
    priority: int


# Requested running statuses (normal localization intentionally silent).  Their presence here does not authorize
# display: the caller still has to provide a confirmed status key.
STATUSES = {
    "LOCALIZATION LOST": StatusDefinition("自己位置ロスト！", "LOCALIZATION LOST", "red", 99),
    "LOCALIZATION UNSTABLE": StatusDefinition("自己位置不安定！", "LOCALIZATION UNSTABLE", "red", 98),
    "ELEVATOR FAULT": StatusDefinition("エレベーター異常！", "ELEVATOR FAULT", "red", 97),
    "MAP SWITCH FAILED": StatusDefinition("マップ切替失敗！", "MAP SWITCH FAILED", "red", 96),
    "PLANNER FAILED": StatusDefinition("経路生成失敗", "PLANNER FAILED", "red", 95),
    "CONTROLLER FAILED": StatusDefinition("経路追従失敗", "CONTROLLER FAILED", "red", 94),
    "NAVIGATION FAILED": StatusDefinition("自律走行失敗", "NAVIGATION FAILED", "red", 93),
    "NO PATH": StatusDefinition("経路未取得", "NO PATH", "amber", 80),
    "PATH STALE": StatusDefinition("経路更新停止", "PATH STALE", "amber", 79),
    "TF UNAVAILABLE": StatusDefinition("座標情報取得不可", "TF UNAVAILABLE", "amber", 78),
    "INITIAL POSE WAIT": StatusDefinition("自己位置設定待ち", "INITIAL POSE WAIT", "amber", 77),
    "LOCALIZING": StatusDefinition("自己位置確認中", "LOCALIZING", "amber", 76),
    "WP SKIPPED": StatusDefinition("Waypointスキップ", "WAYPOINT SKIPPED", "amber", 75),
    "PERSON SEARCH": StatusDefinition("人物探索中", "PERSON SEARCH", "blue", 70),
    "CROSSWALK WAIT": StatusDefinition("横断歩道待機中", "CROSSWALK WAIT", "blue", 69),
    "ELEVATOR WAIT": StatusDefinition("エレベーター待ち", "ELEVATOR WAIT", "blue", 68),
    "ELEVATOR ACTIVE": StatusDefinition("エレベーター移動中", "ELEVATOR ACTIVE", "blue", 67),
    "MAP SWITCHING": StatusDefinition("マップ切り替え中", "MAP SWITCHING", "blue", 66),
    "REPLANNING": StatusDefinition("経路更新中", "REPLANNING", "blue", 65),
    "RECOVERY ACTIVE": StatusDefinition("走行復旧処理中", "RECOVERY ACTIVE", "blue", 64),
    "LOCALIZATION RECOVERED": StatusDefinition("自己位置復旧", "LOCALIZATION RECOVERED", "green", 51),
    "MAP SWITCH COMPLETE": StatusDefinition("マップ切替完了", "MAP SWITCH COMPLETE", "green", 48),
    "ELEVATOR COMPLETE": StatusDefinition("階移動完了", "ELEVATOR COMPLETE", "green", 47),
    "STOPPED": StatusDefinition("停止中（理由不明）", "STOPPED", "gray", 10),
}


# Secondary text restored from the agreed 2026-11-28 status banner.
STATUS_DETAILS = {
    "LOCALIZATION LOST": "現在位置を確認できません",
    "MAP SWITCH FAILED": "地図・自己位置を確認",
    "ELEVATOR FAULT": "移動状態を確認してください",
    "LOCALIZATION UNSTABLE": "位置推定の信頼性が低下",
    "TF UNAVAILABLE": "位置・向きを確認できません",
    "PLANNER FAILED": "経路生成の失敗を確認",
    "CONTROLLER FAILED": "経路追従処理の失敗を確認",
    "NAVIGATION FAILED": "自律走行の失敗を確認",
    "WP SKIPPED": "未到達の地点を飛ばして続行",
    "RECOVERY ACTIVE": "Nav2の待機・後退動作を確認",
    "MAP SWITCHING": "新しい地図への切替待ち",
    "ELEVATOR WAIT": "到着・開扉を待っています",
    "ELEVATOR ACTIVE": "階移動処理を実行中",
    "PERSON SEARCH": "探索処理を実行中",
    "CROSSWALK WAIT": "横断歩道で待機しています",
    "LOCALIZING": "位置推定の安定を待機",
    "INITIAL POSE WAIT": "RVizで初期位置を確認",
    "PATH STALE": "新しい経路が届いていません",
    "NO PATH": "有効な経路を確認できません",
    "REPLANNING": "新しい走行経路を待機",
    "LOCALIZATION RECOVERED": "位置推定が安定しました",
    "MAP SWITCH COMPLETE": "移動先の地図を確認",
    "ELEVATOR COMPLETE": "移動先での走行準備",
    "STOPPED": "停止理由を確認できません",
}

COLORS = {
    "red": ((40, 40, 250), (14, 14, 68)),
    "amber": ((20, 190, 245), (12, 40, 55)),
    "blue": ((255, 175, 65), (64, 34, 15)),
    "green": ((90, 220, 110), (25, 50, 18)),
    "gray": ((205, 205, 205), (38, 38, 38)),
}

MISSION_RECT = (8, 400, 338, 478)
STOP_RECT = (8, 349, 338, 397)
STATUS_LARGE_RECT = (10, 104, 400, 190)
STATUS_COMPACT_RECT = (10, 50, 400, 98)


def _finite_nonnegative(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0.0


def _distance(value, lower_bound=False) -> str:
    if not _finite_nonnegative(value):
        return "-- m"
    return (">= " if lower_bound else "") + f"{float(value):.2f} m"


def _elapsed(value) -> str:
    if not _finite_nonnegative(value):
        return "--:--"
    seconds = int(value)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def select_status(confirmed: Iterable[str]) -> str | None:
    candidates = [key for key in confirmed if key in STATUSES]
    # A confirmed skip or running recovery explains why a Path may be absent.
    # Do not hide TF/localization, map/elevator faults, or real danger panels.
    if 'WP SKIPPED' in candidates or 'RECOVERY ACTIVE' in candidates:
        candidates = [key for key in candidates if key not in ('NO PATH', 'PATH STALE')]
    return max(candidates, key=lambda key: (STATUSES[key].priority, key), default=None)


class StopMotionGate:
    """Fresh measured odometry gate; rotation is explicitly not stopped."""

    def __init__(self, hold_sec=0.5, stale_sec=0.35, linear_mps=0.025, angular_rps=0.08, clock=time.monotonic):
        self.hold_sec = float(hold_sec)
        self.stale_sec = float(stale_sec)
        self.linear_mps = float(linear_mps)
        self.angular_rps = float(angular_rps)
        self.clock = clock
        self._candidate_since = None
        self._last_update = None
        self._last_source_stamp = None
        self._stopped_since = None

    def update(self, linear_x, angular_z, now=None, *, source_stamp=None) -> bool:
        now = self.clock() if now is None else float(now)
        try:
            linear_x, angular_z = float(linear_x), float(angular_z)
        except (TypeError, ValueError):
            self.clear()
            return False
        if not math.isfinite(linear_x) or not math.isfinite(angular_z):
            self.clear()
            return False
        if not math.isfinite(now):
            self.clear()
            return False
        # Detect gaps in the input itself, even if no render callback polled
        # is_stopped() while odometry was missing.
        if self._last_update is not None and not (
            0.0 <= now - self._last_update <= self.stale_sec
        ):
            self.clear()
        if source_stamp is not None:
            try:
                source_stamp = float(source_stamp)
            except (TypeError, ValueError):
                self.clear()
                return False
            if not math.isfinite(source_stamp) or source_stamp <= 0.0:
                self.clear()
                return False
            previous = self._last_source_stamp
            if previous is not None:
                gap = source_stamp - previous
                if gap <= 0.0:
                    # Repeated/out-of-order samples do not prove a stop.
                    self.clear()
                    return False
                if gap > self.stale_sec:
                    self.clear()
            self._last_source_stamp = source_stamp
        self._last_update = now
        stationary = abs(linear_x) <= self.linear_mps and abs(angular_z) <= self.angular_rps
        if not stationary:
            self._candidate_since = None
            self._stopped_since = None
            return False
        if self._candidate_since is None:
            self._candidate_since = now
        if now - self._candidate_since >= self.hold_sec and self._stopped_since is None:
            self._stopped_since = self._candidate_since
        return self.is_stopped(now)

    def is_stopped(self, now=None) -> bool:
        now = self.clock() if now is None else float(now)
        if self._last_update is None or not (
            0.0 <= now - self._last_update <= self.stale_sec
        ):
            # A later odometry sample starts a new episode.  Do not carry a
            # pre-dropout stop onset or elapsed time across missing evidence.
            self.clear()
            return False
        return self._stopped_since is not None

    def elapsed(self, now=None) -> float | None:
        now = self.clock() if now is None else float(now)
        return now - self._stopped_since if self.is_stopped(now) else None

    @property
    def candidate_since(self) -> float | None:
        """Expose the measured stop episode onset for snapshot pairing."""
        return self._candidate_since

    def clear(self) -> None:
        self._candidate_since = self._last_update = self._stopped_since = None
        self._last_source_stamp = None


class ReplanningDisplayGate:
    """Show only a sustained replan; short normal updates remain silent."""

    def __init__(self, hold_sec=1.0, clock=time.monotonic):
        self.hold_sec = float(hold_sec)
        self.clock = clock
        self._since = None

    def update(self, replanning: bool, now=None) -> bool:
        now = self.clock() if now is None else float(now)
        if not replanning:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= self.hold_sec


class LocalizationStatusGate:
    """Bounded stable-state notices timed from their first output frame."""

    def __init__(self, initial_sec=2.0, recovered_sec=3.0, clock=time.monotonic):
        self.initial_sec = float(initial_sec)
        self.recovered_sec = float(recovered_sec)
        self.clock = clock
        self._ever_stable = False
        self._was_stable = False
        self._notice = None
        self._pending_since = None
        self._drawn_since = None
        self._duration = 0.0

    def reset_for_map(self):
        """A normal map boundary is not a localization fault/recovery pair."""
        self._ever_stable = self._was_stable = False
        self._notice = self._pending_since = self._drawn_since = None

    def update(self, stable: bool, now=None) -> str | None:
        now = self.clock() if now is None else float(now)
        stable = bool(stable)
        if not stable:
            self._notice = None
            self._pending_since = None
            self._drawn_since = None
        elif not self._was_stable:
            self._notice = "LOCALIZATION RECOVERED" if self._ever_stable else None
            self._duration = self.recovered_sec
            self._pending_since = now
            self._drawn_since = None
            self._ever_stable = True
        self._was_stable = stable
        if self._notice is not None:
            # Match handoff notices: do not surface an old transition after
            # an extended higher-priority banner or missing output.
            if self._drawn_since is None:
                expired = now - self._pending_since >= 8.0
            else:
                expired = now - self._drawn_since >= self._duration
            if expired:
                self._notice = None
        return self._notice

    def mark_drawn(self, key, now=None):
        """Start once, only when this notice was selected in an output frame."""
        now = self.clock() if now is None else float(now)
        if (key is not None and key == self._notice
                and self._was_stable and self._drawn_since is None
                and 0.0 <= now - self._pending_since < 8.0):
            self._drawn_since = now


class OperatorUiRenderer:
    """Caches all fixed Japanese glyphs; dynamic cards refresh by value."""

    def __init__(self):
        self._mission_key = self._mission_card = None
        self._stop_key = self._stop_card = None
        self._status_cards = {}
        self._person_cards = {}
        for key, status in STATUSES.items():
            self._status_cards[(key, False)] = self._status_card(status, False, STATUS_DETAILS[key])
            self._status_cards[(key, True)] = self._status_card(status, True, STATUS_DETAILS[key])
        self._person_cards[False] = self._person_card(False)
        self._person_cards[True] = self._person_card(True)

    @staticmethod
    def _status_card(status, compact, detail):
        width, height = 390, (48 if compact else 86)
        accent, background = COLORS[status.level]
        card = np.full((height, width, 3), background, np.uint8)
        cv2.rectangle(card, (1, 1), (width - 2, height - 2), accent, 2, cv2.LINE_AA)
        cv2.rectangle(card, (1, 1), (5, height - 2), accent, -1)
        cx, cy = (27, 21) if compact else (35, 32)
        if status.level in ("red", "amber"):
            rr = 11 if compact else 18
            points = np.array(
                [[cx, cy - rr], [cx - rr, cy + rr], [cx + rr, cy + rr]],
                np.int32,
            )
            cv2.fillConvexPoly(card, points, accent, cv2.LINE_AA)
            cv2.line(card, (cx, cy - rr // 3), (cx, cy + rr // 4),
                     background, 3, cv2.LINE_AA)
            cv2.circle(card, (cx, cy + rr // 2), 1, background, -1)
        else:
            rr = 10 if compact else 16
            cv2.circle(card, (cx, cy), rr, accent, 2, cv2.LINE_AA)
            cv2.putText(card, "+" if status.level == "green" else "i",
                        (cx - 4, cy + 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, accent, 2, cv2.LINE_AA)
        x = 49 if compact else 65
        draw_localized_label(
            card, (x, 4, width - 9, 29 if compact else 43),
            status.japanese, status.english, accent, 22 if compact else 31,
        )
        if not compact:
            draw_localized_label(
                card, (x, 44, width - 9, 65), detail,
                "CHECK STATUS", (235, 235, 235), 16,
            )
        draw_localized_label(
            card, (x, 29 if compact else 66, width - 9, height - 4),
            status.english, status.english, (205, 205, 205),
            11 if compact else 12,
        )
        return card

    @staticmethod
    def _person_card(compact):
        width, height = 390, (48 if compact else 86)
        accent, background = COLORS["blue"]
        card = np.full((height, width, 3), background, np.uint8)
        cv2.rectangle(card, (1, 1), (width - 2, height - 2), accent, 2, cv2.LINE_AA)
        cv2.circle(card, (30, 22 if compact else 32), 10 if compact else 15, accent, 2, cv2.LINE_AA)
        cv2.line(card, (37, 29 if compact else 39), (47, 39 if compact else 49), accent, 3, cv2.LINE_AA)
        draw_localized_label(card, (54, 3, width - 8, 32 if compact else 51), "人物探索中", "PERSON SEARCH", accent, 22 if compact else 34)
        if not compact:
            cv2.putText(card, "PERSON SEARCH IN PROGRESS", (56, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1, cv2.LINE_AA)
        return card

    @staticmethod
    def _card(rect, accent):
        x1, y1, x2, y2 = rect
        card = np.full((y2 - y1, x2 - x1, 3), 20, np.uint8)
        cv2.rectangle(card, (0, 0), (card.shape[1] - 1, card.shape[0] - 1), (100, 100, 100), 1)
        card[1:-1, 1:4] = accent
        return card

    @staticmethod
    def _put(card, text, x, y, color=(235, 235, 235), scale=0.42, max_width=306):
        text = str(text)
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        if width > max_width:
            scale *= max_width / max(width, 1)
        cv2.putText(card, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, max(0.27, scale), color, 1, cv2.LINE_AA)

    def draw_mission(self, frame, mission: MissionDisplay | None, stop: StopDisplay | None = None, reserved=()) -> tuple[bool, bool]:
        if frame.shape != (480, 640, 3):
            return False, False
        mission_drawn = False
        if mission is not None and not any(
            _overlap(MISSION_RECT, item) for item in reserved
        ):
            valid = type(mission.passed) is int and type(mission.total) is int and 0 <= mission.passed <= mission.total and mission.total > 0
            progress = f"{mission.passed} / {mission.total} WP" if valid else "-- / -- WP"
            percent = int(100 * mission.passed / mission.total) if valid else None
            heading = "MISSION"
            shown_percent = "--%" if percent is None else f"{percent}%"
            next_text = f"NEXT WP #{mission.next_number}" if type(mission.next_number) is int else "NEXT WP --"
            if mission.failed:
                next_text = "NAVIGATION FAILED" + (f" WP #{mission.next_number}" if type(mission.next_number) is int else "")
            elif mission.finished:
                next_text = "ROUTE COMPLETE"
                if (valid and type(mission.reached) is int
                        and 0 <= mission.reached <= mission.total):
                    heading = "WP REACHED" if mission.reached_exact else "到達確認済み"
                    next_text += " | PROGRESS " + shown_percent
                    progress = f"{mission.reached} / {mission.total} WP"
                    percent = 100 * mission.reached // mission.total
                    shown_percent = f"{percent}%"
            accent = COLORS["red" if mission.failed else "green"][0]
            key = (heading, progress, shown_percent, next_text, mission.failed, _distance(mission.next_distance_m), _distance(mission.odom_distance_m, mission.odom_lower_bound), _elapsed(mission.elapsed_sec))
            if key != self._mission_key:
                card = self._card(MISSION_RECT, accent)
                if heading == "到達確認済み":
                    draw_localized_label(card, (9, 3, 88, 19), heading,
                                         "CONFIRMED WP", (180, 180, 180), 12)
                else:
                    self._put(card, heading, 10, 15, (180, 180, 180), 0.37)
                self._put(card, progress, 91, 16, max_width=150, scale=0.47)
                self._put(card, shown_percent, 267, 16, accent, 0.43, 50)
                cv2.rectangle(card, (10, 22), (319, 26), (65, 65, 65), -1)
                if percent:
                    cv2.rectangle(card, (10, 22), (10 + int(309 * percent / 100), 26), accent, -1)
                next_line = (next_text if mission.finished or mission.failed else
                             next_text + "  |  PLAN LEFT " + _distance(mission.next_distance_m))
                self._put(card, next_line, 10, 47, scale=0.49)
                self._put(card, "ODOM " + _distance(mission.odom_distance_m, mission.odom_lower_bound), 10, 68, scale=0.38, max_width=190)
                self._put(card, "TIME " + _elapsed(mission.elapsed_sec), 208, 68, scale=0.38, max_width=112)
                self._mission_key, self._mission_card = key, card
            x1, y1, x2, y2 = MISSION_RECT
            frame[y1:y2, x1:x2] = self._mission_card
            mission_drawn = True
        if stop is None or any(_overlap(STOP_RECT, r) for r in reserved):
            return mission_drawn, False
        stop_key = (_elapsed(stop.elapsed_sec), _distance(stop.odom_distance_m, stop.odom_lower_bound), stop.reason_japanese)
        if stop_key != self._stop_key:
            card = self._card(STOP_RECT, COLORS["amber"][0])
            self._put(card, "STOPPED", 10, 18, COLORS["amber"][0], 0.52)
            self._put(card, _elapsed(stop.elapsed_sec), 226, 18, scale=0.45, max_width=90)
            self._put(card, "AT " + _distance(stop.odom_distance_m, stop.odom_lower_bound), 10, 38, scale=0.39, max_width=152)
            draw_localized_label(card, (165, 20, 324, 46), stop.reason_japanese, "REASON UNKNOWN", (195, 195, 195), 14)
            self._stop_key, self._stop_card = stop_key, card
        x1, y1, x2, y2 = STOP_RECT
        frame[y1:y2, x1:x2] = self._stop_card
        return mission_drawn, True

    def draw_status(self, frame, confirmed=(), reserved=(), person_search=False):
        key = select_status(confirmed)
        # Search is an operational blue notice, never a reason to hide a
        # confirmed red fault. Other notices may yield to the dedicated
        # search banner, preserving the established compact UI behavior.
        person_search_visible = bool(
            person_search
            and (
                key is None
                or STATUSES[key].level != 'red'
            )
        )
        if person_search_visible:
            key = None
        for rect, compact in ((STATUS_LARGE_RECT, False), (STATUS_COMPACT_RECT, True)):
            if any(_overlap(rect, item) for item in reserved):
                continue
            card = self._person_cards[compact] if person_search_visible else (self._status_cards.get((key, compact)) if key else None)
            if card is None:
                return key, None
            x1, y1, x2, y2 = rect
            frame[y1:y2, x1:x2] = card
            return ("PERSON SEARCH" if person_search_visible else key), rect
        return ("PERSON SEARCH" if person_search_visible else key), None
