"""Neutral, evidence-bound alerts from an exact-time Costmap and real Path."""

from dataclasses import dataclass
import math
import time

import numpy as np


@dataclass(frozen=True)
class CostmapAlertSettings:
    path_corridor_width_m: float = 0.35
    nearby_lethal_distance_m: float = 0.60
    robot_half_length_m: float = 0.30
    robot_half_width_m: float = 0.29
    confirm_sec: float = 0.25
    release_sec: float = 0.40
    # Defaults retain old library/API behavior; the review Viewer passes
    # narrower, more selective thresholds without changing robot control.
    forward_max_m: float = 2.0
    forward_half_width_m: float | None = None
    forward_min_cost: int = 0
    forward_min_cells: int = 1

    def validate(self) -> None:
        values = (
            self.path_corridor_width_m,
            self.nearby_lethal_distance_m,
            self.robot_half_length_m,
            self.robot_half_width_m,
            self.confirm_sec,
            self.release_sec,
            self.forward_max_m,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("costmap alert settings must be finite")
        if self.path_corridor_width_m <= 0.0:
            raise ValueError("costmap alert corridor must be positive")
        if self.nearby_lethal_distance_m <= 0.0:
            raise ValueError("costmap nearby distance must be positive")
        if self.robot_half_length_m <= 0.0 or self.robot_half_width_m <= 0.0:
            raise ValueError("costmap alert footprint must be positive")
        if self.confirm_sec < 0.0 or self.release_sec < 0.0:
            raise ValueError("costmap alert hysteresis must be non-negative")
        if self.forward_max_m <= 0.0:
            raise ValueError("forward Costmap distance must be positive")
        if self.forward_half_width_m is not None and (
            not math.isfinite(self.forward_half_width_m)
            or self.forward_half_width_m <= 0.0
        ):
            raise ValueError("forward Costmap width must be positive")
        if (not isinstance(self.forward_min_cells, int)
            or isinstance(self.forward_min_cells, bool)
            or self.forward_min_cells < 1):
            raise ValueError("forward Costmap cell count must be positive")
        if (not isinstance(self.forward_min_cost, int)
            or isinstance(self.forward_min_cost, bool)
            or not 0 <= self.forward_min_cost <= 100):
            raise ValueError("forward Costmap minimum cost must be in 0..100")


@dataclass(frozen=True)
class CostmapAlert:
    label: str
    kind: str
    detail: str


@dataclass(frozen=True)
class PreparedCostmapEvidence:
    """One validated robot-frame Costmap view shared within a render tick.

    The Viewer evaluates proximity, forward, and Path evidence in sequence.
    Keeping this immutable view avoids scanning the same 65k-point geometry
    for finiteness three times without retaining anything across image/TF
    timestamps.
    """

    points: np.ndarray
    values: np.ndarray
    x: np.ndarray
    y: np.ndarray


def _minimum_polyline_corridor_distance(
    points_xy: np.ndarray,
    path_xy: np.ndarray,
    corridor_m: float,
) -> float:
    """Return the exact minimum when it lies inside ``corridor_m``.

    Alert evaluation only needs a distance when a Costmap cell is inside the
    configured corridor.  The old implementation materialized a
    ``512 x path_segments x 2`` tensor for every point chunk, including pairs
    whose axis-aligned bounds proved they could not be close.  Long reference
    paths could consequently allocate tens of MiB and stall a camera tick.

    A corridor-sized spatial index limits exact point-to-segment calculations
    to bins intersecting each segment's expanded bounds.  Every pair whose
    Euclidean distance is at most the corridor is necessarily in those bounds,
    so alert/no-alert and the reported in-corridor minimum remain exact.  If no
    such pair exists, infinity is sufficient and avoids computing irrelevant
    far-away distances.
    """
    points = np.asarray(points_xy, dtype=np.float64)
    path = np.asarray(path_xy, dtype=np.float64)
    corridor = float(corridor_m)
    if (
        points.ndim != 2 or points.shape[1] != 2
        or path.ndim != 2 or path.shape[1] != 2
        or len(points) == 0 or len(path) < 2
        or not math.isfinite(corridor) or corridor <= 0.0
    ):
        return math.inf

    inverse_cell = 1.0 / corridor
    coordinates = np.floor(points * inverse_cell).astype(np.int64)
    order = np.lexsort((coordinates[:, 1], coordinates[:, 0]))
    sorted_coordinates = coordinates[order]
    starts = np.flatnonzero(np.r_[
        True,
        np.any(sorted_coordinates[1:] != sorted_coordinates[:-1], axis=1),
    ])
    ends = np.r_[starts[1:], len(order)]
    bins = {
        (int(sorted_coordinates[start, 0]), int(sorted_coordinates[start, 1])):
        order[start:end]
        for start, end in zip(starts, ends)
    }

    first = path[:-1]
    vectors = path[1:] - path[:-1]
    denominator = np.einsum("ij,ij->i", vectors, vectors)
    corridor_squared = corridor * corridor
    best_squared = corridor_squared
    found = False
    for segment_index, (origin, vector) in enumerate(zip(first, vectors)):
        endpoint = origin + vector
        lower = np.floor(
            (np.minimum(origin, endpoint) - corridor) * inverse_cell
        ).astype(np.int64)
        upper = np.floor(
            (np.maximum(origin, endpoint) + corridor) * inverse_cell
        ).astype(np.int64)
        # A malformed/very long segment must not cause an unbounded Python bin
        # walk.  Falling back to all already-bounded candidate points preserves
        # exactness and is cheaper for that case.
        bin_count = int(
            (upper[0] - lower[0] + 1) * (upper[1] - lower[1] + 1)
        )
        groups = []
        if bin_count <= max(64, len(bins) * 2):
            groups = [
                bins[key]
                for x_bin in range(int(lower[0]), int(upper[0]) + 1)
                for y_bin in range(int(lower[1]), int(upper[1]) + 1)
                if (key := (x_bin, y_bin)) in bins
            ]
        indices = (
            np.arange(len(points), dtype=np.int64)
            if not groups and bin_count > max(64, len(bins) * 2)
            else (
                groups[0] if len(groups) == 1
                else np.concatenate(groups) if groups
                else np.empty((0,), dtype=np.int64)
            )
        )
        if len(indices) == 0:
            continue
        delta = points[indices] - origin
        if denominator[segment_index] > 1e-12:
            fraction = np.clip(
                (delta @ vector) / denominator[segment_index], 0.0, 1.0
            )
            delta = delta - fraction[:, None] * vector
        distance_squared = np.einsum("ij,ij->i", delta, delta)
        minimum_squared = float(np.min(distance_squared))
        if minimum_squared <= best_squared:
            best_squared = minimum_squared
            found = True
            if minimum_squared == 0.0:
                return 0.0
    return math.sqrt(best_squared) if found else math.inf


def _corridor_candidates(
    points_xy: np.ndarray, path_xy: np.ndarray, corridor_m: float
) -> np.ndarray:
    """Discard only points mathematically unable to reach the corridor."""
    lower = np.min(path_xy, axis=0) - float(corridor_m)
    upper = np.max(path_xy, axis=0) + float(corridor_m)
    selected = np.all((points_xy >= lower) & (points_xy <= upper), axis=1)
    return points_xy[selected]


def evaluate_costmap_alert(
    points_in_base: np.ndarray,
    costs: np.ndarray,
    path_points_base: np.ndarray,
    *,
    high_cost_min: int,
    lethal_cost_min: int,
    settings: CostmapAlertSettings = CostmapAlertSettings(),
) -> tuple[CostmapAlert | None, str]:
    """Return the strongest observation supported by synchronized inputs."""
    prepared, prepared_reason = prepare_costmap_alert_inputs(
        points_in_base, costs
    )
    if prepared is None:
        return None, prepared_reason
    nearby, nearby_reason = evaluate_robot_proximity_alert(
        points_in_base,
        costs,
        lethal_cost_min=lethal_cost_min,
        settings=settings,
        prepared=prepared,
    )
    if nearby is not None:
        return nearby, nearby_reason
    path_alert, path_reason = evaluate_path_cost_alert(
        points_in_base,
        costs,
        path_points_base,
        high_cost_min=high_cost_min,
        lethal_cost_min=lethal_cost_min,
        settings=settings,
        prepared=prepared,
    )
    return path_alert, path_reason


def _validated_costmap_arrays(
    points_in_base: np.ndarray, costs: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    points = np.asarray(points_in_base, dtype=np.float64)
    values = np.asarray(costs, dtype=np.int16)
    if points.ndim != 2 or points.shape[1] != 3 or values.shape != (len(points),):
        return None, None, "invalid_costmap_geometry"
    if not np.isfinite(points).all():
        return None, None, "nonfinite_geometry"
    return points, values, "valid"


def prepare_costmap_alert_inputs(
    points_in_base: np.ndarray, costs: np.ndarray
) -> tuple[PreparedCostmapEvidence | None, str]:
    """Validate once for all Costmap alert checks in the current frame."""
    points, values, reason = _validated_costmap_arrays(points_in_base, costs)
    if points is None or values is None:
        return None, reason
    return PreparedCostmapEvidence(
        points=points,
        values=values,
        x=points[:, 0],
        y=points[:, 1],
    ), "valid"


def evaluate_robot_proximity_alert(
    points_in_base: np.ndarray,
    costs: np.ndarray,
    *,
    lethal_cost_min: int,
    settings: CostmapAlertSettings = CostmapAlertSettings(),
    prepared: PreparedCostmapEvidence | None = None,
) -> tuple[CostmapAlert | None, str]:
    """Evaluate exact-time lethal cells near the footprint without a Path.

    This answers only whether the synchronized Local Costmap contains a
    lethal-cost cell close to the robot.  It does not claim that the cell is a
    person, that a collision will occur, or why Nav2 chose a route.
    """
    settings.validate()
    if prepared is None:
        prepared, reason = prepare_costmap_alert_inputs(points_in_base, costs)
        if prepared is None:
            return None, reason
    points, values = prepared.points, prepared.values
    # An obstacle beside a corridor is not an obstacle in the robot's
    # *forward swept corridor*. Preserve footprint overlap and a narrow
    # forward margin, but reject lethal cells on distant lateral walls.
    # This is only a visual notice: never modify Nav2's real costmap.
    half_width = (
        settings.robot_half_width_m + 0.25
        if settings.forward_half_width_m is None
        else max(settings.robot_half_width_m, settings.forward_half_width_m)
    )
    x, y = prepared.x, prepared.y
    relevant = (
        (x >= 0.0)
        & (np.abs(y) <= half_width)
    )
    lethal = relevant & (values >= lethal_cost_min)
    if np.any(lethal):
        lethal_xy = points[lethal, :2]
        # Distance to the configured rectangular footprint, not merely to the
        # robot origin.  Zero means the lethal cell intersects the footprint.
        delta_x = np.maximum(
            np.abs(lethal_xy[:, 0]) - settings.robot_half_length_m, 0.0
        )
        delta_y = np.maximum(
            np.abs(lethal_xy[:, 1]) - settings.robot_half_width_m, 0.0
        )
        robot_distance = np.hypot(delta_x, delta_y)
        minimum = float(np.min(robot_distance))
        if minimum <= settings.nearby_lethal_distance_m:
            # Retain the exact offending Costmap cell for forensic review.
            # x is forward, y is robot-left; cost is from the same cell.
            closest = lethal_xy[int(np.argmin(robot_distance))]
            cost = int(values[lethal][int(np.argmin(robot_distance))])
            return CostmapAlert(
                "COSTMAP ALERT: NEARBY", "nearby",
                f"nearest_lethal_m={minimum:.3f} "
                f"cell_x_m={closest[0]:.3f} "
                f"cell_y_m={closest[1]:.3f} cost={cost}",
            ), "lethal_cost_near_robot"
    return None, "no_lethal_cost_near_robot"


def evaluate_forward_cost_alert(
    points_in_base: np.ndarray,
    costs: np.ndarray,
    *,
    high_cost_min: int,
    lethal_cost_min: int,
    settings: CostmapAlertSettings = CostmapAlertSettings(),
    prepared: PreparedCostmapEvidence | None = None,
) -> tuple[CostmapAlert | None, str]:
    """Amber-only notice for a fresh Costmap cell in the forward corridor.

    This is neither camera person detection nor a collision prediction.
    The caller MUST enforce exact-time TF, AMCL and Costmap freshness. The
    front region deliberately excludes the near-footprint red danger band
    and side-wall cells to avoid calling all nearby inflation a hazard.
    """
    settings.validate()
    if prepared is None:
        prepared, reason = prepare_costmap_alert_inputs(points_in_base, costs)
        if prepared is None:
            return None, reason
    points, values = prepared.points, prepared.values
    x, y = prepared.x, prepared.y
    start = settings.robot_half_length_m + settings.nearby_lethal_distance_m
    half_width = (
        settings.robot_half_width_m + 0.25
        if settings.forward_half_width_m is None
        else settings.forward_half_width_m
    )
    within = (
        (x >= start) & (x <= settings.forward_max_m)
        & (np.abs(y) <= half_width)
        & (values >= max(high_cost_min, settings.forward_min_cost))
    )
    # One isolated high-inflation cell must not create a large caution banner.
    if np.count_nonzero(within) < settings.forward_min_cells:
        return None, "no_forward_costmap_evidence"
    distances = x[within]
    classes = values[within]
    index = int(np.argmin(distances))
    classification = "lethal" if classes[index] >= lethal_cost_min else "high"
    return CostmapAlert(
        "FORWARD COSTMAP CAUTION", "forward",
        f"forward_cost_m={distances[index]:.3f} class={classification}",
    ), "costmap_cost_in_forward_corridor"


def evaluate_path_cost_alert(
    points_in_base: np.ndarray,
    costs: np.ndarray,
    path_points_base: np.ndarray,
    *,
    high_cost_min: int,
    lethal_cost_min: int,
    settings: CostmapAlertSettings = CostmapAlertSettings(),
    prepared: PreparedCostmapEvidence | None = None,
) -> tuple[CostmapAlert | None, str]:
    """Evaluate cost near one strictly synchronized real Path."""
    settings.validate()
    if prepared is None:
        prepared, reason = prepare_costmap_alert_inputs(points_in_base, costs)
        if prepared is None:
            return None, reason
    points, values = prepared.points, prepared.values
    path = np.asarray(path_points_base, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
        return None, "real_path_unavailable"
    if not np.isfinite(path).all():
        return None, "nonfinite_geometry"
    relevant = points[:, 0] >= 0.0
    lethal = relevant & (values >= lethal_cost_min)
    high = relevant & (values >= high_cost_min) & (values < lethal_cost_min)
    if np.any(lethal):
        candidates = _corridor_candidates(
            points[lethal, :2], path[:, :2], settings.path_corridor_width_m
        )
        if len(candidates):
            minimum = _minimum_polyline_corridor_distance(
                candidates, path[:, :2], settings.path_corridor_width_m
            )
            if minimum <= settings.path_corridor_width_m:
                return CostmapAlert(
                    "LETHAL COST NEAR PATH", "lethal_path",
                    f"path_distance_m={minimum:.3f}",
                ), "lethal_cost_near_path"
    if np.any(high):
        candidates = _corridor_candidates(
            points[high, :2], path[:, :2], settings.path_corridor_width_m
        )
        if len(candidates):
            minimum = _minimum_polyline_corridor_distance(
                candidates, path[:, :2], settings.path_corridor_width_m
            )
            if minimum <= settings.path_corridor_width_m:
                return CostmapAlert(
                    "HIGH COST NEAR PATH", "high_path",
                    f"path_distance_m={minimum:.3f}",
                ), "high_cost_near_path"
    return None, "no_cost_near_path"


class CostmapAlertGate:
    """Debounce changing alerts; invalid input clears immediately."""

    def __init__(
        self,
        confirm_sec: float,
        release_sec: float = 0.0,
        clock=time.monotonic,
        confirm_by_kind: dict[str, float] | None = None,
    ) -> None:
        self.confirm_sec = float(confirm_sec)
        self.confirm_by_kind = dict(confirm_by_kind or {})
        if any(
            not isinstance(kind, str) or not kind
            or not math.isfinite(float(delay)) or float(delay) < 0.0
            for kind, delay in self.confirm_by_kind.items()
        ):
            raise ValueError("invalid per-kind alert confirmation")
        self.release_sec = float(release_sec)
        if (
            not math.isfinite(self.confirm_sec)
            or not math.isfinite(self.release_sec)
            or self.confirm_sec < 0.0
            or self.release_sec < 0.0
        ):
            raise ValueError("alert hysteresis must be finite and non-negative")
        self.clock = clock
        self._candidate: CostmapAlert | None = None
        self._since = 0.0
        self._last_seen = 0.0
        self._visible = False

    def clear(self) -> None:
        self._candidate = None
        self._since = 0.0
        self._last_seen = 0.0
        self._visible = False

    def suspend(self, max_gap_sec: float = 0.40) -> None:
        """Hide an unverified current alert, keeping only a short
        pending confirmation. Call only on recoverable time-sync gaps.
        A new, valid Costmap must confirm before anything is shown.
        """
        age = self.clock() - self._last_seen
        if (self._candidate is None or not math.isfinite(age)
                or age < 0.0 or age > max_gap_sec):
            self.clear()
        else:
            self._visible = False

    def update(self, alert: CostmapAlert | None) -> CostmapAlert | None:
        if alert is None:
            if (
                self._candidate is not None
                and self._visible
                and self.release_sec > 0.0
                and self.clock() - self._last_seen <= self.release_sec
            ):
                return self._candidate
            self.clear()
            return None
        now = self.clock()
        if self._candidate is None or self._candidate.label != alert.label:
            self._candidate = alert
            self._since = now
            self._visible = False
        else:
            self._candidate = alert
        self._last_seen = now
        required = float(self.confirm_by_kind.get(alert.kind, self.confirm_sec))
        if now - self._since + 1e-9 < required:
            return None
        self._visible = True
        return self._candidate


@dataclass(frozen=True)
class CostmapAlertHistory:
    """Display-only record of a recently ended evidence-bound alert."""

    alert: CostmapAlert
    age_sec: float
    current_status: str


class CostmapAlertHistoryGate:
    """Display-only minimum hold, measured from the first output frame.

    Current hazard evaluation is independent. Never extend a continuous
    event's hold on repeated samples or label missing evidence as live.
    """

    _HAZARD_KINDS = {"nearby", "lethal_path", "high_path", "forward"}

    def __init__(self, duration_sec: float = 2.5, clock=time.monotonic) -> None:
        self.duration_sec = float(duration_sec)
        if not math.isfinite(self.duration_sec) or self.duration_sec <= 0.0:
            raise ValueError("alert history duration must be finite and positive")
        self.clock = clock
        self.clear()

    def clear(self) -> None:
        self._alert: CostmapAlert | None = None
        self._first_drawn: float | None = None
        self._identity: tuple | None = None
        self._active = False
        self._confirmed_end = False

    def mark_drawn(self, alert: CostmapAlert | None) -> None:
        """Call only after a live-alert frame survives the output barrier."""
        if (alert is not None and self._active and self._alert == alert
                and self._first_drawn is None):
            now = float(self.clock())
            if math.isfinite(now):
                self._first_drawn = now

    def update(
        self,
        active_alert: CostmapAlert | None,
        *,
        evaluation_status: str,
        goal_identity: tuple | None,
    ) -> CostmapAlertHistory | None:
        now = float(self.clock())
        if goal_identity is None or not math.isfinite(now):
            self.clear()
            return None
        identity = tuple(goal_identity)
        if self._identity is not None and self._identity != identity:
            self.clear()
        self._identity = identity
        if (
            active_alert is not None
            and active_alert.kind in self._HAZARD_KINDS
        ):
            if (self._alert is None or self._alert.kind != active_alert.kind
                    or self._confirmed_end):
                self._first_drawn = None
            self._alert = active_alert
            self._active = True
            self._confirmed_end = False
            return None
        self._active = False
        if evaluation_status == "cleared":
            self._confirmed_end = True
        if self._alert is None or self._first_drawn is None:
            return None
        age = now - self._first_drawn
        limit = min(self.duration_sec, (
            2.5 if self._alert.kind in ("nearby", "lethal_path") else 2.0
        ))
        if not math.isfinite(age) or age < 0.0 or age >= limit:
            self.clear()
            return None
        status = "CLEARED" if evaluation_status == "cleared" else "UNCONFIRMED"
        return CostmapAlertHistory(self._alert, age, status)
