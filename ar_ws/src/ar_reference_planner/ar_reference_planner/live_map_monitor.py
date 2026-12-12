"""One-shot identity checks for the actual read-only ``/map`` stream."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .keepout_config import MapSignature
from .keepout_gate import _yaw_from_quaternion, occupancy_data_sha256


@dataclass(frozen=True)
class LiveMapIdentity:
    """Geometry and content observed in one complete OccupancyGrid sample."""

    frame_id: str
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    data_sha256: str

    @classmethod
    def from_message(cls, message, expected_frame: str = 'map'):
        """Validate and hash a map once, when DDS supplies a new sample."""
        frame = str(message.header.frame_id).strip()
        if frame != str(expected_frame):
            raise ValueError(
                f'live_map_frame_mismatch actual={frame!r} '
                f'expected={str(expected_frame)!r}'
            )
        info = message.info
        width, height = int(info.width), int(info.height)
        resolution = float(info.resolution)
        origin_x = float(info.origin.position.x)
        origin_y = float(info.origin.position.y)
        origin_yaw = _yaw_from_quaternion(info.origin.orientation)
        if width <= 0 or height <= 0:
            raise ValueError('live_map_invalid_dimensions')
        if len(message.data) != width * height:
            raise ValueError(
                'live_map_data_size_mismatch '
                f'actual={len(message.data)} expected={width * height}'
            )
        if not all(math.isfinite(value) for value in (
            resolution, origin_x, origin_y, origin_yaw
        )) or resolution <= 0.0:
            raise ValueError('live_map_invalid_geometry')
        return cls(
            frame, width, height, resolution, origin_x, origin_y,
            origin_yaw, occupancy_data_sha256(message.data),
        )

    def match_reason(self, expected: MapSignature) -> str:
        """Return an explicit fail-closed mismatch reason, or an empty string."""
        actual_geometry = (
            self.width, self.height, self.resolution,
            self.origin_x, self.origin_y, self.origin_yaw,
        )
        expected_geometry = (
            expected.width, expected.height, expected.resolution,
            expected.origin_x, expected.origin_y, expected.origin_yaw,
        )
        if actual_geometry[:2] != expected_geometry[:2] or any(
            not math.isclose(actual, wanted, abs_tol=1e-6)
            for actual, wanted in zip(
                actual_geometry[2:], expected_geometry[2:]
            )
        ):
            return (
                'live_map_geometry_mismatch '
                f'actual={actual_geometry} expected={expected_geometry}'
            )
        if self.data_sha256 != expected.data_sha256:
            return 'live_map_content_mismatch'
        return ''


class LiveMapMonitor:
    """Retain only the newest immutable map identity and its generation."""

    def __init__(self, expected_frame: str = 'map') -> None:
        self.expected_frame = str(expected_frame)
        self.identity: LiveMapIdentity | None = None
        self.generation = 0
        self.reason = 'waiting_for_live_map'
        self.source_ns = 0
        self._latest_source_ns = 0

    def observe(self, message) -> tuple[bool, bool, str]:
        """Return ``(accepted, changed, reason)`` for one received sample."""
        try:
            stamp = getattr(message.header, 'stamp', None)
            ns = 0 if stamp is None else int(stamp.sec) * 10**9 + int(stamp.nanosec)
            if ns > 0 and ns < self._latest_source_ns:
                return True, False, 'live_map_out_of_order'
            identity = LiveMapIdentity.from_message(
                message, self.expected_frame
            )
        except (AttributeError, TypeError, ValueError) as error:
            self.identity = None
            self.generation += 1
            self.reason = str(error)
            return False, True, self.reason
        changed = identity != self.identity
        if changed:
            self.identity = identity
            self.generation += 1
        self.source_ns = max(ns, 0)
        self._latest_source_ns = max(self._latest_source_ns, ns)
        self.reason = 'live_map_observed'
        return True, changed, self.reason

    def selection_reason(self, expected: MapSignature) -> str:
        """Compare the selected on-disk map with the actual map server output."""
        if self.identity is None:
            return self.reason
        return self.identity.match_reason(expected)
