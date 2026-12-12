"""
Resolve Launcher2 map and live Follower route selections fail-closed.

This module contains no ROS process control.  It turns the two existing
sources of truth into one immutable selection that a display-only planner may
use: Launcher2's current-map state file and the Follower's existing
``waypoint_file`` ROS parameter, verified against its typed route hash.
"""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import time
from typing import Mapping

from robotbase_waypoint_interfaces.msg import WaypointFollowerState
import yaml

from .follower_state import finished_shape_reason, FollowerSnapshot
from .keepout_config import (
    KeepoutConfigurationError,
    KeepoutSelection,
    resolve_keepout_selection,
)
from .route import load_route, Route


_SWITCH_START = re.compile(r'Stopped at map boundary; switching to (.+)')
_SWITCH_READY = re.compile(r'Map (.+) ready; restarting at waypoint 1')
_ROUTE_LOADED = re.compile(r'Loaded \d+ waypoints from .+')


@dataclass(frozen=True)
class MapHandoff:
    """Destination bound to a matching pair of Renya Follower log events."""

    name: str
    start_ns: int
    map_yaml: Path
    route: Route
    ready_ns: int = 0


class NormalMapHandoff:
    """Track the internal map switch without changing Follower parameters."""

    def __init__(self):
        """Start without any authority to override the public selection."""
        self.pending: MapHandoff | None = None
        self.committed: MapHandoff | None = None
        self.blocked = False
        self.reload_ns = 0
        self._last_ns = 0

    def observe(self, message, now_ns, expected_node, departure, maps_dir):
        """Accept fresh ordered start, success, failure and reload events."""
        if not expected_node or str(message.name).lstrip('/') != expected_node.lstrip('/'):
            return ''
        stamp = message.stamp
        ns = int(stamp.sec) * 10**9 + int(stamp.nanosec)
        if (not 0 <= stamp.nanosec < 10**9 or ns <= self._last_ns
                or not -250_000_000 <= now_ns - ns <= 1_500_000_000):
            return ''
        text = str(message.msg).strip()
        start = _SWITCH_START.fullmatch(text) if message.level == 20 else None
        ready = _SWITCH_READY.fullmatch(text) if message.level == 20 else None
        loaded = message.level == 20 and _ROUTE_LOADED.fullmatch(text)
        failed = (message.level == 40 and text.startswith('Map switch failed: ')
                  and text.endswith('check the map/localization and restart waypoint following.'))
        if not (start or ready or loaded or failed):
            return ''
        self._last_ns = ns
        if loaded:
            affected = self.blocked or self.committed is not None
            self.pending = self.committed = None
            self.blocked = False
            if affected or self.reload_ns:
                self.reload_ns = ns
            return 'reload' if affected else ''
        if start:
            self.pending = self.committed = None
            self.blocked = True
            name = start[1]
            if (departure is None or maps_dir is None or name in ('.', '..')
                    or '/' in name or '\\' in name or name.endswith('.yaml')
                    or not any(wp.change_map == name for wp in departure.waypoints)):
                return 'blocked'
            try:
                target = load_route(str(departure.path.parent / f'{name}.yaml'))
                map_yaml = (maps_dir / f'{name}.yaml').resolve(strict=True)
            except (OSError, ValueError, yaml.YAMLError):
                return 'blocked'
            self.pending = MapHandoff(name, ns, map_yaml, target)
            return 'blocked'
        if failed:
            self.pending = None
            self.blocked = self.blocked or self.committed is not None
            self.committed = None
            return 'blocked' if self.blocked else ''
        if self.pending is None or ready[1] != self.pending.name:
            return ''
        pending = self.pending
        try:
            unchanged = load_route(str(pending.route.path)).sha256 == pending.route.sha256
        except (OSError, ValueError, yaml.YAMLError):
            unchanged = False
        if not unchanged:
            self.pending = None
            return 'blocked'
        self.committed = MapHandoff(
            pending.name, pending.start_ns, pending.map_yaml, pending.route, ns,
        )
        self.pending = None
        self.blocked = False
        return 'ready'


def follower_maps_directory(parameters, waypoint_file: Path) -> Path:
    """Match Renya's maps_dir parameter and sibling maps fallback."""
    value = parameters.get('maps_dir')
    raw = '' if value is None else value.string_value
    return (Path(raw).expanduser().resolve() if raw else
            waypoint_file.resolve().parent.parent / 'maps')


@dataclass(frozen=True)
class MapSelection:
    """One validated Launcher2 map and its exact Keepout identity."""

    state_path: Path
    keepout: KeepoutSelection

    @property
    def map_yaml(self) -> Path:
        """Return the canonical selected map YAML."""
        return self.keepout.map_signature.yaml_path

    @property
    def identity(self) -> tuple:
        """Return values that require a reference Planner restart."""
        mask = self.keepout.mask_signature
        return (
            str(self.map_yaml),
            self.keepout.map_signature.data_sha256,
            self.keepout.enabled,
            '' if mask is None else mask.data_sha256,
        )


@dataclass(frozen=True)
class WaypointSelection:
    """One live Follower route resolved from its existing parameter."""

    route: Route

    @property
    def waypoint_yaml(self) -> Path:
        """Return the canonical waypoint YAML path."""
        return self.route.path


@dataclass(frozen=True)
class RuntimeSelection:
    """Exact map/route pair used by one reference Planner subprocess."""

    map_selection: MapSelection
    waypoint_selection: WaypointSelection

    @property
    def identity(self) -> tuple:
        """Return content identities, never filenames alone."""
        return (
            *self.map_selection.identity,
            str(self.waypoint_selection.waypoint_yaml),
            self.waypoint_selection.route.sha256,
        )


@dataclass(frozen=True)
class SelectionStatus:
    """A fail-closed result with a stable diagnostic reason."""

    value: object | None
    reason: str

    @property
    def valid(self) -> bool:
        """Return whether a verified selection is available."""
        return self.value is not None


def runtime_transition(
    active: RuntimeSelection | None,
    desired: RuntimeSelection | None,
    process_running: bool,
) -> str:
    """Return the minimal safe lifecycle operation for two selections."""
    if desired is None:
        return 'stop' if active is not None or process_running else 'wait'
    if active is None:
        return 'start'
    if active.identity != desired.identity:
        return 'restart'
    return 'keep' if process_running else 'restart'


def default_launcher_map_state_path(
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Match the existing Launcher2 state filename without fixing a robot ID."""
    values = os.environ if environment is None else environment
    home = Path(values.get('HOME', str(Path.home()))).expanduser()
    launcher_id = str(values.get('ROBOTBASE_LAUNCHER_ID', '')).strip()
    if not launcher_id:
        robot_id = str(values.get('ROBOTBASE_ID', '')).strip()
        launcher_id = f'{robot_id}_launcher' if robot_id else 'koko_launcher2'
    return home / f'.{launcher_id}_nav2_current_map.yaml'


class LauncherMapStateReader:
    """Read state changes and reject an old selection on initial startup."""

    def __init__(
        self,
        state_path: str | Path,
        *,
        maximum_initial_age_sec: float = 86400.0,
        wall_clock=time.time,
    ) -> None:
        self.state_path = Path(state_path).expanduser()
        self.maximum_initial_age_sec = float(maximum_initial_age_sec)
        if (
            not math.isfinite(self.maximum_initial_age_sec)
            or self.maximum_initial_age_sec < 0.0
        ):
            raise ValueError(
                'maximum_initial_age_sec must be finite and non-negative'
            )
        self._wall_clock = wall_clock
        self._accepted_stat_key = None
        self._cached_status = None

    def read(self) -> SelectionStatus:
        """Return the current verified map or an explicit unavailable reason."""
        try:
            stat = self.state_path.stat()
        except FileNotFoundError:
            self._accepted_stat_key = None
            self._cached_status = None
            return SelectionStatus(None, 'launcher_map_state_missing')
        except OSError as error:
            self._accepted_stat_key = None
            self._cached_status = None
            return SelectionStatus(
                None, f'launcher_map_state_stat_failed {error}'
            )
        stat_key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if stat_key == self._accepted_stat_key and self._cached_status is not None:
            return self._cached_status
        if self._accepted_stat_key is None and self.maximum_initial_age_sec > 0.0:
            age = self._wall_clock() - stat.st_mtime
            if age > self.maximum_initial_age_sec:
                return SelectionStatus(
                    None,
                    'launcher_map_state_stale '
                    f'age_sec={age:.1f} '
                    f'limit_sec={self.maximum_initial_age_sec:.1f}',
                )
        try:
            document = yaml.safe_load(
                self.state_path.read_text(encoding='utf-8')
            )
        except (OSError, yaml.YAMLError) as error:
            self._accepted_stat_key = None
            self._cached_status = None
            return SelectionStatus(
                None, f'launcher_map_state_invalid {error}'
            )
        if not isinstance(document, dict):
            return SelectionStatus(None, 'launcher_map_state_not_mapping')
        raw_map = str(document.get('current_map', '')).strip()
        if not raw_map:
            return SelectionStatus(None, 'launcher_current_map_missing')
        map_path = Path(raw_map).expanduser()
        if not map_path.is_absolute():
            return SelectionStatus(None, 'launcher_current_map_not_absolute')
        try:
            keepout = resolve_keepout_selection(map_path)
        except (KeepoutConfigurationError, OSError, ValueError) as error:
            return SelectionStatus(
                None, f'launcher_map_validation_failed {error}'
            )
        status = SelectionStatus(
            MapSelection(self.state_path.resolve(), keepout),
            'launcher_map_verified',
        )
        self._accepted_stat_key = stat_key
        self._cached_status = status
        return status


def resolve_follower_waypoint(
    parameter_value: str,
    follower: FollowerSnapshot,
) -> SelectionStatus:
    """Verify the Follower parameter against its independently published hash."""
    raw_path = str(parameter_value).strip()
    if not raw_path:
        return SelectionStatus(None, 'follower_waypoint_parameter_empty')
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        return SelectionStatus(None, 'follower_waypoint_path_not_absolute')
    if not path.is_file():
        return SelectionStatus(None, f'follower_waypoint_missing path={path}')
    try:
        route = load_route(str(path))
    except (OSError, ValueError, yaml.YAMLError) as error:
        return SelectionStatus(None, f'follower_waypoint_invalid {error}')
    if route.sha256 != follower.route_sha256:
        return SelectionStatus(None, 'follower_waypoint_route_hash_mismatch')
    if len(route.waypoints) != follower.waypoint_count:
        return SelectionStatus(None, 'follower_waypoint_count_mismatch')
    if follower.activity == WaypointFollowerState.ACTIVITY_FINISHED:
        error = finished_shape_reason(follower, route)
        if error:
            return SelectionStatus(None, error)
    else:
        if not 0 <= follower.next_index < len(route.waypoints):
            return SelectionStatus(None, 'follower_waypoint_index_out_of_range')
        if route.waypoints[follower.next_index].number != follower.next_number:
            return SelectionStatus(None, 'follower_waypoint_number_mismatch')
    return SelectionStatus(
        WaypointSelection(route), 'follower_waypoint_verified'
    )
