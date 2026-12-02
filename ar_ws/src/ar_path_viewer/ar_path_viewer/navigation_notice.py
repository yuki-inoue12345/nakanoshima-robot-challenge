"""Display-only observations of exact, fresh onboard navigation log events."""
import math
import re
import threading
import time

_ABORT = re.compile(r'\[WP:(\d+)\] Nav2 aborted the waypoint(?:: error_code=(\d+|None) error_msg=.*)?')
_SKIP = re.compile(r'\[WP:(\d+)\] Skipping failed waypoint and continuing to next waypoint \(stop_on_failure=false\)')
_PLANNER_ABORTS = frozenset(
    f'[{action}] [ActionServer] Aborting handle.'
    for action in ('compute_path_to_pose', 'compute_path_through_poses')
)
# Known forwarded result codes refine the cause.  The Follower's exact abort
# contract without a code remains a generic, non-terminal navigation failure.
_RESULT_CODES = {'103': 'CONTROLLER FAILED', '104': 'CONTROLLER FAILED',
                 '208': 'PLANNER FAILED'}
_FAILURES = frozenset(('PLANNER FAILED', 'CONTROLLER FAILED',
                       'NAVIGATION FAILED'))
_RECOVERY_START = {'Running wait': 'wait', 'Running backup': 'backup'}
_RECOVERY_END = {
    f'{kind} {suffix}': kind for kind in ('wait', 'backup')
    for suffix in ('completed successfully', 'failed')
}
_RECOVERY_END.update({
    f'[{kind}] [ActionServer] {suffix}': kind for kind in ('wait', 'backup')
    for suffix in ('Aborting handle.', 'Client requested to cancel the goal. Cancelling.')
})


class NavigationNoticeGate:
    """Bounded event notices, never commands or proof of a physical stop.

    A notice has a three-second visible hold and eight-second pending limit.
    Recovery is shown only between an observed start and terminal event, capped
    at eight seconds (observed wait/backup actions took at most about five).
    Repeated *new* failures can extend the notice; replays cannot.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._stamp = -math.inf
        self._plan_stamp = -math.inf
        self._notice = None
        self._notice_context = None
        self._received = 0.0
        self._drawn = None
        self._recovery = None
        self._recovery_context = None
        self._recovery_since = 0.0
        self._failure = None
        self._failure_context = None

    def clear(self, stamp):
        """Invalidate previous-map events, including queued older messages."""
        with self._lock:
            if math.isfinite(stamp):
                self._stamp = max(self._stamp, stamp)
            self._notice = self._recovery = None
            self._notice_context = self._recovery_context = None
            self._failure = self._failure_context = None
            self._plan_stamp = -math.inf
            self._drawn = None

    def observe(self, name, message, level, stamp, ros_now, follower_name,
                mission_identity=None, mission_stamp=None):
        """Accept only exact source names and recognized events, not substrings."""
        if (not math.isfinite(stamp) or not math.isfinite(ros_now)
                or stamp <= 0 or not -.25 <= ros_now - stamp <= 1.5):
            return
        name = str(name).lstrip('/')
        msg = str(message).strip()
        event = key = recovery = None
        waypoint = None
        if name == 'planner_server' and level == 30 and msg in _PLANNER_ABORTS:
            event, key = 'notice', 'PLANNER FAILED'
        elif (name == 'controller_server' and level == 30
              and msg == '[follow_path] [ActionServer] Aborting handle.'):
            event, key = 'notice', 'CONTROLLER FAILED'
        elif (name == 'controller_server' and level == 20
              and msg == 'Received a goal, begin computing control effort.'):
            event = 'controller_restart'
        elif name == 'bt_navigator' and level == 20 and (
                msg.startswith('Begin navigating from current location (')
                or msg == 'Received goal preemption request'
                or msg in ('Goal succeeded', 'Goal canceled')):
            event = 'goal_change'
        elif name == 'behavior_server':
            if level == 20 and msg in _RECOVERY_START:
                event, recovery = 'recovery_start', _RECOVERY_START[msg]
            elif level in (20, 30, 40) and msg in _RECOVERY_END:
                event, recovery = 'recovery_end', _RECOVERY_END[msg]
        elif follower_name and name == follower_name.lstrip('/'):
            match = _ABORT.fullmatch(msg) if level == 40 else None
            if match:
                event = 'terminal'
                waypoint = int(match.group(1))
                key = _RESULT_CODES.get(match.group(2), 'NAVIGATION FAILED')
            elif level == 30 and _SKIP.fullmatch(msg):
                event, key = 'skip', 'WP SKIPPED'
                waypoint = int(_SKIP.fullmatch(msg).group(1))
            elif (level == 30 and msg == 'Section failed; retrying the next waypoint alone'
                    or level == 40 and (
                        re.fullmatch(r'\[WP:\d+\] Nav2 canceled the waypoint', msg)
                        or msg.endswith('; person search was not started and navigation is stopping fail-closed'))):
                event = 'reset'
            elif level == 20 and (
                    msg.startswith('Loaded ') or msg.startswith('Stopped at map boundary; switching to ')
                    or msg == 'All waypoints completed'
                    or re.fullmatch(r'\[WP:\d+\] (?:waiting for elevator cycle|reached by Nav2)', msg)):
                event = 'reset'
        if event is None:
            return
        assertion = event in ('notice', 'terminal', 'skip', 'recovery_start')
        valid_mission_stamp = (
            isinstance(mission_stamp, (int, float))
            and not isinstance(mission_stamp, bool)
            and math.isfinite(mission_stamp)
        )
        if assertion and (
                mission_identity is None
                or not valid_mission_stamp
                or stamp + .25 < mission_stamp):
            # rosout has no goal UUID.  A red/blue assertion is permitted only
            # inside a fresh, independently verified Follower mission epoch.
            return
        context = tuple(mission_identity) if mission_identity is not None else None
        if waypoint is not None and (context is None or len(context) != 5
                                     or waypoint != context[4]):
            return
        with self._lock:
            if stamp <= self._stamp:
                return
            self._stamp = stamp
            if ((event == 'notice' and key == 'PLANNER FAILED')
                    or event == 'terminal') and stamp <= self._plan_stamp:
                return
            if event in ('notice', 'terminal', 'skip'):
                self._notice = (stamp, key) if key else None
                self._notice_context = context if key else None
                if event == 'terminal' and key in _FAILURES:
                    self._failure = (stamp, key, context)
                    self._failure_context = context
                elif event == 'skip':
                    self._failure = self._failure_context = None
                self._received = self._clock()
                self._drawn = None
                if event in ('terminal', 'skip'):
                    self._recovery = None
                    self._recovery_context = None
            elif event == 'reset':
                self._notice = self._recovery = None
                self._notice_context = self._recovery_context = None
                self._failure = self._failure_context = None
            elif event == 'goal_change':
                # Keep the explicit skip notice across the next goal dispatch.
                if self._notice and self._notice[1] != 'WP SKIPPED':
                    self._notice = None
                    self._notice_context = None
                self._recovery = None
                self._recovery_context = None
                self._failure = self._failure_context = None
            elif event == 'controller_restart':
                if self._notice and self._notice[1] == 'CONTROLLER FAILED':
                    self._notice = None
                    self._notice_context = None
                if self._failure:
                    self._failure = self._failure_context = None
            elif event == 'recovery_start':
                self._failure = self._failure_context = None
                self._recovery = recovery
                self._recovery_context = context
                self._recovery_since = self._clock()
            elif event == 'recovery_end' and self._recovery == recovery:
                self._recovery = None
                self._recovery_context = None

    def plan_accepted(self, stamp, ros_now, mission_identity=None):
        """Clear a planning notice and any older failure candidate on a real Path."""
        if (stamp is None or not math.isfinite(stamp) or not math.isfinite(ros_now)
                or stamp <= 0 or not -.25 <= ros_now - stamp <= 1.5):
            return
        with self._lock:
            self._plan_stamp = max(self._plan_stamp, stamp)
            if (self._notice and self._notice[1] == 'PLANNER FAILED'
                    and self._notice_context == (
                        tuple(mission_identity) if mission_identity is not None else None)
                    and stamp > self._notice[0]):
                self._notice = None
                self._notice_context = None
            if (self._failure
                    and self._failure_context == (
                        tuple(mission_identity) if mission_identity is not None else None)
                    and stamp > self._failure[0]):
                self._failure = self._failure_context = None

    def failure_snapshot(self, mission_identity=None):
        """Return persistent evidence for the same verified goal epoch.

        Unlike the bounded banner token, this survives its display timeout.
        It is cleared by retry/recovery/goal/Path evidence or invalid context. A
        caller must still require fresh Follower state and measured stop data.
        """
        with self._lock:
            context = tuple(mission_identity) if mission_identity is not None else None
            if self._failure_context != context:
                self._failure = self._failure_context = None
            return self._failure

    def discard_failure(self):
        """Retire the large-warning candidate without shortening a banner."""
        with self._lock:
            self._failure = self._failure_context = None

    def snapshot(self, mission_identity=None):
        """Return an event token plus independently observed recovery status."""
        with self._lock:
            now = self._clock()
            context = tuple(mission_identity) if mission_identity is not None else None
            if self._notice is not None and self._notice_context != context:
                previous = self._notice_context
                # A skip is a bounded historical event, not a failure of the
                # new goal. Carry it only into the verified immediate successor
                # on the same route; never across a missing or different route.
                successor = (self._notice[1] == 'WP SKIPPED'
                             and previous is not None and context is not None
                             and len(previous) == len(context) == 5
                             and previous[:2] == context[:2]
                             and context[2] > previous[2]
                             and context[3] == previous[3] + 1)
                if not successor:
                    self._notice = None
                    self._notice_context = None
                    self._drawn = None
            if self._recovery is not None and self._recovery_context != context:
                self._recovery = None
                self._recovery_context = None
            if self._notice and (
                    self._drawn is None and now - self._received >= 8.0
                    or self._drawn is not None and now - self._drawn >= 3.0):
                self._notice = None
                self._notice_context = None
            if self._recovery and now - self._recovery_since >= 8.0:
                self._recovery = None
                self._recovery_context = None
            return self._notice, bool(self._recovery)

    def mark_drawn(self, token, selected):
        with self._lock:
            if (token is not None and token == self._notice and token[1] == selected
                    and self._drawn is None and self._clock() - self._received < 8.0):
                self._drawn = self._clock()
