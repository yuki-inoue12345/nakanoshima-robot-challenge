"""Bounded cleanup of the display-only Planner's own Linux process group."""

import os
from pathlib import Path
import signal
import subprocess
from time import monotonic, sleep


def _live_group(pgid: int) -> bool:
    """Check for live group members, excluding unreaped Linux zombies."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    # A killed launch can leave zombies until its new parent reaps them.
    # They cannot run or own ROS endpoints. A missing /proc is an error,
    # not evidence that cleanup succeeded.
    found = False
    live = False
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid:
                found = True
                if int(fields[3]) != pgid:
                    raise ValueError('unexpected process session')
                if fields[0] not in ('Z', 'X'):
                    if int(entry.name) == pgid:
                        # The original root was already reaped by poll().
                        raise ValueError('process group leader PID reused')
                    live = True
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    if found:
        return live
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


class ReferencePlannerProcess:
    """Own one launch process and retain ownership until cleanup completes."""

    def __init__(self, popen=subprocess.Popen) -> None:
        self._popen = popen
        self.process = None
        self.command = None

    @property
    def running(self) -> bool:
        """Return whether the owned launch process is still alive."""
        return self.process is not None and self.process.poll() is None

    def start(self, command: list[str]) -> None:
        """Start a new isolated reference launch without a shell."""
        if self.process is not None:
            raise RuntimeError('previous reference Planner cleanup pending')
        self.command = list(command)
        self.process = self._popen(command, start_new_session=True)

    def poll(self):
        """Return the child result, or None while it remains active."""
        return None if self.process is None else self.process.poll()

    def _wait_group(self, process, timeout_sec: float) -> bool:
        deadline = monotonic() + max(0.0, timeout_sec)
        while True:
            root_exited = process.poll() is not None
            if root_exited and not _live_group(process.pid):
                return True
            remaining = deadline - monotonic()
            if remaining <= 0:
                return False
            sleep(min(0.05, remaining))

    def stop(self, timeout_sec: float = 8.0) -> bool:
        """Clean the owned group even when its launch root has exited."""
        process = self.process
        if process is None:
            return True
        # Never signal the supervisor's own group or an invalid group ID.
        if process.pid <= 1 or process.pid == os.getpgrp():
            return False
        try:
            if not self._wait_group(process, 0.0):
                for sig, timeout in ((signal.SIGTERM, timeout_sec),
                                     (signal.SIGKILL, 2.0)):
                    try:
                        os.killpg(process.pid, sig)
                    except ProcessLookupError:
                        pass
                    if self._wait_group(process, timeout):
                        break
                else:
                    return False
        except (OSError, ValueError, IndexError):
            # Keep ownership and refuse another launch if cleanup is unclear.
            return False
        self.process = None
        return True
