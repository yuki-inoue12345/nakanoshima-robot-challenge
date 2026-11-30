"""Verify cleanup of real subprocesses without starting ROS or Nav2."""

import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep

from ar_reference_planner.process_group import ReferencePlannerProcess
import pytest


_CHILD = (
    'import signal,time; '
    'signal.signal(signal.SIGTERM, signal.SIG_IGN); '
    'print("ready",flush=True); time.sleep(60)'
)
_ROOT = (
    'import subprocess,sys,time; '
    'p=subprocess.Popen([sys.executable,"-c",sys.argv[1]],'
    'stdout=subprocess.PIPE,text=True); '
    'assert p.stdout.readline().strip()=="ready"; '
    'open(sys.argv[2],"w").write(str(p.pid)); time.sleep(60)'
)


def _live(pid):
    try:
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1]
    except FileNotFoundError:
        return False
    return state.split()[0] not in ('Z', 'X')


def _start(owner, marker):
    owner.start([sys.executable, '-c', _ROOT, _CHILD, str(marker)])
    deadline = monotonic() + 5.0
    while monotonic() < deadline:
        if marker.exists() and marker.read_text().strip():
            return int(marker.read_text())
        sleep(0.02)
    raise AssertionError('child did not start')


@pytest.mark.parametrize('kill_root', [False, True])
def test_owned_group_cleanup(tmp_path, kill_root):
    """Reap a stubborn descendant, including after external root SIGKILL."""
    owner = ReferencePlannerProcess()
    other = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(60)'],
        start_new_session=True,
    )
    try:
        child = _start(owner, tmp_path / 'child_pid')
        root = owner.process
        assert _live(child)
        if kill_root:
            os.kill(root.pid, signal.SIGKILL)
            root.wait(timeout=3.0)
            assert not owner.running
            assert _live(child)
        with pytest.raises(RuntimeError):
            owner.start([sys.executable, '-c', 'pass'])
        assert owner.stop(timeout_sec=0.1)
        assert owner.process is None
        assert not _live(child)
        assert other.poll() is None
        owner.start([sys.executable, '-c', 'pass'])
        assert owner.stop(timeout_sec=0.1)
    finally:
        owner.stop(timeout_sec=0.1)
        other.terminate()
        other.wait(timeout=3.0)


def test_uncertain_cleanup_retains_ownership(monkeypatch):
    """Never permit another start when cleanup cannot be confirmed."""
    owner = ReferencePlannerProcess()
    owner.start([sys.executable, '-c', 'import time; time.sleep(60)'])
    root = owner.process
    try:
        with monkeypatch.context() as patch:
            patch.setattr(owner, '_wait_group', lambda *_: False)
            patch.setattr(os, 'killpg', lambda *_: None)
            assert not owner.stop(timeout_sec=0.0)
            assert owner.process is root
            with pytest.raises(RuntimeError):
                owner.start([sys.executable, '-c', 'pass'])
    finally:
        assert owner.stop(timeout_sec=0.1)
