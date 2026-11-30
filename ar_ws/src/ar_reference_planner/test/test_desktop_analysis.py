"""Exercise desktop post-recording compression without ROS or robot hardware."""

import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest


SCRIPTS = Path(__file__).parents[1] / 'scripts'
RUNNER = SCRIPTS / 'run_kokochan_navi_desktop_session'
COMPRESSOR = SCRIPTS / 'compress_kokochan_analysis'
loader = importlib.machinery.SourceFileLoader('desktop_session', str(RUNNER))
spec = importlib.util.spec_from_loader(loader.name, loader)
module = importlib.util.module_from_spec(spec)
loader.exec_module(module)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    """Use private paths and an inert selector, never a real robot runner."""
    root = tmp_path / 'repo'
    scripts = root / 'ar_ws/src/ar_reference_planner/scripts'
    scripts.mkdir(parents=True)
    selector = root / 'camera_v8/development_20261123/select_kokochan_navi_mode.sh'
    selector.parent.mkdir(parents=True)
    selector.write_text('#!/bin/bash\nexit 0\n')
    selector.chmod(0o755)
    out = tmp_path / 'outputs'
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    monkeypatch.setenv('KOKO_NAVI_OUTPUT_DIR', str(out))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(runtime))
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.delenv('KOKO_NAVI_AUTO_ANALYSIS', raising=False)
    monkeypatch.delenv('KOKO_ANALYSIS_LOCK_FDS', raising=False)
    return root, selector, scripts, out, runtime


def make_recording(session, marker=True):
    """Generate a small real fragmented MP4 and matching finalization log."""
    video = session / 'kokochan_navi_20261130_230000_30fps.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=640x480:r=30',
        '-t', '2', '-c:v', 'mpeg4', '-b:v', '1500k', '-threads', '2',
        '-movflags', '+empty_moov+frag_keyframe+default_base_moof', str(video),
    ], check=True)
    video.with_suffix('.log').write_text(
        '2026-11-30T23:00:00 [INFO] autonomous_odom_session_started route=abcd\n'
        '2026-11-30T23:00:01 [INFO] route_completion_latched route=abcd\n'
        'Video writer shutdown status: finalized '
        f'backend=ffmpeg_fragmented_mp4 verified={marker} frames=60 fsync_count=1\n'
    )
    return video


def test_exact_finalization(tmp_path):
    """Reject unverified or ambiguous recordings."""
    video = make_recording(tmp_path, False)
    assert module.finalized_video(tmp_path) is None
    video.with_suffix('.log').write_text(
        'Video writer shutdown status: finalized '
        'backend=ffmpeg_fragmented_mp4 verified=True frames=60\n'
    )
    assert module.finalized_video(tmp_path) == video
    (tmp_path / 'other.mp4').touch()
    assert module.finalized_video(tmp_path) is None


def test_cancel_selector(fixture):
    """Do not encode when the original selector is cancelled."""
    root, _, _, out, _ = fixture
    assert module.run_session(root, []) == 0
    assert not list(out.iterdir())


def test_opt_out_and_dry_run(fixture, monkeypatch):
    """Delegate disabled mode and dry-run without creating folders."""
    root, _, _, out, _ = fixture
    assert module.run_session(root, ['--dry-run']) == 0
    monkeypatch.setenv('KOKO_NAVI_AUTO_ANALYSIS', '0')
    assert module.run_session(root, []) == 0
    assert not out.exists()


def test_nonzero_runner(fixture):
    """Never compress after a failed selector or runner."""
    root, selector, _, out, _ = fixture
    selector.write_text(
        '#!/bin/bash\ntouch "$KOKO_NAVI_OUTPUT_DIR/retained.mp4"\nexit 4\n'
    )
    assert module.run_session(root, []) == 4
    assert len(list(out.glob('*/retained.mp4'))) == 1
    assert not list(out.glob('*/**/*analysis*'))


def test_real_compress_after_exit(fixture, monkeypatch):
    """Queue only after selector exit, then verify and replace the original."""
    root, _, scripts, out, runtime = fixture
    shutil.copyfile(COMPRESSOR, scripts / COMPRESSOR.name)

    def fake_call(args, **kwargs):
        """Supply one recording from the synthetic selector."""
        make_recording(Path(kwargs['env']['KOKO_NAVI_OUTPUT_DIR']))
        with module.exclusive_lock(runtime / f'kokochan-v8-camera-{os.getuid()}.lock'):
            with module.exclusive_lock(runtime / 'kokochan_navi_launcher2.lock'):
                pass
        return 0

    monkeypatch.setattr(module.subprocess, 'call', fake_call)
    monkeypatch.setattr(module, 'launch_worker', lambda root: None)
    assert module.run_session(root, []) == 0
    assert len(list(out.glob('*/.analysis-pending'))) == 1
    assert len(list(out.glob('*/*.mp4'))) == 1
    assert module.drain(root) == 0
    assert len(list(out.glob('*/*_analysis_180MB.mp4'))) == 1
    assert 'PASS' in next(out.glob('*/*.analysis.log')).read_text()
    assert len(list(out.glob('*/*.mp4'))) == 1
    assert not list(out.glob('*/.analysis-pending'))


def test_skip_if_camera_active(fixture, monkeypatch):
    """Retain pending jobs when another session owns the camera lock."""
    root, _, _, out, runtime = fixture
    session = out / 'session_test'
    session.mkdir(parents=True)
    video = make_recording(session)
    (session / '.analysis-pending').write_text(video.name)
    with module.exclusive_lock(runtime / f'kokochan-v8-camera-{os.getuid()}.lock'):
        assert module.drain(root) == 0
    assert video.exists()
    assert not list(out.glob('*/*.analysis.log'))


def test_compression_cancel(fixture):
    """Cancel a real child process before permitting a new desktop session."""
    root, _, scripts, out, runtime = fixture
    session = out / 'session_test'
    session.mkdir(parents=True)
    video = make_recording(session)
    marker = session / '.analysis-pending'
    marker.write_text(video.name)
    runner = scripts / RUNNER.name
    shutil.copyfile(RUNNER, runner)
    compressor = scripts / COMPRESSOR.name
    started = session / 'started'
    compressor.write_text(
        'from pathlib import Path\nimport time\n'
        f'Path({str(started)!r}).touch()\ntime.sleep(60)\n'
    )
    proc = subprocess.Popen([sys.executable, str(runner), '--compress-pending'])
    try:
        deadline = time.monotonic() + 10
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert started.exists()
        # A second actual desktop invocation requests priority. Its inert
        # selector must start only after the encoder and locks are gone.
        start = time.monotonic()
        env = dict(os.environ, KOKO_NAVI_AUTO_ANALYSIS='0')
        subprocess.run([sys.executable, str(runner)], env=env, check=True, timeout=15)
        assert time.monotonic() - start < 12
        assert proc.wait(timeout=5) == 0
        assert video.exists() and marker.exists()
        assert 'DEFERRED' in video.with_suffix('.analysis.log').read_text()
        # Next idle drain retries the exact pending recording with real ffmpeg.
        shutil.copyfile(COMPRESSOR, compressor)
        assert module.drain(root) == 0
        assert not video.exists() and not marker.exists()
        assert video.with_name(video.stem + '_analysis_180MB.mp4').exists()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


@pytest.mark.parametrize('case', ['count', 'existing', 'corrupt'])
def test_failure_retains_original(tmp_path, case):
    """Do not delete on count mismatch, existing output, or corruption."""
    video = make_recording(tmp_path)
    out = video.with_name(video.stem + '_analysis_180MB.mp4')
    frames = '61' if case == 'count' else '60'
    if case == 'existing':
        out.write_bytes(b'untouched')
    if case == 'corrupt':
        video.write_bytes(b'invalid mp4')
    before = video.read_bytes()
    proc = subprocess.run([sys.executable, str(COMPRESSOR), str(video),
                           '--replace-original', '--expected-frames', frames],
                          capture_output=True, timeout=20)
    assert proc.returncode != 0
    assert video.read_bytes() == before
    if case == 'existing':
        assert out.read_bytes() == b'untouched'
    else:
        assert not out.exists()


def test_ignore_unqueued_old_recording(fixture):
    """Do not scan or delete old recordings without a session marker."""
    root, _, _, out, _ = fixture
    session = out / 'session_old'
    session.mkdir(parents=True)
    video = make_recording(session)
    assert module.drain(root) == 0
    assert video.exists()
    assert not video.with_suffix('.analysis.log').exists()


def test_lock_inherited_after_parent_close(tmp_path):
    """Prevent a new run while a child holds an inherited flock."""
    lock = tmp_path / 'lock'
    with module.exclusive_lock(lock) as fd:
        proc = subprocess.Popen(
            [sys.executable, '-c', 'import time; time.sleep(10)'], pass_fds=(fd,)
        )
    try:
        with pytest.raises(BlockingIOError):
            with module.exclusive_lock(lock):
                pass
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    with module.exclusive_lock(lock):
        pass


def test_publish_sync_failure_retains_source(tmp_path, monkeypatch):
    """Never unlink the source if the new directory entry cannot be synced."""
    video = make_recording(tmp_path)
    before = video.read_bytes()
    comp_loader = importlib.machinery.SourceFileLoader('analysis_compressor', str(COMPRESSOR))
    comp_spec = importlib.util.spec_from_loader(comp_loader.name, comp_loader)
    comp = importlib.util.module_from_spec(comp_spec)
    comp_loader.exec_module(comp)

    def fail_sync(path):
        """Simulate an I/O failure after publication but before deletion."""
        raise OSError('simulated directory sync failure')

    monkeypatch.setattr(comp, 'sync_directory', fail_sync)
    monkeypatch.setattr(comp.os, 'nice', lambda amount: None)
    monkeypatch.setattr(sys, 'argv', [str(COMPRESSOR), str(video),
                                      '--replace-original', '--expected-frames', '60'])
    with pytest.raises(OSError, match='simulated directory sync failure'):
        comp.main()
    assert video.read_bytes() == before
    assert video.with_name(video.stem + '_analysis_180MB.mp4').exists()


def test_real_encoder_interruption(tmp_path, monkeypatch):
    """Stop a real two-pass encoder without publishing or deleting its source."""
    video = tmp_path / 'kokochan_navi_20261130_230000_30fps.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=640x480:r=30',
        '-t', '20', '-c:v', 'mpeg4', '-b:v', '1500k', '-threads', '2',
        '-movflags', '+empty_moov+frag_keyframe+default_base_moof', str(video),
    ], check=True)
    # Make the cancellation point deterministic even on a fast host.
    actual = shutil.which('ffmpeg')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    wrapper = bin_dir / 'ffmpeg'
    marker = tmp_path / 'encoder-started'
    wrapper.write_text(f'#!/bin/bash\nprintf "%s\\n" "$$" > "{marker}"\n'
                       f'exec {actual} -re "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv('PATH', str(bin_dir) + os.pathsep + os.environ['PATH'])
    before = video.read_bytes()
    log = tmp_path / 'encoding.log'
    with log.open('wb') as stream:
        proc = subprocess.Popen([sys.executable, '-u', str(COMPRESSOR), str(video),
                                 '--replace-original', '--expected-frames', '600'],
                                stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            wait_until(lambda: marker.exists() and bool(marker.read_text().strip()), timeout=20)
            assert proc.poll() is None
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=10) == 130
        finally:
            if proc.poll() is None:
                module.stop_group(proc)
    assert video.read_bytes() == before
    assert not list(tmp_path.glob('*_analysis_180MB.mp4'))
    assert not list(tmp_path.glob('.koko_analysis_*'))


def test_detached_worker_lifecycle(fixture):
    """Exercise the complete desktop startup, exit and detached queue path."""
    root, selector, scripts, out, _ = fixture
    template = root / 'template'
    template.mkdir()
    video = make_recording(template)
    runner = scripts / RUNNER.name
    shutil.copyfile(RUNNER, runner)
    shutil.copyfile(COMPRESSOR, scripts / COMPRESSOR.name)
    selector.write_text(
        '#!/bin/bash\nset -e\n'
        f'cp -- "{video}" "{video.with_suffix(".log")}" "$KOKO_NAVI_OUTPUT_DIR/"\n'
    )
    subprocess.run([sys.executable, str(runner)], check=True, timeout=10)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if list(out.glob('*/*_analysis_180MB.mp4')) and not list(out.glob('*/.analysis-pending')):
            break
        time.sleep(0.1)
    assert len(list(out.glob('*/*_analysis_180MB.mp4'))) == 1
    assert len(list(out.glob('*/*.mp4'))) == 1
    assert not list(out.glob('*/.analysis-pending'))
    assert 'PASS' in next(out.glob('*/*.analysis.log')).read_text()
    assert video.exists()


@pytest.mark.parametrize('kind,events,expected', [
    ('navi', ['autonomous_odom_session_started route=a'], False),
    ('navi', ['autonomous_odom_session_started route=a',
              'route_completion_latched route=a'], True),
    ('navi', ['autonomous_odom_session_started route=a', 'route_completion_latched route=a',
              'autonomous_odom_session_started route=b'], False),
    ('navi', ['autonomous_odom_session_started route=a', 'route_completion_latched route=a',
              'viewer_map_generation_invalidated reason=floor'], False),
    ('mapping', ['manual_mapping_session_started'], False),
    ('mapping', ['manual_mapping_session_started',
                 'manual_mapping_session_ended observed_m=1'], True),
    ('mapping', ['manual_mapping_session_started', 'manual_mapping_session_ended observed_m=1',
                 'manual_mapping_session_started'], False),
])
def test_completion_gate(tmp_path, kind, events, expected):
    """Require completion of the latest route/mapping epoch before finalization."""
    video = tmp_path / f'kokochan_{kind}_20261130_230000_30fps.mp4'
    video.touch()
    video.with_suffix('.log').write_text(''.join(
        f'2026-11-30T23:00:00 [INFO] {event}\n' for event in events
    ) + 'Video writer shutdown status: finalized backend=ffmpeg verified=True frames=60\n')
    assert module.completed_session(video) is expected


def test_incomplete_does_not_launch_old_queue(fixture, monkeypatch):
    """Do not launch any worker after an incomplete or cancelled recording."""
    root, _, _, out, _ = fixture
    old = out / 'session_old'
    old.mkdir(parents=True)
    (old / '.analysis-pending').write_text('old.mp4')
    started = []

    def fake_call(args, **kwargs):
        video = make_recording(Path(kwargs['env']['KOKO_NAVI_OUTPUT_DIR']))
        log = video.with_suffix('.log')
        log.write_text(log.read_text().replace('route_completion_latched', 'not_complete'))
        return 0

    monkeypatch.setattr(module.subprocess, 'call', fake_call)
    monkeypatch.setattr(module, 'launch_worker', lambda root: started.append(root))
    assert module.run_session(root, []) == 0
    assert not started
    assert list(out.glob('*/*.mp4'))
    assert len(list(out.glob('*/.analysis-pending'))) == 1


@pytest.mark.parametrize('result,attempts', [('failed', 3), ('permanent', 1)])
def test_retry_limit(fixture, monkeypatch, result, attempts):
    """Bound repeated failures and support an explicit manual requeue."""
    root, _, _, out, _ = fixture
    session = out / 'session_test'
    session.mkdir(parents=True)
    video = make_recording(session)
    marker = session / '.analysis-pending'
    marker.write_text(video.name)
    calls = []

    def fail(*args):
        calls.append(1)
        return result

    monkeypatch.setattr(module, 'compress', fail)
    for _ in range(5):
        assert module.drain(root) == 0
    assert len(calls) == attempts and video.exists()
    failed = session / '.analysis-failed'
    assert json.loads(failed.read_text())['attempts'] == attempts
    assert not marker.exists()
    assert 'FAILED' in (out / 'analysis_queue.log').read_text()
    assert module.retry_failed(session.name) == 0
    assert json.loads(marker.read_text())['attempts'] == 0
    assert not failed.exists()


def test_ambiguous_marked_failed(fixture):
    """Log ambiguous inputs rather than retrying them indefinitely."""
    root, _, _, out, _ = fixture
    session = out / 'session_test'
    session.mkdir(parents=True)
    video = make_recording(session)
    (session / 'other.mp4').touch()
    (session / '.analysis-pending').write_text(video.name)
    assert module.drain(root) == 0
    assert video.exists() and (session / '.analysis-failed').exists()
    assert 'ambiguous' in (out / 'analysis_queue.log').read_text()


def alive(pid):
    """Treat an exited, unreaped zombie as non-running."""
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def wait_until(check, timeout=10):
    """Bound the wait for the asynchronous test condition."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.02)
    assert check()


@pytest.mark.parametrize('victim', ['worker', 'compressor'])
@pytest.mark.parametrize('program', ['ffprobe', 'ffmpeg'])
def test_parent_sigkill(fixture, monkeypatch, victim, program):
    """Kill each parent with an active real encoder or blocked probe."""
    root, _, scripts, out, _ = fixture
    session = out / 'session_test'
    session.mkdir(parents=True)
    video = make_recording(session)
    before = video.read_bytes()
    (session / '.analysis-pending').write_text(video.name)
    runner = scripts / RUNNER.name
    shutil.copyfile(RUNNER, runner)
    shutil.copyfile(COMPRESSOR, scripts / COMPRESSOR.name)
    bindir = root / 'bin'
    bindir.mkdir()
    wrapper = bindir / program
    actual = shutil.which(program)
    pidfile = root / 'child-pids'
    prefix = f'#!/bin/bash\nprintf "%s %s\\n" "$PPID" "$$" > "{pidfile}"\n'
    if program == 'ffmpeg':
        wrapper.write_text(prefix + f'exec {actual} -re "$@"\n')
    else:
        fifo = root / 'blocked-input.fifo'
        os.mkfifo(fifo)
        wrapper.write_text(prefix + f'exec {actual} -v error -f mpegts "{fifo}"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv('PATH', str(bindir) + os.pathsep + os.environ['PATH'])
    worker = subprocess.Popen([sys.executable, str(runner), '--compress-pending'])
    observed = []

    def ready():
        if pidfile.exists():
            values = pidfile.read_text().split()
            if len(values) == 2:
                observed[:] = [int(x) for x in values]
                return True
        return False

    try:
        wait_until(ready)
        compressor, child = observed

        def actual_tool_running():
            try:
                return Path(os.readlink(f'/proc/{child}/exe')).name == program
            except OSError:
                return False

        wait_until(actual_tool_running)
        assert alive(child)
        os.kill(worker.pid if victim == 'worker' else compressor, signal.SIGKILL)
        wait_until(lambda: not alive(compressor) and not alive(child))
        worker.wait(timeout=10)
        for lock in module.paths()[1:]:
            with module.exclusive_lock(lock):
                pass
        assert video.read_bytes() == before
        assert not list(session.glob('*_analysis_180MB.mp4'))
        assert (session / '.analysis-pending').exists()
    finally:
        for pid in reversed(observed):
            if alive(pid):
                os.kill(pid, signal.SIGKILL)
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=10)


def test_stop_group_after_leader_exit(tmp_path):
    """Regression for the exited-leader/live-child counterexample."""
    childfile = tmp_path / 'pid'
    proc = subprocess.Popen(
        [sys.executable, '-c',
         'import subprocess,sys; from pathlib import Path; '
         'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); '
         f'Path({str(childfile)!r}).write_text(str(p.pid))'],
        start_new_session=True,
    )
    try:
        wait_until(lambda: childfile.exists() and module.child_exited(proc))
        pid = int(childfile.read_text())
        assert alive(pid)
        module.stop_group(proc)
        wait_until(lambda: not alive(pid))
    finally:
        if childfile.exists():
            pid = int(childfile.read_text())
            if alive(pid):
                os.kill(pid, signal.SIGKILL)
        if proc.poll() is None:
            module.stop_group(proc)
