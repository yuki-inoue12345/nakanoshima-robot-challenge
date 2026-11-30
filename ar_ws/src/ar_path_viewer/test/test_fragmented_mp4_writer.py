import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import stat
import threading
import sys
import time

import cv2
import numpy as np
import pytest

from ar_path_viewer.async_video_writer import AsyncPacedVideoWriter
from ar_path_viewer.fragmented_mp4_writer import FragmentedMp4Writer


FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
requires_ffmpeg = pytest.mark.skipif(
    not FFMPEG or not FFPROBE, reason="FFmpeg tools are unavailable"
)


def _probe(path: Path) -> dict:
    completed = subprocess.run(
        [
            FFPROBE, "-v", "error", "-show_streams", "-show_format",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return json.loads(completed.stdout)


def _decode_all(path: Path) -> None:
    subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-f", "null", "-"],
        check=True,
        capture_output=True,
        timeout=15,
    )


@requires_ffmpeg
@pytest.mark.parametrize("fps", (20.0, 30.0))
@pytest.mark.parametrize("bitrate", (1500000, 3000000))
def test_fragmented_mp4_normal_release_is_playable_and_idempotent(tmp_path, fps, bitrate):
    destination = tmp_path / f"normal_{int(fps)}fps.mp4"
    sink = FragmentedMp4Writer(
        destination, fps, (64, 48), fragment_duration_sec=0.5,
        fsync_interval_sec=0.25, bitrate_bps=bitrate,
    )
    writer = AsyncPacedVideoWriter(sink, fps)
    started = time.monotonic()
    sequence = 0
    while time.monotonic() - started < 1.25:
        frame = np.full((48, 64, 3), sequence % 256, np.uint8)
        assert writer.write(frame)
        sequence += 1
        time.sleep(1.0 / fps)
    writer.release()
    writer.release()

    metadata = _probe(destination)
    stream = metadata["streams"][0]
    assert stream["codec_name"] == "mpeg4"
    assert stream["codec_tag_string"] == "mp4v"
    assert (stream["width"], stream["height"]) == (64, 48)
    assert float(metadata["format"]["duration"]) >= 1.0
    assert b"moov" in destination.read_bytes()
    assert b"moof" in destination.read_bytes()
    _decode_all(destination)
    assert writer.backend_name == "ffmpeg_fragmented_mp4"
    assert writer.fsync_count >= 1
    assert not writer.worker_alive
    assert sink.returncode == 0
    assert sink.finalized


@requires_ffmpeg
@pytest.mark.parametrize("bitrate", (1500000, 3000000))
def test_sigkill_of_viewer_and_encoder_keeps_completed_fragments_playable(tmp_path, bitrate):
    """No Python finally/release and no FFmpeg trailer may run in this test."""
    destination = tmp_path / "sigkill.mp4"
    helper = tmp_path / "abrupt_writer.py"
    helper.write_text(
        """
import sys, time
import numpy as np
from ar_path_viewer.fragmented_mp4_writer import FragmentedMp4Writer
sink = FragmentedMp4Writer(sys.argv[1], 30.0, (160, 120),
                           fragment_duration_sec=1.0,
                           fsync_interval_sec=0.5,
                           bitrate_bps=int(sys.argv[2]))
print(f'READY {sink.process_pid} {sink.bitrate_bps}', flush=True)
started = time.monotonic()
index = 0
while True:
    frame = np.full((120, 160, 3), index % 256, np.uint8)
    sink.write(frame)
    index += 1
    time.sleep(max(0.0, started + index / 30.0 - time.monotonic()))
""",
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [sys.executable, str(helper), str(destination), str(bitrate)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    ready = process.stdout.readline().strip()
    assert ready.startswith("READY ")
    _, pid_text, bitrate_text = ready.split()
    assert int(bitrate_text) == bitrate
    encoder_pid = int(pid_text)
    time.sleep(3.4)
    encoder_group = os.getpgid(encoder_pid)
    os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)
    assert process.returncode == -signal.SIGKILL
    assert encoder_group == process.pid
    # SIGKILL reaches the group, but the two processes need not exit together.
    # Wait for FFmpeg to exit before inspecting the completed fragments.
    process_state = Path(f"/proc/{encoder_pid}/stat")
    deadline = time.monotonic() + 3.0
    while True:
        try:
            state = process_state.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            break
        if state == "Z":
            break
        assert time.monotonic() < deadline, f"FFmpeg did not exit: state={state}"
        time.sleep(0.02)

    metadata = _probe(destination)
    duration = float(metadata["format"]["duration"])
    assert 1.0 <= duration <= 3.5
    assert 3.4 - duration <= 1.6
    assert b"moov" in destination.read_bytes()
    assert b"moof" in destination.read_bytes()
    _decode_all(destination)


@requires_ffmpeg
def test_sigkill_of_viewer_closes_pipe_and_encoder_does_not_keep_running(tmp_path):
    destination = tmp_path / "parent_sigkill.mp4"
    helper = tmp_path / "parent_writer.py"
    helper.write_text(
        """
import sys, time
import numpy as np
from ar_path_viewer.fragmented_mp4_writer import FragmentedMp4Writer
sink = FragmentedMp4Writer(sys.argv[1], 20.0, (64, 48),
                           fragment_duration_sec=0.5,
                           fsync_interval_sec=0.25)
print(f'READY {sink.process_pid}', flush=True)
started = time.monotonic(); index = 0
while True:
    sink.write(np.full((48, 64, 3), index % 256, np.uint8))
    index += 1
    time.sleep(max(0.0, started + index / 20.0 - time.monotonic()))
""",
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [sys.executable, str(helper), str(destination)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready = process.stdout.readline().strip()
    assert ready.startswith("READY ")
    encoder_pid = int(ready.split()[1])
    time.sleep(1.7)
    process.kill()
    process.wait(timeout=5)
    deadline = time.monotonic() + 3.0
    state = ""
    while time.monotonic() < deadline:
        stat = Path(f"/proc/{encoder_pid}/stat")
        if not stat.exists():
            break
        state = stat.read_text(encoding="utf-8").split()[2]
        if state == "Z":
            break
        time.sleep(0.02)
    assert not Path(f"/proc/{encoder_pid}/stat").exists() or state == "Z"
    assert float(_probe(destination)["format"]["duration"]) >= 1.0
    _decode_all(destination)


@requires_ffmpeg
@pytest.mark.parametrize("signal_name", ("SIGHUP", "SIGTERM", "SIGINT"))
def test_normal_process_signals_finalize_playable_recording(tmp_path, signal_name):
    destination = tmp_path / f"{signal_name.lower()}.mp4"
    helper = tmp_path / "signal_writer.py"
    helper.write_text(
        """
from types import SimpleNamespace
import sys, time
import numpy as np
from ar_path_viewer.fragmented_mp4_writer import FragmentedMp4Writer
from ar_path_viewer.viewer_node import (install_termination_signal_handlers,
                                        restore_termination_signal_handlers)
node = SimpleNamespace(_shutdown_requested=False)
previous = install_termination_signal_handlers(node)
writer = FragmentedMp4Writer(sys.argv[1], 20.0, (64, 48),
                             fragment_duration_sec=0.5,
                             fsync_interval_sec=0.25)
print('READY', flush=True)
started = time.monotonic(); index = 0
try:
    while not node._shutdown_requested:
        writer.write(np.full((48, 64, 3), index % 256, np.uint8))
        index += 1
        time.sleep(max(0.0, started + index / 20.0 - time.monotonic()))
except KeyboardInterrupt:
    pass
finally:
    writer.release()
    restore_termination_signal_handlers(previous)
""",
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [sys.executable, str(helper), str(destination)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout.readline().strip() == "READY"
    time.sleep(1.2)
    process.send_signal(getattr(signal, signal_name))
    _, stderr = process.communicate(timeout=8)
    assert process.returncode == 0, stderr
    assert float(_probe(destination)["format"]["duration"]) >= 1.0
    _decode_all(destination)


def test_fragmented_writer_rejects_missing_encoder_without_creating_video(tmp_path):
    destination = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError):
        FragmentedMp4Writer(
            destination, 30.0, (64, 48),
            ffmpeg_binary="definitely-not-a-real-ffmpeg-binary",
        )
    assert not destination.exists()


@requires_ffmpeg
def test_fragmented_writer_rejects_wrong_frame_without_killing_encoder(tmp_path):
    destination = tmp_path / "shape.mp4"
    writer = FragmentedMp4Writer(destination, 30.0, (64, 48))
    try:
        with pytest.raises(ValueError):
            writer.write(np.zeros((24, 32, 3), np.uint8))
        assert writer.isOpened()
        writer.write(np.zeros((48, 64, 3), np.uint8))
    finally:
        writer.release()
    _decode_all(destination)


@requires_ffmpeg
def test_opencv_can_read_fragmented_mp4_without_conversion(tmp_path):
    destination = tmp_path / "opencv.mp4"
    writer = FragmentedMp4Writer(
        destination, 20.0, (64, 48), fragment_duration_sec=0.5,
    )
    for value in range(30):
        writer.write(np.full((48, 64, 3), value, np.uint8))
    writer.release()
    capture = cv2.VideoCapture(str(destination))
    assert capture.isOpened()
    decoded = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        assert frame.shape == (48, 64, 3)
        decoded += 1
    capture.release()
    assert decoded == 30



@requires_ffmpeg
@pytest.mark.parametrize("directory_failure", (False, True))
def test_directory_fsync_once_after_file_on_recording_worker(tmp_path, monkeypatch, directory_failure):
    calls = []
    original = os.fsync
    main_thread = threading.get_ident()

    def observed(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        calls.append((directory, threading.get_ident()))
        if directory and directory_failure:
            raise OSError(22, "directory sync unsupported")
        return original(fd)

    monkeypatch.setattr(os, 'fsync', observed)
    destination = tmp_path / 'directory_sync.mp4'
    sink = FragmentedMp4Writer(destination, 20.0, (64, 48),
                               fsync_interval_sec=0.15, bitrate_bps=1500000)
    writer = AsyncPacedVideoWriter(sink, 20.0)
    started = time.monotonic()
    try:
        while time.monotonic() - started < 1.25:
            assert writer.write(np.zeros((48, 64, 3), np.uint8))
            time.sleep(0.05)
        assert writer.directory_sync_status == (
            'failed_errno_22' if directory_failure else 'synced')
    finally:
        writer.release()
    assert writer.finalized and not writer.error_reason
    assert len(calls) >= 3
    assert calls[0][0] is False and calls[1][0] is True
    assert sum(directory for directory, _ in calls) == 1
    assert all(thread != main_thread for _, thread in calls)
    _decode_all(destination)
