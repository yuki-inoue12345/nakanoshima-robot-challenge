"""Crash-tolerant fragmented MP4 sink backed by an FFmpeg subprocess."""

from __future__ import annotations

from collections import deque
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np


class FragmentedMp4Writer:
    """OpenCV-like frame sink that commits a playable MP4 every fragment.

    ``empty_moov`` writes the track description at startup. One-second
    keyframes and ``frag_keyframe`` make each completed fragment usable without
    a final trailer. Periodic ``fsync`` is separate: it limits exposure to the
    OS page cache during sudden power loss, on the background writer thread.
    """

    backend_name = "ffmpeg_fragmented_mp4"

    def __init__(
        self,
        path: str | Path,
        fps: float,
        frame_size: tuple[int, int],
        *,
        ffmpeg_binary: str = "ffmpeg",
        fragment_duration_sec: float = 1.0,
        fsync_interval_sec: float = 2.0,
        shutdown_timeout_sec: float = 3.0,
        bitrate_bps: int = 3_000_000,
        clock=time.monotonic,
    ) -> None:
        self.path = Path(path).expanduser()
        self.fps = float(fps)
        self.width, self.height = map(int, frame_size)
        self.fragment_duration_sec = float(fragment_duration_sec)
        self.fsync_interval_sec = float(fsync_interval_sec)
        self.shutdown_timeout_sec = float(shutdown_timeout_sec)
        self.bitrate_bps = int(bitrate_bps)
        self._clock = clock
        self._lock = threading.Lock()
        self._released = False
        self._returncode = None
        self._finalized = False
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._fsync_count = 0
        self._directory_sync_status = "pending"
        self._fsync_durations: deque[float] = deque(maxlen=100)
        self._last_fsync_monotonic = float(clock())

        self._validate()
        executable = shutil.which(ffmpeg_binary)
        if executable is None:
            raise FileNotFoundError(
                f"FFmpeg executable is unavailable: {ffmpeg_binary!r}"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fragment_us = max(100_000, int(round(
            self.fragment_duration_sec * 1_000_000.0
        )))
        keyframe_interval = max(1, int(round(
            self.fps * self.fragment_duration_sec
        )))
        command = [
            executable,
            "-hide_banner", "-loglevel", "warning", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s:v", f"{self.width}x{self.height}",
            "-r", f"{self.fps:.9g}", "-i", "pipe:0", "-an",
            # Preserve the established MPEG-4 Part 2 / mp4v contract.
            "-c:v", "mpeg4", "-tag:v", "mp4v",
            "-b:v", str(self.bitrate_bps), "-g", str(keyframe_interval),
            "-bf", "0", "-pix_fmt", "yuv420p", "-threads", "1",
            "-movflags", "+empty_moov+default_base_moof+frag_keyframe",
            "-frag_duration", str(fragment_us),
            "-min_frag_duration", str(max(1, fragment_us - 100_000)),
            "-flush_packets", "1", "-f", "mp4", "-n", str(self.path),
        ]
        # No separate process group: normal terminal shutdown can signal both.
        # If Viewer alone dies, closing its sole stdin pipe makes FFmpeg exit.
        # A machine power loss relies only on already committed fragments.
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="ar-video-ffmpeg-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

    def _validate(self) -> None:
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("fragmented recording destination must end in .mp4")
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError("video FPS must be finite and positive")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("video frame size must be positive")
        if self.width % 2 or self.height % 2:
            raise ValueError("yuv420p recording requires even frame dimensions")
        if (not math.isfinite(self.fragment_duration_sec)
                or self.fragment_duration_sec < 0.1):
            raise ValueError("fragment duration must be at least 0.1 seconds")
        if (not math.isfinite(self.fsync_interval_sec)
                or self.fsync_interval_sec < 0.0):
            raise ValueError("fsync interval must be finite and non-negative")
        if (not math.isfinite(self.shutdown_timeout_sec)
                or self.shutdown_timeout_sec <= 0.0):
            raise ValueError("shutdown timeout must be finite and positive")
        if not 100_000 <= self.bitrate_bps <= 100_000_000:
            raise ValueError("MPEG-4 bitrate must be in [100000, 100000000]")

    def _drain_stderr(self) -> None:
        stream = self._process.stderr
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    with self._lock:
                        self._stderr_tail.append(line)
        finally:
            stream.close()

    def isOpened(self) -> bool:  # OpenCV-compatible spelling
        with self._lock:
            return not self._released and self._process.poll() is None

    def write(self, frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("video frame must be a NumPy array")
        if frame.dtype != np.uint8 or frame.shape != (
            self.height, self.width, 3
        ):
            raise ValueError(
                "video frame must be uint8 BGR with shape "
                f"({self.height}, {self.width}, 3)"
            )
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        with self._lock:
            if self._released:
                raise RuntimeError("video writer is already released")
            returncode = self._process.poll()
            stdin = self._process.stdin
        if returncode is not None or stdin is None:
            raise RuntimeError(self._failure_message(returncode))
        try:
            remaining = memoryview(frame).cast("B")
            while remaining:
                written = stdin.write(remaining)
                if written is None or written <= 0:
                    raise BrokenPipeError("FFmpeg stdin accepted zero bytes")
                remaining = remaining[written:]
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise RuntimeError(
                self._failure_message(self._process.poll())
            ) from exc
        self._sync_if_due()

    def _sync_if_due(self, *, force: bool = False, sync_directory: bool = True) -> None:
        if self.fsync_interval_sec == 0.0 and not force:
            return
        now = float(self._clock())
        if (not force and self.directory_sync_status != "pending" and
                now - self._last_fsync_monotonic < self.fsync_interval_sec):
            return
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            return
        started = float(self._clock())
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if sync_directory and self.directory_sync_status == "pending":
            # Persist the new directory entry after syncing the file. Normal
            # writes/release run in the existing asynchronous recording worker.
            # Do not stop a valid recording if directory fsync is unsupported.
            try:
                directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
                status = "synced"
            except OSError as exc:
                status = f"failed_errno_{exc.errno}"
            with self._lock:
                self._directory_sync_status = status
        duration = max(0.0, float(self._clock()) - started)
        with self._lock:
            self._last_fsync_monotonic = now
            self._fsync_count += 1
            self._fsync_durations.append(duration)

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            stdin = self._process.stdin
        if stdin is not None:
            try:
                stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
        timed_out = False
        try:
            returncode = self._process.wait(timeout=self.shutdown_timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._process.terminate()
            try:
                returncode = self._process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                returncode = self._process.wait(timeout=1.0)
        self._stderr_thread.join(timeout=1.0)
        self._sync_if_due(force=True)
        with self._lock:
            self._returncode = returncode
        if timed_out:
            raise TimeoutError(
                "FFmpeg recording finalization exceeded "
                f"{self.shutdown_timeout_sec:.1f}s"
            )
        if returncode != 0:
            raise RuntimeError(self._failure_message(returncode))
        self._validate_finalized_file()
        with self._lock:
            self._finalized = True

    def _validate_finalized_file(self) -> None:
        try:
            with self.path.open("rb") as stream:
                header = stream.read(256 * 1024)
        except OSError as exc:
            raise RuntimeError(
                f"recording output cannot be read after FFmpeg exit: {exc}"
            ) from exc
        missing = [
            atom.decode("ascii") for atom in (b"ftyp", b"moov", b"moof")
            if atom not in header
        ]
        if missing:
            raise RuntimeError(
                "recording output lacks finalized fragmented MP4 atoms: "
                + ",".join(missing)
            )

    def abort(self) -> None:
        """Bound a wedged shutdown by stopping only this writer's FFmpeg."""
        with self._lock:
            stdin = self._process.stdin
            running = self._process.poll() is None
        if running:
            self._process.kill()
            try:
                self._process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        if stdin is not None:
            try:
                stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
        self._stderr_thread.join(timeout=1.0)
        # Emergency abort may run on the caller thread. Do not add directory
        # I/O there; the normal worker release path owns that operation.
        self._sync_if_due(force=True, sync_directory=False)

    def _failure_message(self, returncode) -> str:
        with self._lock:
            tail = " | ".join(self._stderr_tail)
        detail = f": {tail}" if tail else ""
        return f"FFmpeg fragmented MP4 writer exited code={returncode}{detail}"

    @property
    def process_pid(self) -> int:
        return int(self._process.pid)

    @property
    def returncode(self):
        with self._lock:
            return self._returncode

    @property
    def finalized(self) -> bool:
        with self._lock:
            return self._finalized

    @property
    def fsync_count(self) -> int:
        with self._lock:
            return self._fsync_count

    @property
    def directory_sync_status(self) -> str:
        with self._lock:
            return self._directory_sync_status

    @property
    def max_fsync_duration_sec(self) -> float:
        with self._lock:
            values = tuple(self._fsync_durations)
        return 0.0 if not values else max(values)

    @property
    def stderr_tail(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._stderr_tail)
