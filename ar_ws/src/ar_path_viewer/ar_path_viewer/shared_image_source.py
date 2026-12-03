"""Session-local, latest-only C920 transport. No camera or ROS publisher here."""
from dataclasses import dataclass
import fcntl
import mmap
import os
import stat
import struct
import time
import zlib

import numpy as np


ENV_PATH = 'KOKO_NAVI_SHM_FRAME_FILE'
HEADER_SIZE = 64
MAGIC = b'KOKOSHM1'
# magic, generation, handoff monotonic ns, original ROS stamp ns, dimensions,
# verified SOE flag, CRC32. All fields committed under the same file lock.
HEADER = struct.Struct('<8sQQqIIII')


def _open_mapping(path, width, height, writable):
    size = HEADER_SIZE + width * height * 3
    fd = os.open(path, (os.O_RDWR if writable else os.O_RDONLY)
                 | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_size != size):
            raise ValueError('invalid private shared camera frame file')
        mapping = mmap.mmap(fd, size, access=(mmap.ACCESS_WRITE if writable
                                            else mmap.ACCESS_READ))
        return fd, mapping
    except BaseException:
        os.close(fd)
        raise


class SharedFrameWriter:
    """One owner writes; never waits for the reader or replays old frames."""

    def __init__(self, path, width, height):
        self.width, self.height = int(width), int(height)
        self._fd, self._map = _open_mapping(path, self.width, self.height, True)
        self.sequence = 0
        self.written = 0
        self.lock_skips = 0
        self.errors = 0
        self._closed = False

    def write(self, frame, stamp_ns, verified):
        if self._closed:
            return False
        self.sequence += 1
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.shape != (self.height, self.width, 3)
                or not frame.flags.c_contiguous or int(stamp_ns) <= 0):
            self.errors += 1
            return False
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock_skips += 1
            return False
        try:
            # Invalidate first: abrupt owner death cannot commit torn pixels.
            self._map[:8] = b'\0' * 8
            pixels = memoryview(frame).cast('B')
            crc = zlib.crc32(pixels)
            self._map[HEADER_SIZE:] = pixels
            HEADER.pack_into(self._map, 0, MAGIC, self.sequence,
                             time.monotonic_ns(), int(stamp_ns), self.width,
                             self.height, int(bool(verified)), crc)
            self.written += 1
            return True
        finally:
            fcntl.flock(self._fd, fcntl.LOCK_UN)

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._map.close()
            finally:
                os.close(self._fd)


@dataclass(frozen=True)
class SharedReadMetrics:
    frame_timestamp_monotonic_sec: float | None
    transport_age_sec: float | None
    source_interval_sec: float | None
    read_duration_sec: float
    consumer_copy_duration_sec: float
    callback_to_consumer_sec: float
    sequence: int
    sequence_gap: int
    received_total: int
    accepted_total: int
    rejected_total: int
    consumed_total: int
    source_gap_total: int
    capture_total: int
    capture_rate_reason: str = 'shared_memory_v4l2_timestamp'
    requested_capture_fps: float | None = None
    effective_capture_fps: float | None = None


class SharedLatestImageSource:
    """Read-only private frame copy; preserves the ROS image timing contract."""

    capture_rate_reason = 'shared_memory_v4l2_timestamp'
    requested_capture_fps = None
    effective_capture_fps = None
    worker_alive = False

    def __init__(self, node, path, width, height, *, max_age_sec=.45,
                 metrics_enabled=True):
        self._node = node
        self._width, self._height = int(width), int(height)
        self._max_age = float(max_age_sec)
        if not .05 <= self._max_age <= 1.0:
            raise ValueError('invalid shared camera max frame age')
        self._fd, self._map = _open_mapping(path, self._width, self._height, False)
        self._closed = False
        self._metrics_enabled = bool(metrics_enabled)
        self._last_seen = 0
        self._last_ros_stamp = None
        self._received = self._accepted = self._rejected = self._gaps = 0
        self._last_good = time.monotonic()
        self.frame_timestamp_monotonic = None
        self.frame_timestamp_kind = ''
        self.last_read_metrics = None

    @property
    def temporary_empty(self):
        return not self._closed and time.monotonic() - self._last_good <= .6

    def read(self):
        started = time.monotonic()
        self.frame_timestamp_monotonic = None
        self.frame_timestamp_kind = ''
        self.last_read_metrics = None
        if self._closed:
            return None
        try:
            fcntl.flock(self._fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        try:
            magic, seq, sent, stamp, w, h, verified, crc = HEADER.unpack_from(self._map)
            if magic != MAGIC or seq <= self._last_seen:
                return None
            gap = max(0, seq-self._last_seen-1) if self._last_seen else 0
            self._last_seen = seq
            self._received += 1
            self._gaps += gap
            handoff_age = (time.monotonic_ns()-sent)/1e9
            if ((w, h) != (self._width, self._height) or verified not in (0, 1)
                    or stamp <= 0 or not 0 <= handoff_age <= self._max_age):
                self._rejected += 1
                return None
            # Private bytes under lock. CRC and writable ndarray copy outside.
            copy_start = time.monotonic()
            pixels = self._map[HEADER_SIZE:]
        finally:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        if zlib.crc32(pixels) != crc:
            self._rejected += 1
            return None
        output = np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, 3).copy()
        copy_duration = time.monotonic()-copy_start
        recv_mono = time.monotonic()
        recv_ros_ns = self._node.get_clock().now().nanoseconds
        age = (recv_ros_ns-stamp)/1e9
        ordered = self._last_ros_stamp is None or stamp > self._last_ros_stamp
        usable = bool(verified and ordered and 0 <= age <= self._max_age)
        interval = ((stamp-self._last_ros_stamp)/1e9
                    if usable and self._last_ros_stamp is not None else None)
        if usable:
            self._last_ros_stamp = stamp
            self.frame_timestamp_monotonic = recv_mono-age
            self.frame_timestamp_kind = 'v4l2_monotonic_soe'
        # As with ROS: unverified SOE can show raw pixels but cannot enable AR.
        self._accepted += 1
        self._last_good = recv_mono
        if self._metrics_enabled:
            self.last_read_metrics = SharedReadMetrics(
                self.frame_timestamp_monotonic, age if usable else None,
                interval, time.monotonic()-started, copy_duration, handoff_age,
                seq, gap, self._received, self._accepted, self._rejected,
                self._accepted, self._gaps, seq,
            )
        return output

    def counter_snapshot(self):
        # Legacy diagnostic names say ros_callback; startup and per-frame logs
        # identify shared mode. These counts are observations by the reader,
        # not DDS receives. Missing generations are separately reported.
        if not self._metrics_enabled:
            return None
        return (time.monotonic(), self._received, self._accepted,
                self._accepted, 0)

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._map.close()
            finally:
                os.close(self._fd)
