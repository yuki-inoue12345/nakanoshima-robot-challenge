"""Shared C920 transport contracts; no ROS or physical camera needed."""
from contextlib import ExitStack
import fcntl
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ar_path_viewer.shared_image_source import (
    HEADER_SIZE, SharedFrameWriter, SharedLatestImageSource, slot_paths,
)


@pytest.fixture
def pair(tmp_path):
    path = tmp_path / 'frame.bin'
    for name in slot_paths(path):
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.ftruncate(fd, HEADER_SIZE + 4*3*3)
        os.close(fd)
    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=time.time_ns()))
    node = SimpleNamespace(get_clock=lambda: clock)
    writer = SharedFrameWriter(path, 4, 3)
    reader = SharedLatestImageSource(node, path, 4, 3)
    try:
        yield path, writer, reader
    finally:
        reader.close()
        writer.close()


def frame(value):
    return np.full((3, 4, 3), value, dtype=np.uint8)


def test_latest_private_pixels_and_original_stamp(pair):
    _, w, r = pair
    assert r.read() is None and r.temporary_empty
    assert w.write(frame(11), time.time_ns()-20_000_000, True)
    a = r.read()
    assert np.all(a == 11) and a.flags.writeable
    assert r.frame_timestamp_kind == 'v4l2_monotonic_soe'
    assert .015 < time.monotonic()-r.frame_timestamp_monotonic < .15
    assert r.read() is None
    w.write(frame(22), time.time_ns()-10_000_000, True)
    w.write(frame(33), time.time_ns()-9_000_000, True)
    assert np.all(r.read() == 33) and np.all(a == 11)
    assert r.last_read_metrics.sequence_gap == 1
    assert r.counter_snapshot()[3] == 2


def test_invalid_stamp_keeps_pixels_but_never_verifies(pair):
    _, w, r = pair
    w.write(frame(1), time.time_ns()-20_000_000, False)
    assert np.all(r.read() == 1)
    assert r.frame_timestamp_monotonic is None and r.frame_timestamp_kind == ''
    w.write(frame(2), time.time_ns()-900_000_000, True)
    assert np.all(r.read() == 2)
    assert r.frame_timestamp_monotonic is None


def test_out_of_order_stamp_not_verified(pair):
    _, w, r = pair
    stamp = time.time_ns()-10_000_000
    w.write(frame(1), stamp, True)
    assert r.read() is not None
    w.write(frame(2), stamp-1, True)
    assert r.read() is not None and r.frame_timestamp_monotonic is None


def test_nonblocking_writer_and_reader(pair):
    path, w, r = pair
    with ExitStack() as stack:
        for name in slot_paths(path):
            lock = stack.enter_context(open(name, 'r+b'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.monotonic()
        assert w.write(frame(1), time.time_ns(), True) is False
        assert r.read() is None
        assert time.monotonic()-start < .1
    assert w.lock_skips == 1
    assert w.write(frame(2), time.time_ns(), True)
    assert np.all(r.read() == 2)


def test_corrupt_or_uncommitted_frame_is_not_displayed(pair):
    path, w, r = pair
    w.write(frame(1), time.time_ns(), True)
    with path.open('r+b') as f:
        f.seek(HEADER_SIZE)
        f.write(b'\xff')
    assert r.read() is None
    assert r.counter_snapshot()[2] == 0
    w.write(frame(2), time.time_ns(), True)
    with open(slot_paths(path)[1], 'r+b') as f:
        f.write(b'\0'*8)
    assert r.read() is None
    w.write(frame(3), time.time_ns(), True)
    assert np.all(r.read() == 3)


def test_disconnect_stale_frame_and_idempotent_close(pair):
    _, w, r = pair
    w.write(frame(1), time.time_ns(), True)
    w.close()
    time.sleep(.65)
    assert r.read() is None and not r.temporary_empty
    r.close()
    assert r.read() is None and not r.temporary_empty


def test_reject_wrong_dimensions_and_public_file(pair):
    path, w, r = pair
    assert not w.write(np.zeros((1, 1, 3), np.uint8), time.time_ns(), True)
    with pytest.raises(ValueError):
        SharedFrameWriter(path, 640, 480)
    path.chmod(0o644)
    with pytest.raises(ValueError):
        SharedFrameWriter(path, 4, 3)


@pytest.mark.parametrize('held', [0, 1, 2])
def test_single_held_slot_never_drops_writer_frames(pair, held):
    path, w, r = pair
    with open(slot_paths(path)[held], 'r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for value in range(1, 40):
            assert w.write(frame(value), time.time_ns(), True)
            assert np.all(r.read() == value)
        assert w.written == 39 and w.lock_skips == 0
    assert r.read() is None


def test_two_held_slots_still_allow_delivery(pair):
    path, w, r = pair
    with ExitStack() as stack:
        for name in slot_paths(path)[:2]:
            lock = stack.enter_context(open(name, 'r+b'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for value in range(1, 10):
            assert w.write(frame(value), time.time_ns(), True)
            assert np.all(r.read() == value)
    assert w.lock_skips == 0


def test_old_slots_are_not_replayed_after_newest(pair):
    path, w, r = pair
    for value in (1, 2, 3):
        assert w.write(frame(value), time.time_ns(), True)
    assert np.all(r.read() == 3)
    with open(slot_paths(path)[2], 'r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert r.read() is None
    assert r.read() is None


def test_hardlinked_slots_rejected(pair):
    path, _, _ = pair
    alias = slot_paths(path)[1]
    os.unlink(alias)
    os.link(path, alias)
    with pytest.raises(ValueError, match='distinct files'):
        SharedFrameWriter(path, 4, 3)
