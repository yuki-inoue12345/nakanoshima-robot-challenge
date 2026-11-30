from types import SimpleNamespace
import threading

import numpy as np
import pytest
from sensor_msgs.msg import Image

from ar_path_viewer.pipeline_metrics import StageMetrics
from ar_path_viewer.ros_image_source import RosLatestImageSource


class _Clock:
    def __init__(self, seconds=100.0):
        self.seconds = float(seconds)

    def now(self):
        return SimpleNamespace(nanoseconds=int(self.seconds * 1e9))


class _Node:
    def __init__(self):
        self.clock = _Clock()
        self.callback = None

    def create_subscription(self, _type, _topic, callback, _qos, **_kwargs):
        self.callback = callback
        return object()

    def destroy_subscription(self, _subscription):
        pass

    def get_clock(self):
        return self.clock


def _image(value, stamp=99.98):
    msg = Image()
    msg.header.stamp.sec = int(stamp)
    msg.header.stamp.nanosec = int((stamp - int(stamp)) * 1e9)
    msg.header.frame_id = 'koko_c920_v4l2_soe'
    msg.height = 2
    msg.width = 3
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = 9
    msg.data = np.full((2, 3, 3), value, dtype=np.uint8).tobytes()
    return msg


def test_ros_latest_metrics_preserve_latest_pixels_and_matching_timestamp():
    node = _Node()
    source = RosLatestImageSource(node, '/camera', 3, 2)
    node.callback(_image(10, 99.96))
    node.callback(_image(20, 99.98))

    output = source.read()
    metrics = source.last_read_metrics

    assert np.all(output == 20)
    assert source.frame_timestamp_monotonic is not None
    assert source.frame_timestamp_kind == 'v4l2_monotonic_soe'
    assert metrics.received_total == 2
    assert metrics.accepted_total == 2
    assert metrics.overwritten_total == 1
    assert metrics.consumed_total == 2
    assert metrics.sequence == 2
    assert abs(metrics.transport_age_sec - 0.02) < 1e-6
    assert abs(metrics.source_interval_sec - 0.02) < 1e-6
    assert metrics.callback_copy_duration_sec == 0.0
    assert metrics.consumer_copy_duration_sec >= 0.0


def test_ros_latest_transfers_owned_pixels_without_reusing_or_mixing_stamp():
    node = _Node()
    source = RosLatestImageSource(node, '/camera', 3, 2)
    node.callback(_image(31, 99.96))

    first = source.read()
    first_stamp = source.frame_timestamp_monotonic
    assert np.all(first == 31)
    assert source.read() is None

    # Mutating the consumed private copy is safe: the next ROS message keeps
    # its own buffer in the latest slot, and its SOE time stays paired.
    first[:] = 255
    node.callback(_image(72, 99.98))
    second = source.read()
    second_stamp = source.frame_timestamp_monotonic

    assert np.all(second == 72)
    assert second_stamp is not None and first_stamp is not None
    assert second_stamp > first_stamp


def test_ros_latest_consumer_pixels_stay_owned_while_producer_overwrites():
    """A held consumer frame must not alias a later callback buffer.

    The producer is deliberately allowed to overwrite the latest-only slot
    while the consumer repeatedly reads the already transferred ndarray.  A
    missing ownership copy or a split image/timestamp update makes this test
    observe torn pixels or a mismatched final stamp.
    """
    node = _Node()
    source = RosLatestImageSource(node, '/camera', 3, 2)
    node.callback(_image(17, 99.90))
    held = source.read()
    held_stamp = source.frame_timestamp_monotonic
    start = threading.Event()

    def produce():
        start.wait(timeout=1.0)
        for index in range(1, 201):
            node.callback(_image(index % 256, 99.90 + index * 0.0004))

    producer = threading.Thread(target=produce)
    producer.start()
    start.set()
    while producer.is_alive():
        assert np.all(held == 17)
    producer.join(timeout=1.0)
    assert not producer.is_alive()

    latest = source.read()
    latest_stamp = source.frame_timestamp_monotonic
    assert np.all(held == 17)
    assert np.all(latest == 200)
    assert held_stamp is not None and latest_stamp is not None
    assert latest_stamp > held_stamp
    assert source.last_read_metrics.sequence == 201
    assert source.last_read_metrics.overwritten_total == 199


def test_ros_latest_defers_pixel_copy_out_of_camera_callback():
    """DDS callback retains a buffer; the consumer receives an owned copy."""
    node = _Node()
    source = RosLatestImageSource(node, '/camera', 3, 2)
    message = _image(41, 99.98)

    node.callback(message)
    output = source.read()

    assert source.last_read_metrics.callback_copy_duration_sec == 0.0
    assert output.flags.owndata
    output[:] = 99
    assert bytes(message.data) == bytes(_image(41, 99.98).data)


def test_ros_latest_30hz_load_stays_bounded_and_keeps_timestamp_pairing():
    """A slower consumer drops old frames instead of building a backlog."""
    node = _Node()
    source = RosLatestImageSource(node, '/camera', 3, 2)
    reads = 0

    # Thirty seconds of synthetic 30 Hz input, consumed at 10 Hz.  Updating
    # the fake ROS clock keeps each SOE stamp independently fresh.
    for index in range(900):
        stamp = 100.0 + index / 30.0
        node.clock.seconds = stamp + 0.01
        node.callback(_image(index % 256, stamp))
        if index % 3 == 2:
            output = source.read()
            metrics = source.last_read_metrics
            reads += 1
            assert np.all(output == index % 256)
            assert metrics.sequence == index + 1
            assert metrics.transport_age_sec == pytest.approx(0.01, abs=1e-6)

    assert reads == 300
    assert source.last_read_metrics.received_total == 900
    assert source.last_read_metrics.consumed_total == 900
    assert source.last_read_metrics.overwritten_total == 600
    assert source.read() is None


def test_ros_latest_rejects_unverified_timestamp_for_ar_but_keeps_preview():
    node = _Node()
    source = RosLatestImageSource(node, '/camera', 3, 2)
    msg = _image(42)
    msg.header.frame_id = 'not_verified'
    node.callback(msg)

    assert np.all(source.read() == 42)
    assert source.frame_timestamp_monotonic is None
    assert source.last_read_metrics.transport_age_sec is None


def test_ros_latest_metrics_can_be_disabled_without_changing_pixels_or_stamp():
    node = _Node()
    source = RosLatestImageSource(
        node, '/camera', 3, 2, metrics_enabled=False)
    node.callback(_image(77))
    assert np.all(source.read() == 77)
    assert source.frame_timestamp_monotonic is not None
    assert source.frame_timestamp_kind == 'v4l2_monotonic_soe'
    assert source.last_read_metrics is None


def test_stage_metrics_disabled_has_no_samples_and_enabled_is_bounded():
    disabled = StageMetrics(enabled=False, max_samples=20)
    for _ in range(100):
        disabled.count('frames')
        disabled.observe('duration', 0.001)
    assert disabled.snapshot()['counters'] == {}
    assert disabled.snapshot()['samples'] == {}

    enabled = StageMetrics(max_samples=20)
    for value in range(100):
        enabled.count('frames')
        enabled.observe('duration', value / 1000.0)
    result = enabled.snapshot()
    assert result['counters']['frames'] == 100
    assert result['samples']['duration']['count'] <= 20
    assert result['samples']['duration']['p95'] > 0.0


def test_metrics_do_not_retain_image_objects():
    metrics = StageMetrics()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    metrics.count('received')
    metrics.observe('copy_sec', 0.001)
    del frame
    snapshot = metrics.snapshot()
    assert set(snapshot) == {'interval_sec', 'counters', 'rates', 'samples'}
    assert snapshot['counters']['received'] == 1


def test_live_counter_snapshot_distinguishes_consumed_frames_from_generation():
    node = _Node()
    source = RosLatestImageSource(node, '/camera', 3, 2)
    node.callback(_image(1, 99.95))
    node.callback(_image(2, 99.96))
    source.read()
    node.callback(_image(3, 99.97))
    source.read()
    _, received, accepted, consumed, overwritten = source.counter_snapshot()
    assert (received, accepted, consumed, overwritten) == (3, 3, 2, 1)
    assert source.last_read_metrics.callback_to_consumer_sec >= 0.0
