"""Invalid-state deduplication preserves the strongest safety reason."""

from types import SimpleNamespace

from ar_reference_planner.request_node import ReferencePathRequestNode


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def fake_node():
    publisher = Publisher()
    state_publisher = Publisher()
    logs = []
    fake = SimpleNamespace(
        _available=False,
        _unavailable_reason=None,
        _invalid_published_total=0,
        _invalid_suppressed_total=0,
        _map_frame='map',
        _publisher=publisher,
        _state_publisher=state_publisher,
        _follower_state=None,
        _generation=0,
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(
                to_msg=lambda: SimpleNamespace(sec=1, nanosec=0)
            )
        ),
        get_logger=lambda: SimpleNamespace(warning=logs.append),
        _publish_state=lambda **kwargs: state_publisher.publish(kwargs),
        _invalid_reason_priority=ReferencePathRequestNode._invalid_reason_priority,
    )
    return fake, publisher, state_publisher, logs


def test_geometry_mismatch_is_not_replaced_by_follower_noise():
    fake, paths, states, logs = fake_node()
    ReferencePathRequestNode._invalidate(
        fake, 'keepout_not_ready reason=geometry_mismatch actual=A expected=B'
    )
    ReferencePathRequestNode._invalidate(
        fake, 'follower_state_unavailable reason=stale_state age_sec=3.0'
    )
    ReferencePathRequestNode._invalidate(
        fake, 'keepout_not_ready reason=geometry_mismatch actual=A expected=B'
    )

    assert len(paths.messages) == 1
    assert len(states.messages) == 1
    assert len(logs) == 1
    assert fake._invalid_published_total == 1
    assert fake._invalid_suppressed_total == 2
    assert fake._unavailable_reason.startswith('keepout_not_ready reason=')


def test_valid_result_can_clear_priority_and_next_invalid_is_immediate():
    fake, paths, states, _ = fake_node()
    ReferencePathRequestNode._invalidate(
        fake, 'keepout_not_ready reason=map_content_mismatch'
    )
    # Mirrors _tick once the environment gate is ready; validity is still
    # false until a successful result is published.
    fake._unavailable_reason = None
    ReferencePathRequestNode._invalidate(
        fake, 'follower_state_unavailable reason=waiting_for_state'
    )
    assert len(paths.messages) == 2
    assert len(states.messages) == 2
