"""Regression for dropped reference planner lifecycle service replies."""
from types import SimpleNamespace

from ar_reference_planner import request_node
from ar_reference_planner.request_node import ReferencePathRequestNode
from lifecycle_msgs.msg import State


class Future:
    """Model a lost reply, cancellation callback, or delayed callback."""

    def __init__(self):
        self.callback = None
        self.cancelled = False
        self.state = State.PRIMARY_STATE_ACTIVE

    def add_done_callback(self, callback):
        """Store the actual production response handler."""
        self.callback = callback

    def cancel(self):
        """Exercise synchronous cancellation notification as well."""
        self.cancelled = True
        self.callback(self)

    def result(self):
        """Return a lifecycle response, or a transport error."""
        if self.cancelled:
            raise RuntimeError('cancelled')
        return SimpleNamespace(current_state=SimpleNamespace(id=self.state))

    def reply(self, state):
        """Deliver a response, even after logical retirement."""
        self.state = state
        self.callback(self)


class Client:
    """Lifecycle-only client with controllable availability."""

    def __init__(self):
        self.ready = True
        self.error = False
        self.futures = []

    def service_is_ready(self):
        """Return configured availability."""
        return self.ready

    def call_async(self, request):
        """Return one pending future or simulate a send error."""
        if self.error:
            raise RuntimeError('send error')
        future = Future()
        self.futures.append(future)
        return future


def model(monkeypatch):
    """Bind actual polling and response methods to an isolated model."""
    now = [100.0]
    monkeypatch.setattr(request_node, 'monotonic', lambda: now[0])
    invalid, warnings, cancelled = [], [], []
    node = SimpleNamespace(
        _planner_state_future=None, _last_planner_state_query=float('-inf'),
        _planner_active=False, _planner_state_client=Client(),
        _active_generation=None, _request_invalidated=None,
        _invalidate=invalid.append, _cancel_active_request=cancelled.append,
        get_logger=lambda: SimpleNamespace(warning=warnings.append),
    )
    for name in ('_query_planner_state', '_planner_state_response',
                 '_planner_state_unavailable'):
        setattr(node, name, getattr(ReferencePathRequestNode, name).__get__(node))
    return node, now, invalid, warnings, cancelled


def test_lost_reply_retries_and_old_callback_cannot_replace_new_query(monkeypatch):
    """Recover from the exact missing GetState response seen on Dec 4."""
    n, now, _, warnings, _ = model(monkeypatch)
    n._query_planner_state(now[0])
    old = n._planner_state_future
    now[0] += 3.4
    n._query_planner_state(now[0])
    assert n._planner_state_future is old
    now[0] += 0.2
    n._query_planner_state(now[0])
    current = n._planner_state_future
    assert old.cancelled and current is not old
    assert not n._planner_active
    old.reply(State.PRIMARY_STATE_ACTIVE)
    assert n._planner_state_future is current and not n._planner_active
    current.reply(State.PRIMARY_STATE_ACTIVE)
    assert n._planner_active and n._planner_state_future is None
    old.reply(State.PRIMARY_STATE_INACTIVE)
    assert n._planner_active
    assert 'reference_planner_state_query_timeout' in warnings


def test_timeout_invalidates_inflight_plan_without_releasing_ownership(monkeypatch):
    """No old plan can become valid after lifecycle evidence is lost."""
    n, now, invalid, _, cancelled = model(monkeypatch)
    n._query_planner_state(now[0])
    n._planner_state_future.reply(State.PRIMARY_STATE_ACTIVE)
    now[0] += 1.1
    n._query_planner_state(now[0])
    n._active_generation = 7
    now[0] += 3.6
    n._query_planner_state(now[0])
    assert not n._planner_active
    assert n._active_generation == 7
    assert n._request_invalidated == 'planner_state_unavailable'
    assert invalid[-1] == 'reference_planner_not_active'
    assert cancelled == ['planner_state_reference_cancel_failed']


def test_late_response_without_timer_tick_is_rejected(monkeypatch):
    """A response past the deadline is not accepted as fresh evidence."""
    n, now, _, _, _ = model(monkeypatch)
    n._query_planner_state(now[0])
    now[0] += 3.6
    n._planner_state_future.reply(State.PRIMARY_STATE_ACTIVE)
    assert not n._planner_active and n._planner_state_future is None
    n._query_planner_state(now[0])
    n._planner_state_future.reply(State.PRIMARY_STATE_ACTIVE)
    assert n._planner_active


def test_missing_service_send_error_and_inactive_response_are_fail_closed(monkeypatch):
    """Recover only on an explicit current ACTIVE response."""
    n, now, _, _, _ = model(monkeypatch)
    client = n._planner_state_client
    client.ready = False
    n._query_planner_state(now[0])
    assert not n._planner_active and n._planner_state_future is None
    now[0] += 1.1
    client.ready, client.error = True, True
    n._query_planner_state(now[0])
    assert not n._planner_active and n._planner_state_future is None
    now[0] += 1.1
    client.error = False
    n._query_planner_state(now[0])
    n._planner_state_future.reply(State.PRIMARY_STATE_INACTIVE)
    assert not n._planner_active
    now[0] += 1.1
    n._query_planner_state(now[0])
    n._planner_state_future.reply(State.PRIMARY_STATE_ACTIVE)
    assert n._planner_active
