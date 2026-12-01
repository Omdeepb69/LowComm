import threading
from collections.abc import Mapping

import pytest

from lowcomm.connector.batch import JobFailed, gather, submit_all
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig, TaskStatus


@pytest.fixture
def coord() -> Coordinator:
    return Coordinator(CoordinatorConfig(lease_ttl=60, max_attempts=1))


def run_all(coord: Coordinator, node: str, transform: bytes = b"!") -> None:
    while (lease := coord.acquire(node)) is not None:
        coord.complete(lease.lease_id, lease.payload + transform)


def test_results_come_back_in_submission_order(coord: Coordinator) -> None:
    ids = submit_all(coord, "k", [b"c", b"a", b"b"], {})
    run_all(coord, coord.register({}, ["k"]).node_id)

    out = gather(coord, ids, poll_interval=0.01, timeout=1, stop=threading.Event())
    assert out == [b"c!", b"a!", b"b!"]


def test_permanent_failure_raises_with_the_reason(coord: Coordinator) -> None:
    ids = submit_all(coord, "k", [b"x"], {})
    node = coord.register({}, ["k"]).node_id
    lease = coord.acquire(node)
    assert lease is not None
    coord.fail(lease.lease_id, "CUDA out of memory")

    with pytest.raises(JobFailed) as info:
        gather(coord, ids, poll_interval=0.01, timeout=1, stop=threading.Event())
    assert info.value.failures == {ids[0]: "CUDA out of memory"}


def test_gives_up_after_timeout(coord: Coordinator) -> None:
    ids = submit_all(coord, "k", [b"x"], {})
    with pytest.raises(TimeoutError):
        gather(coord, ids, poll_interval=0.01, timeout=0.05, stop=threading.Event())


def test_stops_when_asked(coord: Coordinator) -> None:
    ids = submit_all(coord, "k", [b"x"], {})
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        gather(coord, ids, poll_interval=0.01, timeout=None, stop=stop)


class FlakyAPI:
    """A coordinator behind a link that drops the first few requests."""

    def __init__(self, inner: Coordinator, failures: int) -> None:
        self.inner, self.failures = inner, failures

    def _maybe_drop(self) -> None:
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionResetError("link dropped")

    def submit(self, kind: str, payload: bytes, requirements: Mapping[str, float]) -> str:
        return self.inner.submit(kind, payload, requirements)

    def status(self, task_id: str) -> TaskStatus:
        self._maybe_drop()
        return self.inner.status(task_id)

    def result(self, task_id: str) -> bytes:
        self._maybe_drop()
        return self.inner.result(task_id)


def test_network_failures_while_waiting_are_waited_out(coord: Coordinator) -> None:
    ids = submit_all(coord, "k", [b"a", b"b"], {})
    run_all(coord, coord.register({}, ["k"]).node_id)
    flaky = FlakyAPI(coord, failures=3)

    out = gather(flaky, ids, poll_interval=0.01, timeout=5, stop=threading.Event())
    assert out == [b"a!", b"b!"]
