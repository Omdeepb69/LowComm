"""Submitter side of the *map* shape: many independent tasks, results in order."""

import logging
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

from lowcomm.connector.coordinator import TaskState, TaskStatus

log = logging.getLogger(__name__)


class SubmitterAPI(Protocol):
    """What a submitter needs from a coordinator, in-process or over the network."""

    def submit(self, kind: str, payload: bytes, requirements: Mapping[str, float]) -> str: ...
    def status(self, task_id: str) -> TaskStatus: ...
    def result(self, task_id: str) -> bytes: ...


class JobFailed(Exception):
    def __init__(self, failures: Mapping[str, str | None]) -> None:
        self.failures = dict(failures)
        super().__init__(f"{len(failures)} task(s) failed: {self.failures}")


def submit_all(
    api: SubmitterAPI, kind: str, payloads: Iterable[bytes], requirements: Mapping[str, float]
) -> list[str]:
    return [api.submit(kind, payload, requirements) for payload in payloads]


def gather(
    api: SubmitterAPI,
    task_ids: Sequence[str],
    *,
    poll_interval: float,
    timeout: float | None,
    stop: threading.Event,
) -> list[bytes]:
    """Wait until every task is done and return results in ``task_ids`` order.

    Network failures while waiting are logged and waited out: the tasks keep
    running on the coordinator either way. Raises JobFailed as soon as a task
    fails permanently, TimeoutError after ``timeout`` seconds, and
    InterruptedError if ``stop`` is set.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    results: dict[str, bytes] = {}
    while True:
        try:
            _collect(api, [t for t in task_ids if t not in results], results)
        except OSError as e:
            log.warning("coordinator unreachable while waiting (%s); still waiting", e)
        if len(results) == len(task_ids):
            return [results[t] for t in task_ids]
        if deadline is not None and time.monotonic() >= deadline:
            missing = len(task_ids) - len(results)
            raise TimeoutError(f"{missing} of {len(task_ids)} tasks unfinished")
        if stop.wait(poll_interval):
            raise InterruptedError("stopped while waiting for tasks")


def _collect(api: SubmitterAPI, pending: Sequence[str], results: dict[str, bytes]) -> None:
    """Fetch results of finished tasks into ``results``; raise if any failed."""
    statuses = {t: api.status(t) for t in pending}
    failed = {t: s.error for t, s in statuses.items() if s.state is TaskState.FAILED}
    if failed:
        raise JobFailed(failed)
    for t, s in statuses.items():
        if s.state is TaskState.DONE:
            results[t] = api.result(t)
