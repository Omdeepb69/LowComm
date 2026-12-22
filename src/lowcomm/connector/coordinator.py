"""The coordinator's state machine: nodes, tasks and leases.

A task is handed to a node under a *lease*. The node keeps the lease alive by
naming it in heartbeats. If the node dies, hangs on the network, or loses an
acquire response, the lease simply isn't renewed: it expires and the task goes
back in the queue. Only the current holder of a live lease can complete a task,
so a node that comes back late can never overwrite or double-count a result.

Pure logic: no network, no ML, no threads of its own. Time comes from an
injected clock so every expiry rule is testable without sleeping. Expiry is
checked at the start of every operation, so correctness never depends on a
background sweep having run.

Finished tasks are kept for ``retain_finished`` seconds so their submitter can
fetch the result, then forgotten, so a long-running coordinator's memory
doesn't grow without bound.
"""

import secrets
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from lowcomm.connector.errors import (
    BadRequest,
    StaleLease,
    TaskNotDone,
    UnknownLease,
    UnknownNode,
    UnknownTask,
)

Clock = Callable[[], float]


def new_id() -> str:
    # Unguessable: holding a lease id is what authorizes completing its task.
    return secrets.token_hex(16)


@dataclass(frozen=True)
class CoordinatorConfig:
    lease_ttl: float = 30.0
    """Seconds a lease (and a node) survives without being renewed."""
    max_attempts: int = 3
    """Leases a task may be granted before it is marked failed."""
    retain_finished: float = 3600.0
    """Seconds a done or failed task (and its result) is kept before it is forgotten."""

    def __post_init__(self) -> None:
        if self.lease_ttl <= 0:
            raise ValueError("lease_ttl must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.retain_finished <= 0:
            raise ValueError("retain_finished must be positive")


class TaskState(StrEnum):
    PENDING = "pending"
    LEASED = "leased"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class Registration:
    node_id: str
    lease_ttl: float


@dataclass(frozen=True)
class Assignment:
    lease_id: str
    task_id: str
    kind: str
    payload: bytes


@dataclass(frozen=True)
class TaskStatus:
    state: TaskState
    attempts: int
    error: str | None


@dataclass(frozen=True)
class NodeInfo:
    node_id: str
    capabilities: dict[str, float]
    kinds: list[str]
    idle_seconds: float
    """Seconds since the node last contacted the coordinator."""
    leases: int
    """Tasks the node is running now."""


@dataclass
class _Node:
    capabilities: dict[str, float]
    kinds: frozenset[str]
    last_seen: float

    def can_run(self, task: "_Task") -> bool:
        return task.kind in self.kinds and all(
            self.capabilities.get(name, float("-inf")) >= minimum
            for name, minimum in task.requirements.items()
        )


@dataclass
class _Task:
    kind: str
    payload: bytes
    requirements: dict[str, float]
    max_seconds: float | None
    state: TaskState = TaskState.PENDING
    attempts: int = 0
    result: bytes | None = None
    error: str | None = None


@dataclass
class _Lease:
    task_id: str
    node_id: str
    expires_at: float
    deadline: float
    """When the task's max duration runs out, heartbeats or not (inf if none)."""
    completed: bool = False


class Coordinator:
    """Thread-safe: one lock guards all state, and no method does I/O while holding it."""

    def __init__(self, config: CoordinatorConfig, clock: Clock = time.monotonic) -> None:
        self.config = config
        self.clock = clock
        self._lock = threading.Lock()
        self._nodes: dict[str, _Node] = {}
        self._tasks: dict[str, _Task] = {}
        self._pending: dict[str, None] = {}  # insertion-ordered set: FIFO queue
        self._active: dict[str, _Lease] = {}
        self._finished: dict[str, _Lease] = {}
        # Insertion-ordered by time, so the oldest entries are always first.
        self._retired_tasks: dict[str, float] = {}  # task id -> when it finished
        self._retired_leases: dict[str, float] = {}  # lease id -> when it ended

    # ---- node side -------------------------------------------------------

    def register(self, capabilities: Mapping[str, float], kinds: Iterable[str]) -> Registration:
        with self._lock:
            now = self._advance()
            node_id = new_id()
            self._nodes[node_id] = _Node(dict(capabilities), frozenset(kinds), now)
            return Registration(node_id, self.config.lease_ttl)

    def heartbeat(self, node_id: str, lease_ids: Iterable[str]) -> frozenset[str]:
        """Renew the named leases. Returns the ones this node no longer holds."""
        with self._lock:
            now = self._advance()
            self._touch(node_id, now)
            lost = set()
            for lease_id in lease_ids:
                lease = self._active.get(lease_id)
                if lease is None or lease.node_id != node_id:
                    lost.add(lease_id)
                else:
                    lease.expires_at = now + self.config.lease_ttl
            return frozenset(lost)

    def acquire(self, node_id: str) -> Assignment | None:
        """Lease the oldest pending task this node can run, or None."""
        with self._lock:
            now = self._advance()
            node = self._touch(node_id, now)
            task_id = next((t for t in self._pending if node.can_run(self._tasks[t])), None)
            if task_id is None:
                return None
            task = self._tasks[task_id]
            del self._pending[task_id]
            task.state = TaskState.LEASED
            task.attempts += 1
            lease_id = new_id()
            deadline = float("inf") if task.max_seconds is None else now + task.max_seconds
            self._active[lease_id] = _Lease(task_id, node_id, now + self.config.lease_ttl, deadline)
            return Assignment(lease_id, task_id, task.kind, task.payload)

    def complete(self, lease_id: str, result: bytes) -> None:
        """Record a result. Repeating a successful call is a no-op, so a node can
        safely retry when the acknowledgement was lost."""
        with self._lock:
            now = self._advance()
            lease = self._lease(lease_id)
            if lease.completed:
                return
            del self._active[lease_id]
            lease.completed = True
            self._end_lease(lease_id, lease, now)
            task = self._tasks[lease.task_id]
            task.state = TaskState.DONE
            task.result = result
            self._retired_tasks[lease.task_id] = now

    def fail(self, lease_id: str, reason: str) -> None:
        """Give the task back. Failing a lease that is already gone is a no-op."""
        with self._lock:
            self._advance()
            if lease_id in self._finished and not self._finished[lease_id].completed:
                return
            lease = self._lease(lease_id)
            if lease.completed:
                raise StaleLease(f"lease {lease_id} already completed its task")
            self._release(lease_id, reason, self.clock())

    # ---- submitter side --------------------------------------------------

    def submit(
        self,
        kind: str,
        payload: bytes,
        requirements: Mapping[str, float],
        max_seconds: float | None = None,
    ) -> str:
        """Queue a task. With ``max_seconds``, an attempt that runs longer loses
        its lease even while its node keeps heartbeating (a hung workload)."""
        if max_seconds is not None and not max_seconds > 0:
            raise BadRequest("max_seconds must be positive")
        with self._lock:
            self._advance()
            task_id = new_id()
            self._tasks[task_id] = _Task(kind, payload, dict(requirements), max_seconds)
            self._pending[task_id] = None
            return task_id

    def cancel(self, task_id: str) -> None:
        """Stop a task: it fails with "cancelled" and its node's lease is revoked.
        Cancelling a finished task is a no-op."""
        with self._lock:
            now = self._advance()
            task = self._task(task_id)
            if task.state in (TaskState.DONE, TaskState.FAILED):
                return
            self._pending.pop(task_id, None)
            for lease_id in [i for i, lease in self._active.items() if lease.task_id == task_id]:
                self._end_lease(lease_id, self._active.pop(lease_id), now)
            self._fail_task(task_id, task, "cancelled", now)

    def status(self, task_id: str) -> TaskStatus:
        with self._lock:
            self._advance()
            task = self._task(task_id)
            return TaskStatus(task.state, task.attempts, task.error)

    def result(self, task_id: str) -> bytes:
        with self._lock:
            self._advance()
            task = self._task(task_id)
            if task.result is None:
                raise TaskNotDone(f"task {task_id} is {task.state}")
            return task.result

    def nodes(self) -> list[NodeInfo]:
        """The live nodes, oldest registration first."""
        with self._lock:
            now = self._advance()
            leases = {node_id: 0 for node_id in self._nodes}
            for lease in self._active.values():
                leases[lease.node_id] = leases.get(lease.node_id, 0) + 1
            return [
                NodeInfo(
                    node_id,
                    dict(node.capabilities),
                    sorted(node.kinds),
                    now - node.last_seen,
                    leases[node_id],
                )
                for node_id, node in self._nodes.items()
            ]

    def stats(self) -> dict[str, int]:
        """Live node count and task counts by state."""
        with self._lock:
            self._advance()
            counts = {"nodes": len(self._nodes)} | {state.value: 0 for state in TaskState}
            for task in self._tasks.values():
                counts[task.state.value] += 1
            return counts

    # ---- internals (caller holds the lock) -------------------------------

    def _advance(self) -> float:
        """Expire overdue leases and silent nodes, and forget old finished
        tasks, as of now."""
        now = self.clock()
        for lease_id, lease in list(self._active.items()):
            if lease.deadline <= now:
                self._release(lease_id, "exceeded the task's max duration", now)
            elif lease.expires_at <= now:
                self._release(lease_id, "lease expired", now)
        ttl = self.config.lease_ttl
        for node_id in [i for i, node in self._nodes.items() if node.last_seen + ttl <= now]:
            del self._nodes[node_id]
        cutoff = now - self.config.retain_finished
        for retired, table in (
            (self._retired_tasks, self._tasks),
            (self._retired_leases, self._finished),
        ):
            while retired and next(iter(retired.values())) <= cutoff:
                key = next(iter(retired))
                del retired[key]
                del table[key]
        return now

    def _release(self, lease_id: str, reason: str, now: float) -> None:
        lease = self._active.pop(lease_id)
        self._end_lease(lease_id, lease, now)
        task = self._tasks[lease.task_id]
        if task.attempts >= self.config.max_attempts:
            self._fail_task(lease.task_id, task, reason, now)
        else:
            task.error = reason
            task.state = TaskState.PENDING
            self._pending[lease.task_id] = None

    def _end_lease(self, lease_id: str, lease: _Lease, now: float) -> None:
        # Ended leases are remembered for a while, so a late complete or fail
        # gets a clear StaleLease instead of UnknownLease.
        self._finished[lease_id] = lease
        self._retired_leases[lease_id] = now

    def _fail_task(self, task_id: str, task: _Task, reason: str, now: float) -> None:
        task.state = TaskState.FAILED
        task.error = reason
        self._retired_tasks[task_id] = now

    def _touch(self, node_id: str, now: float) -> _Node:
        node = self._nodes.get(node_id)
        if node is None:
            raise UnknownNode(f"node {node_id} is not registered")
        node.last_seen = now
        return node

    def _lease(self, lease_id: str) -> _Lease:
        if lease_id in self._active:
            return self._active[lease_id]
        if lease_id in self._finished:
            lease = self._finished[lease_id]
            if lease.completed:
                return lease
            raise StaleLease(f"lease {lease_id} expired or was released")
        raise UnknownLease(f"no lease {lease_id}")

    def _task(self, task_id: str) -> _Task:
        task = self._tasks.get(task_id)
        if task is None:
            raise UnknownTask(f"no task {task_id}")
        return task
