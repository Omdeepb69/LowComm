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
"""

import secrets
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from lowcomm.connector.errors import StaleLease, TaskNotDone, UnknownLease, UnknownNode, UnknownTask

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

    def __post_init__(self) -> None:
        if self.lease_ttl <= 0:
            raise ValueError("lease_ttl must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")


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
    state: TaskState = TaskState.PENDING
    attempts: int = 0
    result: bytes | None = None
    error: str | None = None


@dataclass
class _Lease:
    task_id: str
    node_id: str
    expires_at: float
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
            self._active[lease_id] = _Lease(task_id, node_id, now + self.config.lease_ttl)
            return Assignment(lease_id, task_id, task.kind, task.payload)

    def complete(self, lease_id: str, result: bytes) -> None:
        """Record a result. Repeating a successful call is a no-op, so a node can
        safely retry when the acknowledgement was lost."""
        with self._lock:
            self._advance()
            lease = self._lease(lease_id)
            if lease.completed:
                return
            del self._active[lease_id]
            lease.completed = True
            self._finished[lease_id] = lease
            task = self._tasks[lease.task_id]
            task.state = TaskState.DONE
            task.result = result

    def fail(self, lease_id: str, reason: str) -> None:
        """Give the task back. Failing a lease that is already gone is a no-op."""
        with self._lock:
            self._advance()
            if lease_id in self._finished and not self._finished[lease_id].completed:
                return
            lease = self._lease(lease_id)
            if lease.completed:
                raise StaleLease(f"lease {lease_id} already completed its task")
            self._release(lease_id, reason)

    # ---- submitter side --------------------------------------------------

    def submit(self, kind: str, payload: bytes, requirements: Mapping[str, float]) -> str:
        with self._lock:
            self._advance()
            task_id = new_id()
            self._tasks[task_id] = _Task(kind, payload, dict(requirements))
            self._pending[task_id] = None
            return task_id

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
        """Expire overdue leases and silent nodes as of now."""
        now = self.clock()
        for lease_id in [i for i, lease in self._active.items() if lease.expires_at <= now]:
            self._release(lease_id, "lease expired")
        ttl = self.config.lease_ttl
        for node_id in [i for i, node in self._nodes.items() if node.last_seen + ttl <= now]:
            del self._nodes[node_id]
        return now

    def _release(self, lease_id: str, reason: str) -> None:
        lease = self._active.pop(lease_id)
        self._finished[lease_id] = lease
        task = self._tasks[lease.task_id]
        task.error = reason
        if task.attempts >= self.config.max_attempts:
            task.state = TaskState.FAILED
        else:
            task.state = TaskState.PENDING
            self._pending[lease.task_id] = None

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
