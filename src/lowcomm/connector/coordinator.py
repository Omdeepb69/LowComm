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

Every change of state is a *record* that goes through ``_emit``: it is written to
the journal (if there is one), then ``_apply`` changes the tables. ``_apply`` is
the only code that changes them (heartbeats aside), and recovery runs the same
``_apply`` over the saved records, so a restarted coordinator can't end up
different from the one that crashed. No operation returns before its records are
on disk.

Clock readings mean nothing after a restart, so records hold no times. Recovered
leases, nodes and finished tasks start their time limits afresh, which gives
nodes one full ``lease_ttl`` to get back in touch.

Finished tasks are kept for ``retain_finished`` seconds so their submitter can
fetch the result, then forgotten, so a long-running coordinator's memory
doesn't grow without bound.
"""

import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import islice, takewhile

from lowcomm.connector import wire
from lowcomm.connector.errors import (
    BadRequest,
    ConnectorError,
    StaleLease,
    TaskNotDone,
    UnknownLease,
    UnknownNode,
    UnknownTask,
)
from lowcomm.connector.journal import Journal, JournalCorrupt, Record

Clock = Callable[[], float]

LEASE_EXPIRED = "lease expired"
OVER_TIME = "exceeded the task's max duration"
CANCELLED = "cancelled"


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
    joined_seconds: float | None
    """Seconds since it registered; None if that was before a restart."""


class Outcome(StrEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    """The node reported an error."""
    LOST = "lost"
    """The node went silent and its lease expired."""
    OVERTIME = "overtime"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class AttemptInfo:
    """One lease, past or present. Its id stays secret: it authorizes completing the task."""

    task_id: str
    node_id: str
    number: int
    outcome: Outcome
    started_ago: float | None
    """None if it started before a restart: clock readings don't survive one."""
    ended_ago: float | None
    expires_in: float | None
    reason: str | None


@dataclass(frozen=True)
class TaskInfo:
    task_id: str
    kind: str
    state: TaskState
    attempts: int
    error: str | None
    requirements: dict[str, float]
    max_seconds: float | None
    payload_bytes: int | None
    """None if the payload was dropped before a restart."""
    result_bytes: int | None
    submitted_ago: float | None
    finished_ago: float | None


@dataclass(frozen=True)
class Activity:
    tasks: list[TaskInfo]
    """Running, then waiting in queue order, then finished, newest first."""
    attempts: list[AttemptInfo]
    """Running, then ended, newest first."""


@dataclass
class _Node:
    capabilities: dict[str, float]
    kinds: frozenset[str]
    last_seen: float
    joined_at: float | None = None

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
    # For display only, so not part of what must survive a restart.
    payload_bytes: int | None = field(default=None, compare=False)
    submitted_at: float | None = field(default=None, compare=False)
    finished_at: float | None = field(default=None, compare=False)


@dataclass
class _Lease:
    task_id: str
    node_id: str
    expires_at: float
    deadline: float
    """When the task's max duration runs out, heartbeats or not (inf if none)."""
    completed: bool = False
    number: int = 1
    started_at: float | None = None
    reason: str | None = None

    @property
    def outcome(self) -> Outcome:
        if self.completed:
            return Outcome.DONE
        named = {
            None: Outcome.RUNNING,
            LEASE_EXPIRED: Outcome.LOST,
            OVER_TIME: Outcome.OVERTIME,
            CANCELLED: Outcome.CANCELLED,
        }
        return named.get(self.reason, Outcome.FAILED)


def _describe(task_id: str, task: _Task) -> dict[str, object]:
    """A task as journal fields. Its payload or result travels as the blob."""
    return {
        "id": task_id,
        "kind": task.kind,
        "requirements": task.requirements,
        "max_seconds": task.max_seconds,
        "state": task.state.value,
        "attempts": task.attempts,
        "error": task.error,
    }


def _ago(now: float, at: float | None) -> float | None:
    return None if at is None else now - at


def _attempt_info(
    now: float, lease: _Lease, ended_at: float | None, error_chars: int
) -> AttemptInfo:
    return AttemptInfo(
        lease.task_id,
        lease.node_id,
        lease.number,
        lease.outcome,
        _ago(now, lease.started_at),
        _ago(now, ended_at),
        min(lease.expires_at, lease.deadline) - now if ended_at is None else None,
        None if lease.reason is None else lease.reason[:error_chars],
    )


def _task_info(now: float, task_id: str, task: _Task, error_chars: int) -> TaskInfo:
    return TaskInfo(
        task_id,
        task.kind,
        task.state,
        task.attempts,
        None if task.error is None else task.error[:error_chars],
        dict(task.requirements),
        task.max_seconds,
        task.payload_bytes,
        None if task.result is None else len(task.result),
        _ago(now, task.submitted_at),
        _ago(now, task.finished_at),
    )


def _older_than(cutoff: float, retired: Mapping[str, float]) -> list[str]:
    """The entries retired by ``cutoff``. They are ordered by time: stop at the first newer."""
    return [key for key, _ in takewhile(lambda entry: entry[1] <= cutoff, retired.items())]


class Coordinator:
    """Thread-safe: one lock guards all state, and no method does I/O while holding it.

    Without a ``journal``, everything is kept in memory only."""

    def __init__(
        self,
        config: CoordinatorConfig,
        clock: Clock = time.monotonic,
        journal: Journal | None = None,
    ) -> None:
        self.config = config
        self.clock = clock
        self._journal = journal
        self._lock = threading.Lock()
        self._nodes: dict[str, _Node] = {}
        self._tasks: dict[str, _Task] = {}
        self._pending: dict[str, None] = {}  # insertion-ordered set: FIFO queue
        self._active: dict[str, _Lease] = {}
        self._finished: dict[str, _Lease] = {}
        # Insertion-ordered by time, so the oldest entries are always first.
        self._retired_tasks: dict[str, float] = {}  # task id -> when it finished
        self._retired_leases: dict[str, float] = {}  # lease id -> when it ended
        if journal is not None:
            now = clock()
            for meta, blob in journal.replay():
                try:
                    self._apply(meta, blob, now)
                except (ConnectorError, LookupError, ValueError) as e:
                    raise JournalCorrupt(f"{journal.path}: cannot apply {meta}: {e!r}") from e
            self._forget_times()

    def close(self) -> None:
        if self._journal is not None:
            self._journal.close()

    def delete(self) -> None:
        """Close for good and remove the journal from disk."""
        if self._journal is not None:
            self._journal.delete()

    # ---- node side -------------------------------------------------------

    def register(self, capabilities: Mapping[str, float], kinds: Iterable[str]) -> Registration:
        with self._operation() as now:
            node_id = new_id()
            self._emit(now, "node", id=node_id, capabilities=dict(capabilities), kinds=list(kinds))
            return Registration(node_id, self.config.lease_ttl)

    def heartbeat(self, node_id: str, lease_ids: Iterable[str]) -> frozenset[str]:
        """Renew the named leases. Returns the ones this node no longer holds."""
        with self._operation() as now:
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
        with self._operation() as now:
            node = self._touch(node_id, now)
            task_id = next((t for t in self._pending if node.can_run(self._tasks[t])), None)
            if task_id is None:
                return None
            lease_id = new_id()
            self._emit(now, "grant", id=lease_id, task=task_id, node=node_id)
            task = self._tasks[task_id]
            return Assignment(lease_id, task_id, task.kind, task.payload)

    def complete(self, lease_id: str, result: bytes) -> None:
        """Record a result. Repeating a successful call is a no-op, so a node can
        safely retry when the acknowledgement was lost."""
        with self._operation() as now:
            lease = self._lease(lease_id)
            if lease.completed:
                return
            self._emit(now, "complete", result, lease=lease_id)

    def fail(self, lease_id: str, reason: str) -> None:
        """Give the task back. Failing a lease that is already gone is a no-op."""
        with self._operation() as now:
            if lease_id in self._finished and not self._finished[lease_id].completed:
                return
            lease = self._lease(lease_id)
            if lease.completed:
                raise StaleLease(f"lease {lease_id} already completed its task")
            self._release(lease_id, reason, now)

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
        with self._operation() as now:
            task_id = new_id()
            task = _Task(kind, payload, dict(requirements), max_seconds)
            self._emit(now, "task", payload, **_describe(task_id, task))
            return task_id

    def cancel(self, task_id: str) -> None:
        """Stop a task: it fails with "cancelled" and its node's lease is revoked.
        Cancelling a finished task is a no-op."""
        with self._operation() as now:
            task = self._task(task_id)
            if task.state in (TaskState.DONE, TaskState.FAILED):
                return
            self._emit(now, "cancel", task=task_id)

    def status(self, task_id: str) -> TaskStatus:
        with self._operation():
            task = self._task(task_id)
            return TaskStatus(task.state, task.attempts, task.error)

    def result(self, task_id: str) -> bytes:
        with self._operation():
            task = self._task(task_id)
            if task.result is None:
                raise TaskNotDone(f"task {task_id} is {task.state}")
            return task.result

    def nodes(self) -> list[NodeInfo]:
        """The live nodes, oldest registration first."""
        with self._operation() as now:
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
                    _ago(now, node.joined_at),
                )
                for node_id, node in self._nodes.items()
            ]

    def activity(self, limit: int, error_chars: int) -> Activity:
        """What the pool is doing and did recently. At most ``limit`` waiting tasks,
        finished tasks and ended attempts, so the cost doesn't grow with the queue.
        Error text comes from nodes and may be huge: it is cut to ``error_chars``."""
        with self._operation() as now:
            ended = islice(reversed(self._retired_leases.items()), limit)
            attempts = [
                _attempt_info(now, lease, None, error_chars) for lease in self._active.values()
            ]
            attempts += [_attempt_info(now, self._finished[i], at, error_chars) for i, at in ended]
            tasks = (
                *(lease.task_id for lease in self._active.values()),
                *islice(self._pending, limit),
                *islice(reversed(self._retired_tasks), limit),
            )
            return Activity(
                [_task_info(now, i, self._tasks[i], error_chars) for i in tasks],
                # Leases that ended before a restart have no usable times.
                [a for a in attempts if a.outcome is Outcome.RUNNING or a.started_ago is not None],
            )

    def journal_bytes(self) -> int | None:
        """The journal's size on disk, or None if tasks are kept in memory only."""
        return None if self._journal is None else self._journal.size

    def stats(self) -> dict[str, int]:
        """Live node count and task counts by state."""
        with self._operation():
            counts = {"nodes": len(self._nodes)} | {state.value: 0 for state in TaskState}
            for task in self._tasks.values():
                counts[task.state.value] += 1
            return counts

    # ---- internals (caller holds the lock) -------------------------------

    @contextmanager
    def _operation(self) -> Iterator[float]:
        """Run the body under the lock, as of the time yielded. On the way out,
        with the lock released, wait until everything the body did or saw is on
        disk. So no caller ever learns of something a crash could undo."""
        seq = 0
        try:
            with self._lock:
                try:
                    yield self._advance()
                finally:
                    if self._journal is not None:
                        if self._journal.should_compact():
                            self._journal.compact(list(self._snapshot()))
                        seq = self._journal.seq
        finally:
            if self._journal is not None:
                self._journal.sync(seq)

    def _advance(self) -> float:
        """Expire overdue leases and silent nodes, and forget old finished
        tasks, as of now."""
        now = self.clock()
        for lease_id, lease in list(self._active.items()):
            if lease.deadline <= now:
                self._release(lease_id, OVER_TIME, now)
            elif lease.expires_at <= now:
                self._release(lease_id, LEASE_EXPIRED, now)
        ttl = self.config.lease_ttl
        cutoff = now - self.config.retain_finished
        nodes = [i for i, node in self._nodes.items() if node.last_seen + ttl <= now]
        tasks = _older_than(cutoff, self._retired_tasks)
        leases = _older_than(cutoff, self._retired_leases)
        if nodes or tasks or leases:
            self._emit(now, "forget", nodes=nodes, tasks=tasks, leases=leases)
        return now

    def _release(self, lease_id: str, reason: str, now: float) -> None:
        # Whether to retry is decided here and recorded, not worked out again on
        # replay: max_attempts may be different by then.
        task = self._tasks[self._active[lease_id].task_id]
        retry = task.attempts < self.config.max_attempts
        self._emit(now, "release", lease=lease_id, reason=reason, retry=retry)

    def _emit(self, now: float, record: str, blob: bytes = b"", **fields: object) -> None:
        meta: wire.Meta = {"record": record, **fields}
        if self._journal is not None:
            self._journal.append(meta, blob)
        self._apply(meta, blob, now)

    def _apply(self, meta: wire.Meta, blob: bytes, now: float) -> None:
        """Change the tables as one record says. Makes no decisions and reads no
        clock or random numbers: the same records always give the same state."""
        match meta["record"]:
            case "node":
                self._nodes[wire.get_str(meta, "id")] = _Node(
                    wire.get_float_map(meta, "capabilities"),
                    frozenset(wire.get_str_list(meta, "kinds")),
                    now,
                    now,
                )
            case "task":
                self._apply_task(meta, blob, now)
            case "grant":
                task_id = wire.get_str(meta, "task")
                task = self._tasks[task_id]
                self._pending.pop(task_id, None)
                task.state = TaskState.LEASED
                task.attempts += 1
                self._active[wire.get_str(meta, "id")] = self._new_lease(
                    task_id, wire.get_str(meta, "node"), now
                )
            case "complete":
                lease_id = wire.get_str(meta, "lease")
                lease = self._active.pop(lease_id)
                lease.completed = True
                self._end_lease(lease_id, lease, now)
                task = self._tasks[lease.task_id]
                task.state = TaskState.DONE
                task.result = blob
                task.payload = b""  # never needed again
                task.finished_at = now
                self._retired_tasks[lease.task_id] = now
            case "release":
                lease_id = wire.get_str(meta, "lease")
                lease = self._active.pop(lease_id)
                lease.reason = wire.get_str(meta, "reason")
                self._end_lease(lease_id, lease, now)
                task = self._tasks[lease.task_id]
                if meta["retry"] is True:
                    task.error = wire.get_str(meta, "reason")
                    task.state = TaskState.PENDING
                    self._pending[lease.task_id] = None
                else:
                    self._fail_task(lease.task_id, task, wire.get_str(meta, "reason"), now)
            case "cancel":
                task_id = wire.get_str(meta, "task")
                self._pending.pop(task_id, None)
                for lease_id in [i for i, x in self._active.items() if x.task_id == task_id]:
                    lease = self._active.pop(lease_id)
                    lease.reason = CANCELLED
                    self._end_lease(lease_id, lease, now)
                self._fail_task(task_id, self._tasks[task_id], CANCELLED, now)
            case "forget":
                for node_id in wire.get_str_list(meta, "nodes"):
                    del self._nodes[node_id]
                for task_id in wire.get_str_list(meta, "tasks"):
                    del self._tasks[task_id], self._retired_tasks[task_id]
                for lease_id in wire.get_str_list(meta, "leases"):
                    del self._finished[lease_id], self._retired_leases[lease_id]
            case "lease":  # only in snapshots
                lease_id = wire.get_str(meta, "id")
                lease = self._new_lease(wire.get_str(meta, "task"), wire.get_str(meta, "node"), now)
                if meta["active"] is True:
                    self._active[lease_id] = lease
                else:
                    lease.completed = meta["completed"] is True
                    self._end_lease(lease_id, lease, now)
            case other:
                raise ValueError(f"unknown journal record {other!r}: written by a newer lowcomm?")

    def _apply_task(self, meta: wire.Meta, blob: bytes, now: float) -> None:
        task_id, error = wire.get_str(meta, "id"), meta["error"]
        task = _Task(
            wire.get_str(meta, "kind"),
            blob,
            wire.get_float_map(meta, "requirements"),
            None if meta["max_seconds"] is None else wire.get_float(meta, "max_seconds"),
            TaskState(wire.get_str(meta, "state")),
            wire.get_int(meta, "attempts"),
            error=None if error is None else str(error),
            submitted_at=now,
        )
        if task.state in (TaskState.PENDING, TaskState.LEASED):
            task.payload_bytes = len(blob)
        self._tasks[task_id] = task
        if task.state is TaskState.PENDING:
            self._pending[task_id] = None
        elif task.state is TaskState.DONE:
            task.payload, task.result = b"", blob
            self._retired_tasks[task_id] = now
        elif task.state is TaskState.FAILED:
            self._retired_tasks[task_id] = now

    def _snapshot(self) -> Iterator[Record]:
        """Records that rebuild the present state from nothing."""
        for node_id, node in self._nodes.items():
            yield (
                {
                    "record": "node",
                    "id": node_id,
                    "capabilities": node.capabilities,
                    "kinds": sorted(node.kinds),
                },
                b"",
            )
        # Dict order carries meaning: the queue is first come first served, and
        # retired entries are oldest first.
        running = [t for t, task in self._tasks.items() if task.state is TaskState.LEASED]
        for task_id in (*self._retired_tasks, *running, *self._pending):
            task = self._tasks[task_id]
            blob = task.payload if task.result is None else task.result
            yield {"record": "task", **_describe(task_id, task)}, blob
        ended = ((i, self._finished[i]) for i in self._retired_leases)
        for active, leases in ((False, ended), (True, iter(self._active.items()))):
            for lease_id, lease in leases:
                yield (
                    {
                        "record": "lease",
                        "id": lease_id,
                        "task": lease.task_id,
                        "node": lease.node_id,
                        "active": active,
                        "completed": lease.completed,
                    },
                    b"",
                )

    def _new_lease(self, task_id: str, node_id: str, now: float) -> _Lease:
        task = self._tasks.get(task_id)
        limit = None if task is None else task.max_seconds
        deadline = float("inf") if limit is None else now + limit
        number = 1 if task is None else task.attempts
        expires_at = now + self.config.lease_ttl
        return _Lease(task_id, node_id, expires_at, deadline, number=number, started_at=now)

    def _forget_times(self) -> None:
        """After a replay, "now" is when the coordinator restarted, not when things happened."""
        for node in self._nodes.values():
            node.joined_at = None
        for task in self._tasks.values():
            task.submitted_at = task.finished_at = None
        for lease in (*self._active.values(), *self._finished.values()):
            lease.started_at = None

    def _end_lease(self, lease_id: str, lease: _Lease, now: float) -> None:
        # Ended leases are remembered for a while, so a late complete or fail
        # gets a clear StaleLease instead of UnknownLease.
        self._finished[lease_id] = lease
        self._retired_leases[lease_id] = now

    def _fail_task(self, task_id: str, task: _Task, reason: str, now: float) -> None:
        task.state = TaskState.FAILED
        task.error = reason
        task.payload = b""
        task.finished_at = now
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
