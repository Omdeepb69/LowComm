import pytest

from lowcomm.connector.coordinator import (
    Assignment,
    Coordinator,
    CoordinatorConfig,
    Outcome,
    TaskState,
)
from lowcomm.connector.errors import (
    BadRequest,
    StaleLease,
    TaskNotDone,
    UnknownLease,
    UnknownNode,
    UnknownTask,
)

TTL = 10.0
GPU = {"gpu_count": 1.0, "gpu_vram_bytes": 16e9}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def coord(clock: FakeClock) -> Coordinator:
    return Coordinator(CoordinatorConfig(lease_ttl=TTL, max_attempts=2), clock=clock)


def register(coord: Coordinator, kinds: tuple[str, ...] = ("echo",)) -> str:
    return coord.register(GPU, kinds).node_id


def acquire(coord: Coordinator, node: str) -> Assignment:
    assignment = coord.acquire(node)
    assert assignment is not None
    return assignment


def test_task_runs_and_returns_its_result(coord: Coordinator) -> None:
    node = register(coord)
    task = coord.submit("echo", b"hello", {})

    lease = acquire(coord, node)
    assert (lease.task_id, lease.kind, lease.payload) == (task, "echo", b"hello")
    assert coord.status(task).state is TaskState.LEASED

    coord.complete(lease.lease_id, b"HELLO")
    assert coord.status(task).state is TaskState.DONE
    assert coord.result(task) == b"HELLO"


def test_tasks_are_handed_out_oldest_first(coord: Coordinator) -> None:
    node = register(coord)
    first, second = coord.submit("echo", b"1", {}), coord.submit("echo", b"2", {})
    assert acquire(coord, node).task_id == first
    assert acquire(coord, node).task_id == second
    assert coord.acquire(node) is None


def test_node_only_gets_tasks_it_can_run(coord: Coordinator) -> None:
    small = coord.register({"gpu_vram_bytes": 8e9}, ["echo"]).node_id
    big = coord.register({"gpu_vram_bytes": 24e9}, ["echo"]).node_id
    other_kind = coord.register({"gpu_vram_bytes": 24e9}, ["infer"]).node_id
    task = coord.submit("echo", b"", {"gpu_vram_bytes": 16e9})

    assert coord.acquire(small) is None
    assert coord.acquire(other_kind) is None
    assert acquire(coord, big).task_id == task


def test_missing_capability_does_not_satisfy_a_requirement(coord: Coordinator) -> None:
    node = coord.register({}, ["echo"]).node_id
    coord.submit("echo", b"", {"gpu_count": 1})
    assert coord.acquire(node) is None


def test_unrenewed_lease_expires_and_task_goes_to_another_node(
    coord: Coordinator, clock: FakeClock
) -> None:
    dead, alive = register(coord), register(coord)
    task = coord.submit("echo", b"x", {})
    stale = acquire(coord, dead)

    clock.now = TTL - 1
    coord.heartbeat(alive, [])
    clock.now = TTL
    retry = acquire(coord, alive)

    assert retry.task_id == task
    assert coord.status(task).attempts == 2
    with pytest.raises(StaleLease):
        coord.complete(stale.lease_id, b"late")
    coord.complete(retry.lease_id, b"ok")
    assert coord.result(task) == b"ok"


def test_heartbeat_renews_only_the_leases_it_names(coord: Coordinator, clock: FakeClock) -> None:
    node = register(coord)
    named_task, orphan_task = coord.submit("echo", b"", {}), coord.submit("echo", b"", {})
    named = acquire(coord, node)
    acquire(coord, node)  # imagine this response was lost: the node never learns the lease

    clock.now = TTL - 1
    assert coord.heartbeat(node, [named.lease_id]) == frozenset()
    clock.now = TTL

    assert coord.status(named_task).state is TaskState.LEASED
    assert coord.status(orphan_task).state is TaskState.PENDING


def test_heartbeat_reports_leases_the_node_no_longer_holds(
    coord: Coordinator, clock: FakeClock
) -> None:
    node, thief = register(coord), register(coord)
    coord.submit("echo", b"", {})
    lease = acquire(coord, node)
    clock.now = TTL - 1
    coord.heartbeat(thief, [])
    clock.now = TTL
    thief_lease = acquire(coord, thief)

    node = register(coord)
    lost = coord.heartbeat(node, [lease.lease_id, thief_lease.lease_id, "never-existed"])

    assert lost == {lease.lease_id, thief_lease.lease_id, "never-existed"}
    assert coord.status(thief_lease.task_id).state is TaskState.LEASED


def test_expiry_is_enforced_without_any_sweep(coord: Coordinator, clock: FakeClock) -> None:
    node = register(coord)
    coord.submit("echo", b"", {})
    lease = acquire(coord, node)

    clock.now = TTL
    with pytest.raises(StaleLease):
        coord.complete(lease.lease_id, b"too late")


def test_complete_is_idempotent(coord: Coordinator) -> None:
    node = register(coord)
    task = coord.submit("echo", b"", {})
    lease = acquire(coord, node)

    coord.complete(lease.lease_id, b"first")
    coord.complete(lease.lease_id, b"retry after lost ack")

    assert coord.result(task) == b"first"
    assert coord.status(task).attempts == 1


def test_failed_task_is_retried_until_max_attempts(coord: Coordinator) -> None:
    node = register(coord)
    task = coord.submit("echo", b"", {})

    coord.fail(acquire(coord, node).lease_id, "boom 1")
    assert coord.status(task).state is TaskState.PENDING

    last = acquire(coord, node)
    coord.fail(last.lease_id, "boom 2")
    coord.fail(last.lease_id, "duplicate report")

    status = coord.status(task)
    assert (status.state, status.attempts, status.error) == (TaskState.FAILED, 2, "boom 2")
    assert coord.acquire(node) is None


def test_expiry_counts_as_an_attempt(coord: Coordinator, clock: FakeClock) -> None:
    task = coord.submit("echo", b"", {})
    for _ in range(2):
        node = register(coord)
        acquire(coord, node)
        clock.now += TTL

    status = coord.status(task)
    assert (status.state, status.error) == (TaskState.FAILED, "lease expired")


def test_cannot_fail_a_completed_lease(coord: Coordinator) -> None:
    node = register(coord)
    coord.submit("echo", b"", {})
    lease = acquire(coord, node)
    coord.complete(lease.lease_id, b"done")
    with pytest.raises(StaleLease):
        coord.fail(lease.lease_id, "changed my mind")


def test_silent_node_is_forgotten(coord: Coordinator, clock: FakeClock) -> None:
    node = register(coord)
    clock.now = TTL
    with pytest.raises(UnknownNode):
        coord.acquire(node)
    with pytest.raises(UnknownNode):
        coord.heartbeat(node, [])


def test_unknown_ids_are_rejected(coord: Coordinator) -> None:
    with pytest.raises(UnknownLease):
        coord.complete("nope", b"")
    with pytest.raises(UnknownTask):
        coord.status("nope")


def test_result_of_unfinished_task_is_an_error(coord: Coordinator) -> None:
    task = coord.submit("echo", b"", {})
    with pytest.raises(TaskNotDone):
        coord.result(task)


@pytest.mark.parametrize(("ttl", "attempts"), [(0.0, 1), (-1.0, 1), (1.0, 0)])
def test_config_rejects_invalid_values(ttl: float, attempts: int) -> None:
    with pytest.raises(ValueError):
        CoordinatorConfig(lease_ttl=ttl, max_attempts=attempts)


def test_stats_count_nodes_and_tasks_by_state(coord: Coordinator, clock: FakeClock) -> None:
    node = register(coord)
    done, _pending = coord.submit("echo", b"", {}), coord.submit("echo", b"", {})
    lease = acquire(coord, node)
    assert lease.task_id == done
    coord.complete(lease.lease_id, b"")

    assert coord.stats() == {"nodes": 1, "pending": 1, "leased": 0, "done": 1, "failed": 0}
    clock.now = TTL
    assert coord.stats()["nodes"] == 0


# ---- max duration, cancel, retention ------------------------------------------


def test_a_task_over_its_max_duration_loses_its_lease_despite_heartbeats(
    coord: Coordinator, clock: FakeClock
) -> None:
    node = register(coord)
    task = coord.submit("echo", b"x", {}, max_seconds=25)
    hung = acquire(coord, node)
    for t in (8.0, 16.0, 24.0):
        clock.now = t
        assert coord.heartbeat(node, [hung.lease_id]) == frozenset()
    clock.now = 25.0
    assert coord.heartbeat(node, [hung.lease_id]) == {hung.lease_id}

    status = coord.status(task)
    assert (status.state, status.error) == (TaskState.PENDING, "exceeded the task's max duration")
    with pytest.raises(StaleLease):
        coord.complete(hung.lease_id, b"too late")


def test_max_duration_must_be_positive(coord: Coordinator) -> None:
    with pytest.raises(BadRequest):
        coord.submit("echo", b"x", {}, max_seconds=0)


def test_cancel_fails_a_pending_task_and_revokes_a_running_one(coord: Coordinator) -> None:
    node = register(coord)
    running = coord.submit("echo", b"a", {})
    queued = coord.submit("echo", b"b", {})
    lease = acquire(coord, node)

    coord.cancel(queued)
    coord.cancel(running)
    for task in (running, queued):
        assert (coord.status(task).state, coord.status(task).error) == (
            TaskState.FAILED,
            "cancelled",
        )
    assert coord.acquire(node) is None
    assert coord.heartbeat(node, [lease.lease_id]) == {lease.lease_id}
    with pytest.raises(StaleLease):
        coord.complete(lease.lease_id, b"result")


def test_cancelling_a_finished_task_changes_nothing(coord: Coordinator) -> None:
    node = register(coord)
    task = coord.submit("echo", b"x", {})
    coord.complete(acquire(coord, node).lease_id, b"ok")
    coord.cancel(task)
    assert coord.result(task) == b"ok"


def test_finished_tasks_are_forgotten_after_the_retention_period(clock: FakeClock) -> None:
    coord = Coordinator(CoordinatorConfig(lease_ttl=TTL, retain_finished=100), clock=clock)
    node = register(coord)
    done = coord.submit("echo", b"x", {})
    lease = acquire(coord, node)
    coord.complete(lease.lease_id, b"ok")
    clock.now = 50
    cancelled = coord.submit("echo", b"y", {})
    coord.cancel(cancelled)
    waiting = coord.submit("echo", b"z", {})

    clock.now = 100  # 100 s after `done` finished, 50 s after the cancel
    with pytest.raises(UnknownTask):
        coord.status(done)
    with pytest.raises(UnknownLease):
        coord.complete(lease.lease_id, b"ok")
    assert coord.status(cancelled).state is TaskState.FAILED
    clock.now = 150
    with pytest.raises(UnknownTask):
        coord.status(cancelled)
    assert coord.status(waiting).state is TaskState.PENDING  # unfinished work is never dropped


def test_nodes_lists_capabilities_running_tasks_and_idle_time(
    coord: Coordinator, clock: FakeClock
) -> None:
    busy, idle = register(coord), register(coord, ("echo", "infer"))
    coord.submit("echo", b"x", {})
    acquire(coord, busy)
    clock.now = 4
    coord.heartbeat(busy, [])

    nodes = {n.node_id: n for n in coord.nodes()}
    assert (nodes[busy].leases, nodes[busy].idle_seconds) == (1, 0)
    assert (nodes[idle].leases, nodes[idle].idle_seconds) == (0, 4)
    assert nodes[idle].kinds == ["echo", "infer"]
    assert nodes[idle].capabilities == GPU


# ---- activity ----------------------------------------------------------------


def test_activity_shows_how_long_a_task_waited_and_ran(
    coord: Coordinator, clock: FakeClock
) -> None:
    node = register(coord)
    task = coord.submit("echo", b"12345", {"gpu_count": 1}, max_seconds=60)
    clock.now = 4
    lease = acquire(coord, node)
    clock.now = 7

    (running,) = coord.activity(10, error_chars=2000).attempts
    assert (running.task_id, running.node_id, running.number) == (task, node, 1)
    assert (running.outcome, running.started_ago, running.ended_ago) == (Outcome.RUNNING, 3, None)
    assert running.expires_in == TTL - 3

    coord.complete(lease.lease_id, b"123")
    clock.now = 9
    seen = coord.activity(10, error_chars=2000)
    (info,), (attempt,) = seen.tasks, seen.attempts
    assert (info.state, info.submitted_ago, info.finished_ago) == (TaskState.DONE, 9, 2)
    assert (info.payload_bytes, info.result_bytes) == (5, 3)
    assert (info.requirements, info.max_seconds) == ({"gpu_count": 1}, 60)
    assert (attempt.outcome, attempt.started_ago, attempt.ended_ago) == (Outcome.DONE, 5, 2)


def test_activity_says_how_each_attempt_ended(coord: Coordinator, clock: FakeClock) -> None:
    node = register(coord)
    tasks = {}

    tasks[Outcome.FAILED] = coord.submit("echo", b"", {})
    coord.fail(acquire(coord, node).lease_id, "out of memory")
    coord.cancel(tasks[Outcome.FAILED])

    tasks[Outcome.CANCELLED] = coord.submit("echo", b"", {})
    acquire(coord, node)
    coord.cancel(tasks[Outcome.CANCELLED])

    tasks[Outcome.OVERTIME] = coord.submit("echo", b"", {}, max_seconds=5)
    slow = acquire(coord, node)
    clock.now = 6
    coord.heartbeat(node, [slow.lease_id])
    coord.cancel(tasks[Outcome.OVERTIME])

    tasks[Outcome.LOST] = coord.submit("echo", b"", {})
    acquire(coord, node)
    clock.now = 6 + TTL + 1

    attempts = coord.activity(10, error_chars=2000).attempts
    assert {a.outcome: a.task_id for a in attempts} == tasks
    assert next(a.reason for a in attempts if a.outcome is Outcome.FAILED) == "out of memory"


def test_activity_limits_every_list_but_always_shows_what_is_running(
    coord: Coordinator,
) -> None:
    node = register(coord)
    for _ in range(5):
        coord.submit("echo", b"", {})
        coord.complete(acquire(coord, node).lease_id, b"")
    for _ in range(3):
        coord.submit("echo", b"", {})
        acquire(coord, node)
    waiting = [coord.submit("echo", b"", {}) for _ in range(5)]

    seen = coord.activity(2, error_chars=2000)
    states = [t.state for t in seen.tasks]
    assert states == [TaskState.LEASED] * 3 + [TaskState.PENDING] * 2 + [TaskState.DONE] * 2
    assert [t.task_id for t in seen.tasks[3:5]] == waiting[:2]
    assert [a.outcome for a in seen.attempts] == [Outcome.RUNNING] * 3 + [Outcome.DONE] * 2


def test_activity_shortens_huge_errors(coord: Coordinator) -> None:
    node = register(coord)
    coord.submit("echo", b"", {})
    coord.fail(acquire(coord, node).lease_id, "x" * 50_000)

    seen = coord.activity(10, error_chars=2000)
    error, reason = seen.tasks[0].error, seen.attempts[0].reason
    assert error is not None and reason is not None
    assert len(error) == len(reason) == 2000
