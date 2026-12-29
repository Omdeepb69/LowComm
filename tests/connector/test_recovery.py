"""A coordinator that crashes must come back with everything it acknowledged."""

import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lowcomm.connector import journal as journal_module
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig, TaskState
from lowcomm.connector.errors import StaleLease, UnknownLease, UnknownNode, UnknownTask
from lowcomm.connector.http import HttpAdminClient
from lowcomm.connector.journal import Journal, JournalCorrupt, JournalFailed
from lowcomm.connector.rooms import RoomRegistry
from tests.connector.conftest import client, running_agent, wait_until
from tests.connector.test_coordinator import FakeClock, acquire, register

TTL = 10.0


def start(
    path: Path,
    clock: FakeClock,
    attempts: int = 3,
    compact_min: int = 1 << 20,
    retain: float = 100,
) -> Coordinator:
    config = CoordinatorConfig(lease_ttl=TTL, max_attempts=attempts, retain_finished=retain)
    return Coordinator(config, clock, Journal(path, compact_min_bytes=compact_min))


def tables(c: Coordinator) -> object:
    """Everything that must survive, including queue order, but not times."""
    return (
        {i: (n.capabilities, n.kinds) for i, n in c._nodes.items()},
        c._tasks,
        list(c._pending),
        {i: (x.task_id, x.node_id) for i, x in c._active.items()},
        {i: (x.task_id, x.node_id, x.completed) for i, x in c._finished.items()},
        sorted(c._retired_tasks),
        sorted(c._retired_leases),
    )


def test_every_kind_of_state_survives_a_restart(tmp_path: Path) -> None:
    clock = FakeClock()
    first = start(tmp_path / "j", clock, attempts=2)
    node = register(first)
    done, retried, running, dead, cancelled, waiting = (
        first.submit("echo", name.encode(), {"gpu_count": 1}, max_seconds=60)
        for name in ("done", "retried", "running", "dead", "cancelled", "waiting")
    )
    first.complete(acquire(first, node).lease_id, b"RESULT")
    lease = acquire(first, node)  # retried
    held = acquire(first, node)  # running
    first.fail(lease.lease_id, "out of memory")
    first.fail(acquire(first, node).lease_id, "bad input")  # dead, attempt 1
    first.cancel(cancelled)
    before = tables(first)
    first.close()

    second = start(tmp_path / "j", clock, attempts=2)

    assert tables(second) == before
    assert second.result(done) == b"RESULT"
    assert second.status(running).state is TaskState.LEASED
    assert second.status(cancelled).error == "cancelled"
    # The queue order survived too: untouched tasks first, then retries in order.
    assert [acquire(second, node).task_id for _ in range(3)] == [waiting, retried, dead]
    second.complete(held.lease_id, b"finished across the restart")
    assert second.result(running) == b"finished across the restart"


def test_a_running_node_does_not_notice_a_restart(tmp_path: Path) -> None:
    clock = FakeClock()
    first = start(tmp_path / "j", clock)
    node = register(first)
    task = first.submit("echo", b"", {})
    lease = acquire(first, node)
    first.close()

    clock.now += 1000  # down for longer than the lease: the clock may even have reset
    second = start(tmp_path / "j", clock)
    clock.now += TTL - 1
    assert second.heartbeat(node, [lease.lease_id]) == frozenset()
    second.complete(lease.lease_id, b"ok")
    assert second.status(task).attempts == 1


def test_a_node_that_died_during_the_outage_loses_its_lease(tmp_path: Path) -> None:
    clock = FakeClock()
    first = start(tmp_path / "j", clock)
    task = first.submit("echo", b"", {})
    lost = acquire(first, register(first))
    first.close()

    second = start(tmp_path / "j", clock)
    clock.now += TTL
    assert acquire(second, register(second)).task_id == task
    with pytest.raises(StaleLease):
        second.complete(lost.lease_id, b"too late")


def test_completing_again_after_a_restart_is_a_no_op(tmp_path: Path) -> None:
    # The coordinator saved the result, then crashed before its "ok" got out.
    clock = FakeClock()
    first = start(tmp_path / "j", clock)
    task = first.submit("echo", b"", {})
    lease = acquire(first, register(first))
    first.complete(lease.lease_id, b"saved")
    first.close()

    second = start(tmp_path / "j", clock)
    second.complete(lease.lease_id, b"retry")
    assert second.result(task) == b"saved"


def test_attempts_are_remembered_so_a_poison_task_still_fails(tmp_path: Path) -> None:
    clock = FakeClock()
    task = None
    for _ in range(3):
        coord = start(tmp_path / "j", clock)
        task = task or coord.submit("echo", b"", {})
        coord.fail(acquire(coord, register(coord)).lease_id, "crashed the GPU")
        coord.close()
    coord = start(tmp_path / "j", clock)
    assert coord.status(task or "").state is TaskState.FAILED


def test_forgotten_tasks_stay_forgotten(tmp_path: Path) -> None:
    clock = FakeClock()
    first = start(tmp_path / "j", clock)
    task = first.submit("echo", b"", {})
    first.complete(acquire(first, register(first)).lease_id, b"r")
    clock.now += 101
    first.stats()
    first.close()
    with pytest.raises(UnknownTask):
        start(tmp_path / "j", clock).status(task)


def test_compaction_keeps_the_state_and_bounds_the_file(tmp_path: Path) -> None:
    clock = FakeClock()
    path = tmp_path / "j"
    coord = start(path, clock, compact_min=20_000)
    node = register(coord)
    waiting = [coord.submit("other", b"", {}) for _ in range(3)]
    for i in range(300):
        clock.now += 1
        coord.heartbeat(node, [])
        coord.submit("echo", bytes(1000), {})
        coord.complete(acquire(coord, node).lease_id, b"%d" % i)
    assert path.stat().st_size < 100_000  # over 300 kB went through it
    before = tables(coord)
    coord.close()

    second = start(path, clock)
    assert tables(second) == before
    assert list(second._pending) == waiting


def test_records_from_a_newer_version_are_refused(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "j")
    list(journal.replay())
    journal.append({"record": "teleport"})
    journal.sync(journal.seq)
    journal.close()
    with pytest.raises(JournalCorrupt, match="teleport"):
        start(tmp_path / "j", FakeClock())


def test_closing_a_room_deletes_its_tasks_from_disk(tmp_path: Path) -> None:
    config = CoordinatorConfig()

    def make(room_id: str) -> Coordinator:
        return Coordinator(config, journal=Journal(tmp_path / "journal" / room_id))

    registry = RoomRegistry(tmp_path / "rooms.json", make)
    kept, closed = registry.create("kept"), registry.create("closed")
    registry.close(closed.room_id)
    left = {p.name.split(".")[0] for p in (tmp_path / "journal").iterdir()}
    assert left == {kept.room_id}


# ---- simulated crashes ---------------------------------------------------------


class Crash(BaseException):
    """The machine loses power."""


class Disk:
    """Replaces fsync. Remembers how much of each file is safely on the disk, and
    cuts the power at a random fsync: either just before or just after it."""

    def __init__(self, path: Path, rng: random.Random) -> None:
        self.path, self.rng = path, rng
        # By inode, not name: compaction fsyncs a file and then renames it.
        self.safe: dict[int, int] = {}
        self.crash_chance = 0.0

    def fsync(self, fd: int) -> None:
        crash = self.rng.random() < self.crash_chance
        if crash and self.rng.random() < 0.5:
            raise Crash
        stat = os.fstat(fd)
        self.safe[stat.st_ino] = stat.st_size
        if crash:
            raise Crash

    def lose_power(self) -> None:
        """Whatever wasn't fsynced may be there in part, or not at all."""
        stat = self.path.stat()
        safe = self.safe[stat.st_ino]
        if stat.st_size > safe:
            os.truncate(self.path, self.rng.randint(safe, stat.st_size))


@pytest.mark.parametrize("seed", range(200))
def test_no_acknowledged_work_is_lost_in_simulated_crashes(
    seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Random operations by random nodes, with power cuts at random moments. A
    failing seed fails the same way every time: rerun it with ``-k "[SEED]"``."""
    rng = random.Random(seed)
    path, clock = tmp_path / "j", FakeClock()
    disk = Disk(path, rng)
    monkeypatch.setattr(journal_module, "_fsync", disk.fsync)
    # Nothing is forgotten here, so the end can check every task.
    coord = start(path, clock, attempts=1000, compact_min=3000, retain=1e9)
    disk.crash_chance = 0.05

    submitted: dict[str, bytes] = {}  # acknowledged tasks -> their payload
    accepted: dict[str, bytes] = {}  # acknowledged results
    sent: dict[str, set[bytes]] = {}  # results sent, acknowledged or not
    leases: list[tuple[str, str]] = []  # (lease, task) given to a node
    nodes: list[str] = []

    for step in range(300):
        try:
            match rng.choice(("submit", "acquire", "acquire", "complete", "fail", "time", "node")):
                case "submit":
                    payload = b"%d" % step
                    submitted[coord.submit("echo", payload, {})] = payload
                case "node":
                    nodes.append(register(coord))
                case "acquire" if nodes:
                    if a := coord.acquire(rng.choice(nodes)):
                        assert a.payload == submitted.get(a.task_id, a.payload)
                        assert a.task_id not in accepted, "a finished task was handed out again"
                        leases.append((a.lease_id, a.task_id))
                case "complete" if leases:
                    lease, task = rng.choice(leases)
                    result = b"result %d" % step
                    sent.setdefault(task, set()).add(result)
                    coord.complete(lease, result)
                    # Acknowledged: from now on this task has exactly one result, forever.
                    accepted.setdefault(task, coord.result(task))
                case "fail" if leases:
                    coord.fail(rng.choice(leases)[0], "oops")
                case "time":
                    clock.now += rng.uniform(0, TTL / 2)
        except (StaleLease, UnknownLease, UnknownNode, UnknownTask):
            pass  # a late or forgetful node
        except JournalFailed as e:
            assert isinstance(e.__cause__, Crash)
            coord.close()
            disk.lose_power()
            disk.crash_chance = 0.0  # recovery itself is crash-tested in test_journal
            coord = start(path, clock, attempts=1000, compact_min=3000, retain=1e9)
            disk.crash_chance = 0.05
        chance, disk.crash_chance = disk.crash_chance, 0.0
        for task, result in accepted.items():
            assert coord.result(task) == result
        disk.crash_chance = chance

    # Then the crashes stop, and everything that was promised gets done.
    disk.crash_chance = 0.0
    worker = register(coord)
    clock.now += TTL - 1
    coord.heartbeat(worker, [])
    clock.now += 1.5  # every abandoned lease has expired
    while a := coord.acquire(worker):
        assert a.task_id not in accepted
        sent.setdefault(a.task_id, set()).add(a.payload)
        coord.complete(a.lease_id, a.payload)
    for task in submitted:
        # A result can be saved without its sender ever hearing so, but it must be
        # one that some node really sent for this very task.
        assert coord.result(task) in sent[task]
        assert task not in accepted or coord.result(task) == accepted[task]
    assert not coord._pending and not coord._active
    coord.close()


# ---- a real process, really killed ----------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.skipif(os.name == "nt", reason="no SIGKILL")
def test_killing_the_coordinator_process_loses_nothing(tmp_path: Path) -> None:
    port, admin_port = free_port(), free_port()
    argv = [
        sys.executable, "-m", "lowcomm.cli", "coordinator",
        "--port", str(port), "--admin-port", str(admin_port),
        "--rooms-file", str(tmp_path / "rooms.json"),
        "--lease-ttl", "2", "--max-attempts", "50",
    ]  # fmt: skip
    env = os.environ | {"LOWCOMM_ADMIN_KEY": "admin"}
    log = open(tmp_path / "log", "ab")  # noqa: SIM115
    admin = HttpAdminClient(f"http://127.0.0.1:{admin_port}", key="admin", timeout=5)

    def up() -> bool:
        try:
            admin.list_rooms()
        except OSError:
            return False
        return True

    def launch() -> "subprocess.Popen[bytes]":
        process = subprocess.Popen(argv, env=env, stdout=log, stderr=log)
        try:
            wait_until(up, timeout=30)
        except AssertionError:
            state = f"exit code {process.poll()}"
            pytest.fail(f"no answer, {state}: {(tmp_path / 'log').read_text()[-2000:]}")
        return process

    def slow_upper(payload: bytes) -> bytes:
        time.sleep(0.02)
        return payload.upper()

    process = launch()
    try:
        room = admin.create_room("r")
        url = f"http://127.0.0.1:{port}"
        owner = client(url, room.owner_key)
        payloads = [b"task %d" % i for i in range(60)]
        tasks = [owner.submit("upper", p, {}) for p in payloads]
        handlers = {"upper": slow_upper}
        with (
            running_agent(client(url, room.join_key), handlers),
            running_agent(client(url, room.join_key), handlers),
        ):
            for _ in range(3):
                time.sleep(0.15)
                process.kill()
                process.wait()
                process = launch()
            wait_until(
                lambda: all(owner.status(t).state is TaskState.DONE for t in tasks), timeout=40
            )
        assert [owner.result(t) for t in tasks] == [p.upper() for p in payloads]
    finally:
        process.kill()
        process.wait()
        log.close()


def test_activity_after_a_restart_admits_which_times_are_unknown(tmp_path: Path) -> None:
    clock = FakeClock()
    first = start(tmp_path / "j", clock)
    node = register(first)
    done, running, waiting = (first.submit("echo", b"abc", {}) for _ in range(3))
    first.complete(acquire(first, node).lease_id, b"RESULT")
    acquire(first, node)
    first.close()

    second = start(tmp_path / "j", FakeClock())
    seen = second.activity(10, error_chars=2000)

    tasks = {t.task_id: t for t in seen.tasks}
    assert tasks.keys() == {done, running, waiting}
    assert all(t.submitted_ago is None and t.finished_ago is None for t in seen.tasks)
    assert (tasks[done].result_bytes, tasks[waiting].payload_bytes) == (6, 3)
    (attempt,) = seen.attempts
    assert (attempt.task_id, attempt.started_ago) == (running, None)
    assert [n.joined_seconds for n in second.nodes()] == [None]
    size = second.journal_bytes()
    assert size is not None and size > 0
    second.close()
