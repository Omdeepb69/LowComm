import socket
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

from lowcomm.connector.agent import AgentConfig, Backoff, NodeAgent, NodeAPI
from lowcomm.connector.coordinator import (
    Assignment,
    Coordinator,
    CoordinatorConfig,
    Registration,
    TaskState,
)
from lowcomm.connector.errors import ConnectorError, PayloadTooLarge, Unauthorized
from lowcomm.connector.http import RpcServer, room_server
from lowcomm.connector.rooms import RoomRegistry
from tests.connector.conftest import (
    FAST_AGENT,
    MAX_BODY,
    CannedServer,
    client,
    running_agent,
    serve_room,
    wait_until,
)

TTL = 0.3


def upper(payload: bytes) -> bytes:
    return payload.upper()


def make_coordinator(_: str = "", max_attempts: int = 3) -> Coordinator:
    return Coordinator(CoordinatorConfig(lease_ttl=TTL, max_attempts=max_attempts))


def run_tasks(coordinator: Coordinator, api: NodeAPI, n: int) -> list[bytes]:
    tasks = [coordinator.submit("upper", f"task {i}".encode(), {}) for i in range(n)]
    with running_agent(api, {"upper": upper}):
        wait_until(lambda: all(coordinator.status(t).state is TaskState.DONE for t in tasks))
    return [coordinator.result(t) for t in tasks]


def test_in_process_and_http_give_identical_results(tmp_path: Path) -> None:
    in_process = make_coordinator()
    direct = run_tasks(in_process, in_process, 5)

    config = CoordinatorConfig(lease_ttl=TTL, max_attempts=3)
    with serve_room(tmp_path / "rooms.json", config) as served:
        via_network = run_tasks(served.coordinator, served.joiner(), 5)

    assert direct == via_network == [f"TASK {i}".encode() for i in range(5)]


def test_dead_nodes_task_is_finished_by_a_live_one() -> None:
    coordinator = make_coordinator()
    task = coordinator.submit("upper", b"orphan", {})
    dead = coordinator.register({}, ["upper"]).node_id
    assert coordinator.acquire(dead) is not None  # then never heartbeats again

    with running_agent(coordinator, {"upper": upper}):
        wait_until(lambda: coordinator.status(task).state is TaskState.DONE)

    assert coordinator.result(task) == b"ORPHAN"
    assert coordinator.status(task).attempts == 2


def test_heartbeats_keep_a_long_task_alive() -> None:
    coordinator = make_coordinator()
    task = coordinator.submit("slow", b"", {})

    def slow(_: bytes) -> bytes:
        threading.Event().wait(4 * TTL)  # stands in for real work outlasting the TTL
        return b"done"

    with running_agent(coordinator, {"slow": slow}):
        wait_until(lambda: coordinator.status(task).state is TaskState.DONE)

    assert coordinator.status(task).attempts == 1


def test_crashing_workload_is_reported_and_the_agent_keeps_working() -> None:
    coordinator = make_coordinator(max_attempts=2)

    def crash(_: bytes) -> bytes:
        raise RuntimeError("out of memory")

    bad = coordinator.submit("crash", b"", {})
    good = coordinator.submit("upper", b"fine", {})
    with running_agent(coordinator, {"crash": crash, "upper": upper}):
        wait_until(lambda: coordinator.status(bad).state is TaskState.FAILED)
        wait_until(lambda: coordinator.status(good).state is TaskState.DONE)

    status = coordinator.status(bad)
    assert (status.attempts, status.error) == (2, "RuntimeError: out of memory")
    assert coordinator.result(good) == b"FINE"


def test_agent_only_receives_kinds_it_can_run() -> None:
    coordinator = make_coordinator()
    other = coordinator.submit("other", b"", {})
    mine = coordinator.submit("upper", b"x", {})
    with running_agent(coordinator, {"upper": upper}):
        wait_until(lambda: coordinator.status(mine).state is TaskState.DONE)
    assert coordinator.status(other).state is TaskState.PENDING


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_agent_survives_a_coordinator_restart(tmp_path: Path) -> None:
    port = _free_port()
    rooms_file = tmp_path / "rooms.json"
    first = RoomRegistry(rooms_file, make_coordinator)
    room = first.create("r")
    api = client(f"http://127.0.0.1:{port}", room.join_key, timeout=1)

    def serve(registry: RoomRegistry) -> RpcServer:
        return room_server(registry, host="127.0.0.1", port=port, max_body_bytes=MAX_BODY)

    with running_agent(api, {"upper": upper}):
        with serve(first):
            before = first.coordinator(room.room_id).submit("upper", b"before", {})
            wait_until(
                lambda: first.coordinator(room.room_id).status(before).state is TaskState.DONE
            )
        # Down: the agent sees connection errors and backs off. Back up with the
        # room reloaded from disk (same key) but no memory of the node, so the
        # agent re-registers.
        second = RoomRegistry(rooms_file, make_coordinator)
        coordinator = second.coordinator(room.room_id)
        with serve(second):
            after = coordinator.submit("upper", b"after", {})
            wait_until(lambda: coordinator.status(after).state is TaskState.DONE)

    assert coordinator.result(after) == b"AFTER"


def test_backoff_grows_then_caps() -> None:
    class Ceiling:
        def uniform(self, low: float, high: float) -> float:
            return high

    backoff = Backoff(1.0, 5.0, Ceiling())  # type: ignore[arg-type]
    assert [backoff.next() for _ in range(5)] == [1.0, 2.0, 4.0, 5.0, 5.0]
    backoff.reset()
    assert backoff.next() == 1.0


def test_agent_requires_a_handler() -> None:
    with pytest.raises(ValueError):
        NodeAgent(make_coordinator(), {}, {}, AgentConfig(), threading.Event())


def test_agent_backs_off_through_a_proxy_error_and_recovers(tmp_path: Path) -> None:
    port = _free_port()
    registry = RoomRegistry(tmp_path / "rooms.json", make_coordinator)
    room = registry.create("r")
    api = client(f"http://127.0.0.1:{port}", room.join_key, timeout=1)
    with running_agent(api, {"upper": upper}):
        with CannedServer(502, b"<html>origin down</html>", {}, port=port) as proxy:
            wait_until(lambda: proxy.requests >= 2)  # retried, did not crash
        with room_server(registry, host="127.0.0.1", port=port, max_body_bytes=MAX_BODY):
            coordinator = registry.coordinator(room.room_id)
            task = coordinator.submit("upper", b"up again", {})
            wait_until(lambda: coordinator.status(task).state is TaskState.DONE)


def test_closing_the_room_stops_its_nodes_loudly(tmp_path: Path) -> None:
    with serve_room(tmp_path / "rooms.json", CoordinatorConfig(lease_ttl=TTL)) as served:
        agent = NodeAgent(served.joiner(), {"upper": upper}, {}, FAST_AGENT, threading.Event())
        errors: list[BaseException] = []

        def run() -> None:
            try:
                agent.run()
            except Unauthorized as e:
                errors.append(e)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        wait_until(lambda: served.coordinator.stats()["nodes"] == 1)
        served.registry.close(served.room.room_id)
        thread.join(timeout=10)

    assert not thread.is_alive()
    assert len(errors) == 1


class RejectingAPI:
    """Delegates to a real coordinator, but the coordinator rejects every result."""

    def __init__(self, coordinator: Coordinator) -> None:
        self.coordinator = coordinator
        self.acquires = 0

    def register(self, capabilities: Mapping[str, float], kinds: Iterable[str]) -> Registration:
        return self.coordinator.register(capabilities, kinds)

    def heartbeat(self, node_id: str, lease_ids: Iterable[str]) -> frozenset[str]:
        return self.coordinator.heartbeat(node_id, lease_ids)

    def acquire(self, node_id: str) -> Assignment | None:
        self.acquires += 1
        return self.coordinator.acquire(node_id)

    def complete(self, lease_id: str, result: bytes) -> None:
        raise PayloadTooLarge("result too large")

    def fail(self, lease_id: str, reason: str) -> None:
        self.coordinator.fail(lease_id, reason)


def test_too_large_result_fails_the_task_with_the_reason() -> None:
    coordinator = make_coordinator()
    task = coordinator.submit("upper", b"x", {})
    api = RejectingAPI(coordinator)
    with running_agent(api, {"upper": upper}):
        wait_until(lambda: coordinator.status(task).state is TaskState.FAILED)
    assert coordinator.status(task).error == "result too large: result too large"
    assert coordinator.status(task).attempts == 3  # failed fast, not left to expire


def test_unrecoverable_error_stops_the_agent_instead_of_hanging() -> None:
    class BrokenAPI(RejectingAPI):
        def acquire(self, node_id: str) -> Assignment | None:
            raise ConnectorError("coordinator bug")

    agent = NodeAgent(
        BrokenAPI(make_coordinator()), {"upper": upper}, {}, FAST_AGENT, threading.Event()
    )
    errors: list[BaseException] = []

    def run() -> None:
        try:
            agent.run()
        except ConnectorError as e:
            errors.append(e)

    thread = threading.Thread(target=run, daemon=True)  # a hang must fail, not block
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert [str(e) for e in errors] == ["coordinator bug"]


def test_delayed_heartbeats_are_reported_before_the_lease_is_lost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    coordinator = make_coordinator()
    task = coordinator.submit("slow", b"", {})

    class SlowHeartbeats(RejectingAPI):
        def complete(self, lease_id: str, result: bytes) -> None:
            self.coordinator.complete(lease_id, result)

        def heartbeat(self, node_id: str, lease_ids: Iterable[str]) -> frozenset[str]:
            threading.Event().wait(TTL)  # stands in for a starved heartbeat thread
            return self.coordinator.heartbeat(node_id, lease_ids)

    def slow(_: bytes) -> bytes:
        threading.Event().wait(3 * TTL)
        return b"done"

    with caplog.at_level("WARNING"), running_agent(SlowHeartbeats(coordinator), {"slow": slow}):
        wait_until(lambda: coordinator.status(task).state in (TaskState.DONE, TaskState.FAILED))

    assert any("heartbeat delayed" in r.message for r in caplog.records)


def test_a_heartbeat_crossing_a_lost_acknowledgement_is_not_a_lost_lease(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Seen through ngrok: the result reaches the coordinator but the reply is
    # lost, and a heartbeat naming the (now released) lease lands before the
    # agent's retry.
    coordinator = make_coordinator()
    task = coordinator.submit("upper", b"x", {})
    crossed = threading.Event()

    class LostAcknowledgement(RejectingAPI):
        def heartbeat(self, node_id: str, lease_ids: Iterable[str]) -> frozenset[str]:
            lost = self.coordinator.heartbeat(node_id, lease_ids)
            if lost:
                crossed.set()
            return lost

        def complete(self, lease_id: str, result: bytes) -> None:
            self.coordinator.complete(lease_id, result)
            if not crossed.is_set():
                crossed.wait(5)
                raise ConnectionError("reply lost")

    with (
        caplog.at_level("WARNING"),
        running_agent(LostAcknowledgement(coordinator), {"upper": upper}),
    ):
        wait_until(lambda: coordinator.status(task).state is TaskState.DONE)
        wait_until(crossed.is_set)

    assert not any("leases lost" in r.message for r in caplog.records)
