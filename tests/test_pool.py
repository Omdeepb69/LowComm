import threading
import time
from pathlib import Path

import pytest

import lowcomm
from lowcomm import settings
from lowcomm.connector.agent import AgentConfig
from lowcomm.connector.batch import JobFailed
from lowcomm.connector.coordinator import CoordinatorConfig
from lowcomm.connector.rooms import RoomCode
from tests.connector.conftest import serve_room


def broken(payload: bytes) -> bytes:
    raise ValueError("no")


def test_local_pool_returns_results_in_order() -> None:
    def slow_first(payload: bytes) -> bytes:
        time.sleep(0.05 if payload == b"0" else 0)
        return payload * 2

    with lowcomm.local_pool({"double": slow_first}) as api:
        payloads = [str(i).encode() for i in range(10)]
        assert lowcomm.map_tasks("double", payloads, api=api) == [p * 2 for p in payloads]


def test_local_pool_routes_by_capability() -> None:
    def where(payload: bytes) -> bytes:
        return threading.current_thread().name.encode()

    with lowcomm.local_pool({"where": where}, [{}, {"gpu_count": 1}]) as api:
        ran_on = lowcomm.map_tasks("where", [b""] * 5, api=api, require={"gpu_count": 1})
    assert set(ran_on) == {b"node-1"}


def test_a_failed_job_cancels_what_is_left() -> None:
    handlers = {"broken": broken, "slow": lambda p: p}
    with lowcomm.local_pool(handlers, config=CoordinatorConfig(max_attempts=1)) as api:
        with pytest.raises(JobFailed, match="no"):
            lowcomm.map_tasks("broken", [b""] * 50, api=api)
        assert api.stats()["pending"] == 0


def test_connect_reads_the_code_and_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match=settings.CODE_ENV):
        lowcomm.connect()
    code = RoomCode("https://old.example", "key")
    monkeypatch.setenv(settings.CODE_ENV, code.encode())
    monkeypatch.setenv("LOWCOMM_HTTP_TIMEOUT", "7")
    client = lowcomm.connect()
    assert (client._base, client._timeout) == ("https://old.example", 7.0)
    # A tunnel's new address, without a new code.
    monkeypatch.setenv("LOWCOMM_URL", "https://new.example")
    assert lowcomm.connect()._base == "https://new.example"
    assert lowcomm.connect(code, url="https://arg.example")._base == "https://arg.example"


def test_serve_and_map_over_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOWCOMM_POLL_INTERVAL", "0.01")
    with serve_room(tmp_path / "rooms.json", CoordinatorConfig()) as room:
        stop = threading.Event()
        monkeypatch.setenv(settings.CODE_ENV, RoomCode(room.url, room.room.join_key).encode())
        node = threading.Thread(
            target=lowcomm.serve, args=({"shout": bytes.upper},),
            kwargs={"api": lowcomm.connect(), "stop": stop, "capabilities": {"ssd": 1}},
        )  # fmt: skip
        node.start()
        monkeypatch.setenv(settings.CODE_ENV, RoomCode(room.url, room.room.owner_key).encode())
        try:
            results = lowcomm.map_tasks(
                "shout", [b"a", b"b"], require={"ssd": 1}, poll_interval=0.01, timeout=20
            )
        finally:
            stop.set()
            node.join(timeout=10)
        assert results == [b"A", b"B"]
        assert not node.is_alive()


def test_ctrl_c_ends_serve_quietly() -> None:
    def interrupted(payload: bytes) -> bytes:
        raise KeyboardInterrupt

    from lowcomm.connector.coordinator import Coordinator

    coordinator = Coordinator(CoordinatorConfig())
    coordinator.submit("x", b"", {})
    lowcomm.serve({"x": interrupted}, api=coordinator, config=AgentConfig(poll_interval=0.01))
