import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from lowcomm.connector import wire
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig, TaskState
from lowcomm.connector.errors import (
    BadRequest,
    ConnectorError,
    Forbidden,
    PayloadTooLarge,
    StaleLease,
    TaskNotDone,
    Unauthorized,
    UnknownNode,
    UnknownRoom,
)
from lowcomm.connector.http import (
    DashboardConfig,
    HttpAdminClient,
    HttpCoordinatorClient,
    admin_server,
    room_server,
)
from lowcomm.connector.rooms import RoomRegistry
from tests.connector.conftest import MAX_BODY, CannedServer, ServedRoom, client, serve_room

ADMIN_KEY = "admin-secret"


@pytest.fixture
def served(tmp_path: Path) -> Iterator[ServedRoom]:
    with serve_room(tmp_path / "rooms.json", CoordinatorConfig(lease_ttl=60, max_attempts=2)) as s:
        yield s


def test_full_task_lifecycle_over_http(served: ServedRoom) -> None:
    owner, node_client = served.owner(), served.joiner()
    node = node_client.register({"gpu_count": 1}, ["echo"]).node_id
    payload = bytes(range(256))
    task = owner.submit("echo", payload, {"gpu_count": 1})

    lease = node_client.acquire(node)
    assert lease is not None
    assert (lease.task_id, lease.kind, lease.payload) == (task, "echo", payload)
    assert node_client.heartbeat(node, [lease.lease_id, "gone"]) == {"gone"}

    node_client.complete(lease.lease_id, payload[::-1])
    node_client.complete(lease.lease_id, b"retry is a no-op")

    status = owner.status(task)
    assert (status.state, status.attempts, status.error) == (TaskState.DONE, 1, None)
    assert owner.result(task) == payload[::-1]


def test_owner_can_cancel_and_limit_task_duration_over_http(served: ServedRoom) -> None:
    owner = served.owner()
    limited = owner.submit("echo", b"x", {}, max_seconds=0.5)
    owner.cancel(limited)
    assert owner.status(limited).error == "cancelled"
    with pytest.raises(Forbidden):
        served.joiner().cancel(limited)
    with pytest.raises(BadRequest):
        owner.submit("echo", b"x", {}, max_seconds=-1)


def test_join_key_can_run_nodes_but_not_submit_or_read(served: ServedRoom) -> None:
    joiner = served.joiner()
    joiner.register({}, ["echo"])
    task = served.owner().submit("echo", b"secret prompt", {})

    for call in (
        lambda: joiner.submit("echo", b"", {}),
        lambda: joiner.status(task),
        lambda: joiner.result(task),
    ):
        with pytest.raises(Forbidden):
            call()


def test_owner_key_can_also_run_a_node(served: ServedRoom) -> None:
    owner = served.owner()
    assert owner.acquire(owner.register({}, ["echo"]).node_id) is None


def test_rooms_are_isolated(tmp_path: Path) -> None:
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    a, b = registry.create("a"), registry.create("b")
    with room_server(registry, host="127.0.0.1", port=0, max_body_bytes=MAX_BODY) as server:
        client(server.url, a.owner_key).submit("echo", b"for room a", {})
        b_node = client(server.url, b.join_key)
        node = b_node.register({}, ["echo"]).node_id

        assert b_node.acquire(node) is None
        with pytest.raises(UnknownNode):
            client(server.url, a.join_key).acquire(node)


def test_closed_room_keys_stop_working(served: ServedRoom) -> None:
    served.registry.close(served.room.room_id)
    with pytest.raises(Unauthorized):
        served.joiner().register({}, ["echo"])
    with pytest.raises(Unauthorized):
        served.owner().submit("echo", b"", {})


def test_unknown_key_is_rejected(served: ServedRoom) -> None:
    with pytest.raises(Unauthorized):
        client(served.url, "made-up-key").register({}, ["echo"])


def test_domain_errors_arrive_as_the_same_exception_types(served: ServedRoom) -> None:
    owner = served.owner()
    node = owner.register({}, ["echo"]).node_id
    task = owner.submit("echo", b"", {})
    lease = owner.acquire(node)
    assert lease is not None
    owner.fail(lease.lease_id, "boom")

    with pytest.raises(StaleLease):
        owner.complete(lease.lease_id, b"")
    with pytest.raises(TaskNotDone):
        owner.result(task)
    with pytest.raises(UnknownNode):
        owner.acquire("no-such-node")
    assert owner.status(task).error == "boom"


def _raw_post(url: str, body: bytes, headers: dict[str, str]) -> int:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return int(response.status)
    except urllib.error.HTTPError as e:
        return e.code


def test_missing_key_is_rejected(served: ServedRoom) -> None:
    assert _raw_post(f"{served.url}/rpc/submit", wire.encode({}), {}) == 401


def test_oversized_body_is_rejected(served: ServedRoom) -> None:
    # Far over the limit, so the client is still uploading when the server
    # answers: the answer must still arrive, not a connection reset.
    with pytest.raises(PayloadTooLarge):
        served.owner().submit("echo", b"\0" * (MAX_BODY * 4), {})


def test_unknown_method_and_garbage_body_are_bad_requests(served: ServedRoom) -> None:
    auth = {"Authorization": f"Bearer {served.room.owner_key}"}
    assert _raw_post(f"{served.url}/rpc/nope", wire.encode({}), auth) == 400
    assert _raw_post(f"{served.url}/other", wire.encode({}), auth) == 400
    assert _raw_post(f"{served.url}/rpc/submit", b"garbage", auth) == 400


def test_room_server_has_no_admin_methods(served: ServedRoom) -> None:
    auth = {"Authorization": f"Bearer {served.room.owner_key}"}
    assert _raw_post(f"{served.url}/rpc/create_room", wire.encode({"name": "x"}), auth) == 400
    with pytest.raises(Unauthorized):
        HttpAdminClient(served.url, key=ADMIN_KEY, timeout=5).create_room("x")


def test_malformed_fields_are_bad_requests(served: ServedRoom) -> None:
    with pytest.raises(BadRequest):
        served.owner().register({"gpu_count": "lots"}, ["echo"])  # type: ignore[dict-item]


# ---- admin server -----------------------------------------------------------


@pytest.fixture
def admin(tmp_path: Path) -> Iterator[tuple[str, RoomRegistry]]:
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    with admin_server(registry, admin_key=ADMIN_KEY, port=0) as server:
        yield server.url, registry


def test_admin_creates_lists_and_closes_rooms(admin: tuple[str, RoomRegistry]) -> None:
    url, registry = admin
    api = HttpAdminClient(url, key=ADMIN_KEY, timeout=5)
    room = api.create_room("friends")

    coordinator, _ = registry.authenticate(room.join_key)
    assert coordinator is registry.coordinator(room.room_id)
    [info] = api.list_rooms()
    assert (info.room_id, info.name, info.stats["nodes"]) == (room.room_id, "friends", 0)

    api.close_room(room.room_id)
    assert api.list_rooms() == []
    with pytest.raises(UnknownRoom):
        api.close_room(room.room_id)


def test_admin_rejects_room_keys_and_wrong_admin_keys(admin: tuple[str, RoomRegistry]) -> None:
    url, registry = admin
    room = registry.create("r")
    for key in (room.owner_key, room.join_key, "wrong"):
        with pytest.raises(Unauthorized):
            HttpAdminClient(url, key=key, timeout=5).list_rooms()


def test_admin_server_refuses_to_run_without_a_key(tmp_path: Path) -> None:
    registry = RoomRegistry(tmp_path / "r.json", lambda _: Coordinator(CoordinatorConfig()))
    with pytest.raises(ValueError, match="admin key"):
        admin_server(registry, admin_key="", port=0)


def test_admin_client_only_talks_to_loopback() -> None:
    with pytest.raises(ValueError, match="loopback"):
        HttpAdminClient("https://example.com", key=ADMIN_KEY, timeout=1)


# ---- client safety ----------------------------------------------------------


@pytest.mark.parametrize(
    "url", ["http://example.com:8000", "http://10.0.0.5:8000", "ftp://localhost", "nonsense"]
)
def test_client_refuses_insecure_or_invalid_urls(url: str) -> None:
    with pytest.raises(ValueError):
        HttpCoordinatorClient(url, key="k", timeout=1, max_body_bytes=1)


@pytest.mark.parametrize("url", ["http://127.0.0.1:1", "http://localhost:1", "https://example.com"])
def test_client_accepts_loopback_http_and_any_https(url: str) -> None:
    HttpCoordinatorClient(url, key="k", timeout=1, max_body_bytes=1)


def test_unreachable_coordinator_is_an_os_error() -> None:
    with pytest.raises(OSError):
        client("http://127.0.0.1:1", "k", timeout=1).register({}, ["echo"])


def test_redirects_are_refused_so_the_key_never_follows() -> None:
    with (
        CannedServer(200, b"", {}) as target,
        CannedServer(302, b"", {"Location": f"{target.url}/rpc/register"}) as redirector,
        pytest.raises(ConnectorError, match="redirect") as info,
    ):
        client(redirector.url, "k").register({}, ["echo"])

    assert not isinstance(info.value, OSError)
    assert target.requests == 0


def test_proxy_error_page_counts_as_a_network_failure() -> None:
    with (
        CannedServer(502, b"<html>Bad Gateway</html>", {"Content-Type": "text/html"}) as proxy,
        pytest.raises(OSError),
    ):
        client(proxy.url, "k").register({}, ["echo"])


@pytest.mark.parametrize("status", [200, 404, 503])
def test_any_non_frame_response_counts_as_a_network_failure(status: int) -> None:
    # e.g. a tunnel's "endpoint offline" page (an HTML 404) while the laptop
    # restarts: nodes must wait it out, not exit.
    with CannedServer(status, b"<html>offline</html>", {}) as tunnel, pytest.raises(OSError):
        client(tunnel.url, "k").register({}, ["echo"])


def test_a_re_chunked_response_is_still_read() -> None:
    # A tunnel may replace Content-Length with chunked encoding.
    frame = wire.encode({"node_id": "n", "lease_ttl": 30.0})
    with CannedServer(200, frame, {}, chunked=True) as tunnel:
        assert client(tunnel.url, "k").register({}, ["echo"]).node_id == "n"


def test_an_oversized_chunked_response_is_refused() -> None:
    frame = wire.encode({}, b"\0" * MAX_BODY)
    with CannedServer(200, frame, {}, chunked=True) as tunnel, pytest.raises(PayloadTooLarge):
        client(tunnel.url, "k").register({}, ["echo"])


def test_requests_identify_as_lowcomm_not_a_browser() -> None:
    with CannedServer(200, b"", {}) as server, pytest.raises(OSError):
        client(server.url, "k").register({}, ["echo"])
    [agent] = server.user_agents
    assert agent is not None and agent.startswith("lowcomm/")


class StallsOnHeartbeat:
    """A fake coordinator: registers nodes with a short TTL, then holds every
    heartbeat connection open without answering, like a stuck tunnel."""

    TTL = 0.9

    def __init__(self) -> None:
        release = self.release = threading.Event()
        ttl = self.TTL

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.endswith("/heartbeat"):
                    release.wait()
                    return
                body = wire.encode({"node_id": "n", "lease_ttl": ttl})
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "StallsOnHeartbeat":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join()


def test_stalled_heartbeat_gives_up_well_within_the_lease_ttl() -> None:
    with StallsOnHeartbeat() as server:
        c = client(server.url, "k", timeout=30)
        c.register({}, ["echo"])
        start = time.monotonic()
        with pytest.raises(OSError):
            c.heartbeat("n", [])
        assert time.monotonic() - start < StallsOnHeartbeat.TTL


# ---- dashboard ----------------------------------------------------------------


def _get(url: str, host: str | None = None) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(request, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_pool_shows_every_room_with_its_live_nodes(admin: tuple[str, RoomRegistry]) -> None:
    url, registry = admin
    api = HttpAdminClient(url, key=ADMIN_KEY, timeout=5)
    room = api.create_room("friends")
    registry.coordinator(room.room_id).register({"gpu_count": 2.0}, ["infer"])

    [(info, [node])] = api.pool()
    assert info.name == "friends"
    assert (node.capabilities, node.kinds, node.leases) == ({"gpu_count": 2.0}, ["infer"], 0)


def test_dashboard_page_is_served_with_a_strict_policy(admin: tuple[str, RoomRegistry]) -> None:
    url, _ = admin
    status, headers, body = _get(f"{url}/")
    assert status == 200 and b"lowcomm pool" in body
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert _get(f"{url}/other")[0] == 404


def test_overview_describes_the_pool_without_any_credentials(
    admin: tuple[str, RoomRegistry],
) -> None:
    url, registry = admin
    room = HttpAdminClient(url, key=ADMIN_KEY, timeout=5).create_room("lab")
    coordinator = registry.coordinator(room.room_id)
    node = coordinator.register({"gpu_count": 1}, ["echo"]).node_id
    task = coordinator.submit("echo", b"secret prompt", {"gpu_count": 1})
    lease = coordinator.acquire(node)
    assert lease is not None

    def overview(key: str) -> bytes:
        headers = {"Authorization": f"Bearer {key}"}
        request = urllib.request.Request(f"{url}/rpc/overview", wire.encode({}), headers)
        with urllib.request.urlopen(request, timeout=5) as response:
            body: bytes = response.read()
            return body

    with pytest.raises(urllib.error.HTTPError, match="401"):
        overview("wrong")
    body = overview(ADMIN_KEY)

    rooms: Any = wire.decode(body)[0]["rooms"]
    (shown,) = rooms
    assert (shown["name"], shown["stats"]["leased"], shown["journal_bytes"]) == ("lab", 1, None)
    assert [t["task_id"] for t in shown["tasks"]] == [task]
    assert [(a["node_id"], a["outcome"]) for a in shown["attempts"]] == [(node, "running")]
    for secret in (lease.lease_id, room.owner_key, room.join_key, "secret prompt"):
        assert secret.encode() not in body


def test_admin_server_refuses_requests_addressed_to_another_host(
    admin: tuple[str, RoomRegistry],
) -> None:
    # DNS rebinding: a website resolving its own name to 127.0.0.1.
    url, _ = admin
    port = url.rsplit(":", 1)[1]
    assert _get(f"{url}/", host="evil.example")[0] == 403
    assert _get(f"{url}/", host=f"evil.example:{port}")[0] == 403
    assert _get(f"{url}/", host="127.0.0.1.evil.example")[0] == 403
    # Any loopback name and port: e.g. viewed through `ssh -L 9000:127.0.0.1:8471`.
    for host in ("localhost:9000", "127.0.0.1:9000", "[::1]:9000"):
        assert _get(f"{url}/", host=host)[0] == 200, host
    request = urllib.request.Request(
        f"{url}/rpc/list_rooms",
        data=wire.encode({}),
        headers={"Authorization": f"Bearer {ADMIN_KEY}", "Host": "evil.example"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(request, timeout=5)
    assert info.value.code == 403


def test_room_server_serves_no_page_and_accepts_any_host(served: ServedRoom) -> None:
    # It sits behind tunnels, which forward their own public hostname.
    assert _get(f"{served.url}/")[0] == 404
    request = urllib.request.Request(
        f"{served.url}/rpc/status",
        data=wire.encode({"task_id": "nope"}),
        headers={"Authorization": f"Bearer {served.room.owner_key}", "Host": "x.ngrok.app"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(request, timeout=5)
    assert info.value.code == 404  # reached the coordinator: unknown task


def test_admin_server_refuses_a_public_address(tmp_path: Path) -> None:
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    with pytest.raises(ValueError, match="loopback"):
        admin_server(registry, admin_key=ADMIN_KEY, host="0.0.0.0", port=0)


def test_an_admin_reply_may_be_much_larger_than_a_request(tmp_path: Path) -> None:
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    coordinator = registry.coordinator(registry.create("big").room_id)
    for _ in range(600):
        coordinator.register({"cpu_count": 8.0, "ram_bytes": 16e9}, ["infer"])
    with admin_server(registry, admin_key=ADMIN_KEY, port=0) as server:
        [(_, nodes)] = HttpAdminClient(server.url, key=ADMIN_KEY, timeout=10).pool()
    assert len(nodes) == 600


def test_ipv6_loopback(tmp_path: Path) -> None:
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    try:
        server = admin_server(registry, admin_key=ADMIN_KEY, host="::1", port=0)
    except OSError:
        pytest.skip("no IPv6 here")
    with server:
        assert server.url.startswith("http://[::1]:")
        assert HttpAdminClient(server.url, key=ADMIN_KEY, timeout=5).list_rooms() == []


def test_silent_connections_are_closed_after_the_idle_timeout(tmp_path: Path) -> None:
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    with room_server(
        registry, host="127.0.0.1", port=0, max_body_bytes=MAX_BODY, idle_timeout=0.2
    ) as server:
        address = ("127.0.0.1", int(server.url.rsplit(":", 1)[1]))
        with socket.create_connection(address, timeout=5) as conn:
            assert conn.recv(1) == b""


@pytest.mark.parametrize(
    "bad", [{"refresh_seconds": 0}, {"rows": 0}, {"windows": ()}, {"windows": (0,)}]
)
def test_dashboard_settings_are_checked(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="dashboard"):
        DashboardConfig(**bad)


def test_starting_a_server_needs_no_dns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def lookup(name: str = "") -> str:
        raise AssertionError(f"looked up {name!r}")

    monkeypatch.setattr(socket, "getfqdn", lookup)
    with serve_room(tmp_path / "rooms.json", CoordinatorConfig()) as served:
        served.joiner().register({}, ["echo"])
