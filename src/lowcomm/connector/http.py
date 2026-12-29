"""HTTP transport: the coordinator served over HTTP, and clients for it.

Every call is ``POST /rpc/<method>`` with a wire frame as the body and a frame
as the response. Nodes only ever make outbound requests, so they work from
behind NAT. Auth is a bearer key and fails closed:

- The **room server** is the one you expose (directly or through a tunnel).
  A key maps to a room and a role. Each method lists the roles allowed to call
  it, and a method that isn't listed doesn't exist.
- The **admin server** creates and closes rooms. It only ever listens on
  loopback, because a tunnel delivers internet traffic from 127.0.0.1 and
  would make a loopback check meaningless on a shared port.

Over the internet the room server needs TLS: from a tunnel, or its own
(see ``tls``). Clients refuse plain HTTP to anything but loopback, so keys
never travel in clear text, and never follow redirects, which would carry the
key to whatever URL the redirect names.
"""

import hmac
import http.client
import ipaddress
import logging
import socket
import socketserver
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from types import TracebackType
from typing import Self

from lowcomm._version import __version__
from lowcomm.connector import wire
from lowcomm.connector.coordinator import (
    Assignment,
    Coordinator,
    NodeInfo,
    Registration,
    TaskState,
    TaskStatus,
)
from lowcomm.connector.errors import (
    ERRORS,
    BadRequest,
    ConnectorError,
    Forbidden,
    PayloadTooLarge,
    Unauthorized,
    UnknownRoom,
)
from lowcomm.connector.journal import JournalFailed
from lowcomm.connector.rooms import NewRoom, Role, RoomInfo, RoomRegistry
from lowcomm.connector.tls import PIN_PATTERN, PinnedHTTPSHandler

log = logging.getLogger(__name__)

USER_AGENT = f"lowcomm/{__version__}"
DEFAULT_IDLE_TIMEOUT = 60.0
"""Seconds a connection may sit idle (or mid-handshake) before it is closed."""
LINGER_SECONDS = 2.0
"""After rejecting a request, how long to keep reading what the client sends."""
LOOPBACK = "127.0.0.1"

HTTP_STATUS: dict[str, int] = {
    "bad_request": 400,
    "unauthorized": 401,
    "forbidden": 403,
    "unknown_node": 404,
    "unknown_lease": 404,
    "unknown_task": 404,
    "unknown_room": 404,
    "stale_lease": 409,
    "task_not_done": 409,
    "payload_too_large": 413,
}

Response = tuple[dict[str, object], bytes]
Endpoint = Callable[[wire.Meta, bytes], Response]
Dispatch = Callable[[str, str], Endpoint]
"""(key, method) -> endpoint. Raises Unauthorized, Forbidden or BadRequest."""


# ---- room methods: decode meta -> coordinator call -> encode response -------


def _register(c: Coordinator, m: wire.Meta, _: bytes) -> Response:
    reg = c.register(wire.get_float_map(m, "capabilities"), wire.get_str_list(m, "kinds"))
    return {"node_id": reg.node_id, "lease_ttl": reg.lease_ttl}, b""


def _heartbeat(c: Coordinator, m: wire.Meta, _: bytes) -> Response:
    lost = c.heartbeat(wire.get_str(m, "node_id"), wire.get_str_list(m, "lease_ids"))
    return {"lost": sorted(lost)}, b""


def _acquire(c: Coordinator, m: wire.Meta, _: bytes) -> Response:
    a = c.acquire(wire.get_str(m, "node_id"))
    if a is None:
        return {"assigned": False}, b""
    meta = {"assigned": True, "lease_id": a.lease_id, "task_id": a.task_id, "kind": a.kind}
    return meta, a.payload


def _complete(c: Coordinator, m: wire.Meta, payload: bytes) -> Response:
    c.complete(wire.get_str(m, "lease_id"), payload)
    return {}, b""


def _fail(c: Coordinator, m: wire.Meta, _: bytes) -> Response:
    c.fail(wire.get_str(m, "lease_id"), wire.get_str(m, "reason"))
    return {}, b""


def _submit(c: Coordinator, m: wire.Meta, payload: bytes) -> Response:
    max_seconds = None if m.get("max_seconds") is None else wire.get_float(m, "max_seconds")
    task_id = c.submit(
        wire.get_str(m, "kind"), payload, wire.get_float_map(m, "requirements"), max_seconds
    )
    return {"task_id": task_id}, b""


def _cancel(c: Coordinator, m: wire.Meta, _: bytes) -> Response:
    c.cancel(wire.get_str(m, "task_id"))
    return {}, b""


def _status(c: Coordinator, m: wire.Meta, _: bytes) -> Response:
    s = c.status(wire.get_str(m, "task_id"))
    return {"state": s.state.value, "attempts": s.attempts, "error": s.error}, b""


def _result(c: Coordinator, m: wire.Meta, _: bytes) -> Response:
    return {}, c.result(wire.get_str(m, "task_id"))


NODE = frozenset({Role.OWNER, Role.JOIN})
OWNER = frozenset({Role.OWNER})

ROOM_RPCS: dict[
    str, tuple[frozenset[Role], Callable[[Coordinator, wire.Meta, bytes], Response]]
] = {
    "register": (NODE, _register),
    "heartbeat": (NODE, _heartbeat),
    "acquire": (NODE, _acquire),
    "complete": (NODE, _complete),
    "fail": (NODE, _fail),
    "submit": (OWNER, _submit),
    "cancel": (OWNER, _cancel),
    "status": (OWNER, _status),
    "result": (OWNER, _result),
}


def room_dispatch(registry: RoomRegistry) -> Dispatch:
    def dispatch(key: str, method: str) -> Endpoint:
        coordinator, role = registry.authenticate(key)
        entry = ROOM_RPCS.get(method)
        if entry is None:
            raise BadRequest(f"unknown method {method!r}")
        roles, rpc = entry
        if role not in roles:
            raise Forbidden(f"a {role} key may not call {method!r}")
        return partial(rpc, coordinator)

    return dispatch


# ---- admin methods ----------------------------------------------------------


@dataclass(frozen=True)
class DashboardConfig:
    refresh_seconds: float = 2.0
    windows: tuple[float, ...] = (300.0, 900.0, 3600.0)
    """The time spans to choose from, in seconds. The middle one is shown first."""
    rows: int = 25
    """Tasks listed before "Show more"."""
    history: int = 300
    """Waiting tasks, finished tasks and ended attempts sent per room."""
    error_chars: int = 2000
    """Longer error text is cut to this."""

    def __post_init__(self) -> None:
        if self.refresh_seconds <= 0 or min(self.rows, self.history, self.error_chars) < 1:
            raise ValueError("the dashboard's refresh, rows, history and error_chars must be > 0")
        if not self.windows or min(self.windows) <= 0:
            raise ValueError("the dashboard needs at least one time window, in seconds")


@dataclass(frozen=True)
class Admin:
    registry: RoomRegistry
    tls_pin: str | None = None
    """Fingerprint of the room server's self-signed certificate, if it has one."""
    room_url: str | None = None
    """Where the room server listens, as seen from this machine."""
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    started_at: float = field(default_factory=time.monotonic)


def _room_dict(room: NewRoom) -> dict[str, object]:
    return {
        "room_id": room.room_id,
        "name": room.name,
        "owner_key": room.owner_key,
        "join_key": room.join_key,
    }


def _create_room(a: Admin, m: wire.Meta, _: bytes) -> Response:
    return _room_dict(a.registry.create(wire.get_str(m, "name"))), b""


def _close_room(a: Admin, m: wire.Meta, _: bytes) -> Response:
    a.registry.close(wire.get_str(m, "room_id"))
    return {}, b""


def _list_rooms(a: Admin, m: wire.Meta, _: bytes) -> Response:
    rooms = [{"room_id": i.room_id, "name": i.name, "stats": i.stats} for i in a.registry.rooms()]
    return {"rooms": rooms}, b""


def _open_rooms(a: Admin) -> Iterator[tuple[RoomInfo, Coordinator]]:
    for info in a.registry.rooms():
        try:
            yield info, a.registry.coordinator(info.room_id)
        except UnknownRoom:
            continue  # closed since rooms() listed it


def _room_state(info: RoomInfo, coordinator: Coordinator) -> dict[str, object]:
    return {
        "room_id": info.room_id,
        "name": info.name,
        "stats": info.stats,
        "lease_ttl": coordinator.config.lease_ttl,
        "nodes": [asdict(node) for node in coordinator.nodes()],
    }


def _pool(a: Admin, m: wire.Meta, _: bytes) -> Response:
    """Every room with its task counts and live nodes."""
    return {"rooms": [_room_state(info, c) for info, c in _open_rooms(a)]}, b""


def _overview(a: Admin, m: wire.Meta, _: bytes) -> Response:
    """Everything the dashboard shows: ``pool`` plus recent tasks and attempts."""
    shown = a.dashboard
    rooms = [
        _room_state(info, c)
        | asdict(c.activity(shown.history, shown.error_chars))
        | {
            "limit": shown.history,
            "max_attempts": c.config.max_attempts,
            "journal_bytes": c.journal_bytes(),
        }
        for info, c in _open_rooms(a)
    ]
    uptime = time.monotonic() - a.started_at
    view = {
        "refresh_seconds": shown.refresh_seconds,
        "windows": sorted(set(shown.windows)),
        "rows": shown.rows,
    }
    return {
        "version": __version__,
        "uptime_seconds": uptime,
        "dashboard": view,
        "rooms": rooms,
    }, b""


def _tls_pin(a: Admin, m: wire.Meta, _: bytes) -> Response:
    return {"pin": a.tls_pin}, b""


def _room_url(a: Admin, m: wire.Meta, _: bytes) -> Response:
    return {"url": a.room_url}, b""


ADMIN_RPCS: dict[str, Callable[[Admin, wire.Meta, bytes], Response]] = {
    "create_room": _create_room,
    "close_room": _close_room,
    "list_rooms": _list_rooms,
    "tls_pin": _tls_pin,
    "room_url": _room_url,
    "pool": _pool,
    "overview": _overview,
}


def admin_dispatch(admin: Admin, admin_key: str) -> Dispatch:
    if not admin_key:
        raise ValueError("an admin key is required; the admin server never runs open")
    expected = admin_key.encode()

    def dispatch(key: str, method: str) -> Endpoint:
        if not hmac.compare_digest(key.encode(), expected):
            raise Unauthorized("invalid key")
        rpc = ADMIN_RPCS.get(method)
        if rpc is None:
            raise BadRequest(f"unknown method {method!r}")
        return partial(rpc, admin)

    return dispatch


# ---- the server ---------------------------------------------------------------


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        dispatch: Dispatch,
        max_body: int,
        tls: ssl.SSLContext | None,
        page: bytes | None,
        loopback_only: bool,
        idle_timeout: float,
    ) -> None:
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        self.idle_timeout = idle_timeout
        super().__init__(address, _Handler)
        self.dispatch = dispatch
        self.max_body = max_body
        self.tls = tls
        self.page = page
        self.loopback_only = loopback_only

    def server_bind(self) -> None:
        # HTTPServer also looks up this machine's name in DNS, which nothing here
        # uses and which can hold up the start by many seconds (often on macOS).
        socketserver.TCPServer.server_bind(self)

    def finish_request(self, request: socket.socket, client_address: object) -> None:  # type: ignore[override]
        if self.tls is None:
            super().finish_request(request, client_address)
            return
        # The handshake runs here, on the connection's own thread. Done at
        # accept() instead, one client that connects and sends nothing would
        # stall every other client.
        try:
            request.settimeout(self.idle_timeout)
            conn = self.tls.wrap_socket(request, server_side=True)
        except OSError as e:
            log.debug("TLS handshake with %s failed: %s", client_address, e)
            return
        with conn:
            super().finish_request(conn, client_address)


class _ClientGone(Exception):
    pass


def _error_frame(code: str, message: str) -> bytes:
    return wire.encode({"error": code, "message": message})


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self.server.idle_timeout)

    def do_POST(self) -> None:
        try:
            status, body = 200, wire.encode(*self._handle())
        except _ClientGone:
            self.close_connection = True
            return
        except JournalFailed:
            # Hang up without an answer. The change may or may not be on disk, so
            # both "ok" and "error" could be lies; a dead connection makes the
            # client retry, against the restarted coordinator.
            self.close_connection = True
            return
        except ConnectorError as e:
            status, body = HTTP_STATUS.get(e.code, 500), _error_frame(e.code, str(e))
        except Exception:
            log.exception("rpc %s failed", self.path)
            status, body = 500, _error_frame(ConnectorError.code, "internal error")
        try:
            self._send(status, body)
        except OSError as e:
            # e.g. the client timed out and hung up; it sees a network failure.
            log.info(
                "%s went away before the response to %s: %s", self.address_string(), self.path, e
            )
            self.close_connection = True

    def do_GET(self) -> None:
        if self.server.page is None or self.path not in ("/", "/index.html"):
            self._send(404, b"not found", "text/plain")
        elif not self._host_allowed():
            self._send(403, b"forbidden Host header", "text/plain")
        else:
            self._send(200, self.server.page, "text/html; charset=utf-8", PAGE_HEADERS)

    def _host_allowed(self) -> bool:
        """On a loopback-only server, only accept requests addressed to loopback.

        A web page you visit can point its own domain name at 127.0.0.1 (DNS
        rebinding) and then talk to this server as if it were same-origin. Its
        requests still carry its own domain in the Host header, so refuse them.
        Any port is fine: through ``ssh -L 9000:127.0.0.1:8471`` the browser
        sends ``localhost:9000``.
        """
        if not self.server.loopback_only:
            return True
        host = urllib.parse.urlsplit(f"//{self.headers.get('Host', '')}").hostname
        return host is not None and is_loopback(host)

    def _handle(self) -> Response:
        if not self._host_allowed():
            raise Forbidden("forbidden Host header")
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            raise Unauthorized("missing key")
        method = self.path.removeprefix("/rpc/")
        if method == self.path:
            raise BadRequest(f"unknown path {self.path}")
        # Authenticate and authorize before reading the body.
        endpoint = self.server.dispatch(auth.removeprefix("Bearer "), method)
        length = self.headers.get("Content-Length")
        if length is None or not length.isdigit():
            raise BadRequest("Content-Length is required")
        if int(length) > self.server.max_body:
            raise PayloadTooLarge(f"body of {length} bytes exceeds {self.server.max_body}")
        try:
            body = self.rfile.read(int(length))
        except OSError as e:
            log.info("%s went away while sending %s: %s", self.address_string(), self.path, e)
            raise _ClientGone from e
        return endpoint(*wire.decode(body))

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/octet-stream",
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        if status != 200:
            # The request body may be unread (e.g. rejected as too large).
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)
        if status != 200:
            self._linger()

    def _linger(self) -> None:
        """Discard what the client is still sending, for a bounded time.

        Closing a socket with unread data makes the kernel reset the
        connection, and the reset can destroy our error response before the
        client (still uploading) reads it. So: stop writing, drain, then close.
        """
        deadline = time.monotonic() + LINGER_SECONDS
        try:
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(LINGER_SECONDS)
            while time.monotonic() < deadline and self.connection.recv(1 << 16):
                pass
        except OSError:
            pass

    def log_message(self, format: str, *args: object) -> None:
        log.debug("%s %s", self.address_string(), format % args)


class RpcServer:
    """Serve a dispatch table over HTTP on a background thread. A context manager."""

    def __init__(
        self,
        dispatch: Dispatch,
        *,
        host: str,
        port: int,
        max_body_bytes: int,
        tls: ssl.SSLContext | None = None,
        page: bytes | None = None,
        loopback_only: bool = False,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    ) -> None:
        """``page`` is served at ``GET /``. ``loopback_only`` refuses requests
        whose Host header isn't a loopback address."""
        self._httpd = _Server(
            (host, port), dispatch, max_body_bytes, tls, page, loopback_only, idle_timeout
        )
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        scheme = "http" if self._httpd.tls is None else "https"
        return f"{scheme}://{url_host(str(host))}:{port}"

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self, exc: type[BaseException] | None, val: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join()


def room_server(
    registry: RoomRegistry,
    *,
    host: str,
    port: int,
    max_body_bytes: int,
    tls: ssl.SSLContext | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
) -> RpcServer:
    return RpcServer(
        room_dispatch(registry),
        host=host,
        port=port,
        max_body_bytes=max_body_bytes,
        tls=tls,
        idle_timeout=idle_timeout,
    )


ADMIN_MAX_REQUEST = 1 << 16  # admin calls carry a few small fields
ADMIN_MAX_REPLY = 64 << 20  # but a reply describes every node of every room
DASHBOARD = resources.files("lowcomm.connector").joinpath("dashboard.html").read_bytes()
PAGE_HEADERS = {
    # The page loads nothing from anywhere and talks only to this server.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
        "form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def admin_server(
    registry: RoomRegistry,
    *,
    admin_key: str,
    port: int,
    host: str = LOOPBACK,
    tls_pin: str | None = None,
    room_url: str | None = None,
    dashboard: DashboardConfig | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
) -> RpcServer:
    """``host`` may be any loopback address, and nothing else: whoever reaches this
    server with the key controls every room."""
    if not is_loopback(host):
        raise ValueError(f"the admin server only listens on loopback, not {host}")
    admin = Admin(registry, tls_pin, room_url, dashboard or DashboardConfig())
    return RpcServer(
        admin_dispatch(admin, admin_key),
        host=host,
        port=port,
        max_body_bytes=ADMIN_MAX_REQUEST,
        page=DASHBOARD,
        loopback_only=True,
        idle_timeout=idle_timeout,
    )


# ---- clients ------------------------------------------------------------------


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None  # urllib then raises HTTPError with the 3xx status


def url_host(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_url(url: str) -> None:
    """Raise ValueError unless ``url`` is https, or plain http to loopback."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname is None:
        raise ValueError(f"invalid coordinator url {url!r}")
    if parts.scheme == "http" and not is_loopback(parts.hostname):
        raise ValueError("plain http is only allowed to loopback; use https")


class _HttpClient:
    """Shared request logic. Network failures surface as ``OSError``; the caller
    decides whether to retry.

    With a ``pin``, the server must present exactly the certificate with that
    SHA-256 fingerprint (see ``tls``); otherwise normal CA verification applies.
    """

    def __init__(
        self,
        url: str,
        *,
        key: str,
        timeout: float,
        max_body_bytes: int,
        pin: str | None = None,
    ) -> None:
        validate_url(url)
        if not key:
            raise ValueError("a key is required")
        handlers: list[urllib.request.BaseHandler] = [_RefuseRedirects()]
        if pin is not None:
            if urllib.parse.urlsplit(url).scheme != "https":
                raise ValueError("a certificate pin needs an https url")
            handlers.append(PinnedHTTPSHandler(pin))
        self._base = url.rstrip("/")
        self._auth = f"Bearer {key}"
        self._timeout = timeout
        self._max_body = max_body_bytes
        self._opener = urllib.request.build_opener(*handlers)

    def _call(
        self,
        method: str,
        meta: Mapping[str, object],
        payload: bytes = b"",
        timeout: float | None = None,
    ) -> tuple[wire.Meta, bytes]:
        request = urllib.request.Request(
            f"{self._base}/rpc/{method}",
            data=wire.encode(meta, payload),
            headers={
                "Authorization": self._auth,
                "Content-Type": "application/octet-stream",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        try:
            # The timeout bounds each socket operation (connect, each read).
            with self._opener.open(request, timeout=timeout or self._timeout) as response:
                return self._frame(response, response.status)
        except urllib.error.HTTPError as e:
            raise self._error(e) from None
        except http.client.HTTPException as e:
            # Truncated or malformed response: a network failure, so retryable.
            raise ConnectionError(f"bad response from coordinator: {e!r}") from e

    def _frame(
        self, response: http.client.HTTPResponse | urllib.error.HTTPError, status: int
    ) -> tuple[wire.Meta, bytes]:
        """Read and decode a response body, which our server always sends as a frame.

        Anything else came from something in between: a tunnel whose endpoint
        is offline, a proxy whose origin is down, a captive portal. That is a
        network failure, so it is retryable whatever the status code. The
        body may arrive chunked (a proxy may re-frame it), so the size limit
        is enforced on what is actually read.
        """
        length = response.headers.get("Content-Length")
        if length is not None and length.isdigit() and int(length) > self._max_body:
            raise PayloadTooLarge(f"response of {length} bytes exceeds {self._max_body}")
        body = response.read(self._max_body + 1)
        if len(body) > self._max_body:
            raise PayloadTooLarge(f"response exceeds {self._max_body} bytes")
        try:
            return wire.decode(body)
        except BadRequest:
            raise ConnectionError(
                f"HTTP {status} from something other than the coordinator"
            ) from None

    def _error(self, e: urllib.error.HTTPError) -> Exception:
        if 300 <= e.code < 400:
            return ConnectorError(f"coordinator redirected (HTTP {e.code}); refusing to follow")
        try:
            meta, _ = self._frame(e, e.code)
        except (ConnectionError, PayloadTooLarge) as error:
            return error
        cls = ERRORS.get(str(meta.get("error")), ConnectorError)
        return cls(str(meta.get("message", "")))


class HttpCoordinatorClient(_HttpClient):
    """A room's coordinator over HTTP: the same methods as Coordinator."""

    def __init__(
        self,
        url: str,
        *,
        key: str,
        timeout: float,
        max_body_bytes: int,
        pin: str | None = None,
    ) -> None:
        super().__init__(url, key=key, timeout=timeout, max_body_bytes=max_body_bytes, pin=pin)
        self._heartbeat_timeout = timeout

    def register(self, capabilities: Mapping[str, float], kinds: Iterable[str]) -> Registration:
        meta, _ = self._call("register", {"capabilities": dict(capabilities), "kinds": list(kinds)})
        registration = Registration(
            wire.get_str(meta, "node_id"), wire.get_float(meta, "lease_ttl")
        )
        # A heartbeat stuck for longer than the lease TTL (e.g. a tunnel holding the
        # connection) would cost every lease the node holds, so keep it well under.
        self._heartbeat_timeout = min(self._timeout, registration.lease_ttl / 3)
        return registration

    def heartbeat(self, node_id: str, lease_ids: Iterable[str]) -> frozenset[str]:
        meta, _ = self._call(
            "heartbeat",
            {"node_id": node_id, "lease_ids": list(lease_ids)},
            timeout=self._heartbeat_timeout,
        )
        return frozenset(wire.get_str_list(meta, "lost"))

    def acquire(self, node_id: str) -> Assignment | None:
        meta, payload = self._call("acquire", {"node_id": node_id})
        if meta.get("assigned") is not True:
            return None
        return Assignment(
            wire.get_str(meta, "lease_id"),
            wire.get_str(meta, "task_id"),
            wire.get_str(meta, "kind"),
            payload,
        )

    def complete(self, lease_id: str, result: bytes) -> None:
        self._call("complete", {"lease_id": lease_id}, result)

    def fail(self, lease_id: str, reason: str) -> None:
        self._call("fail", {"lease_id": lease_id, "reason": reason})

    def submit(
        self,
        kind: str,
        payload: bytes,
        requirements: Mapping[str, float],
        max_seconds: float | None = None,
    ) -> str:
        meta = {"kind": kind, "requirements": dict(requirements), "max_seconds": max_seconds}
        reply, _ = self._call("submit", meta, payload)
        return wire.get_str(reply, "task_id")

    def cancel(self, task_id: str) -> None:
        self._call("cancel", {"task_id": task_id})

    def status(self, task_id: str) -> TaskStatus:
        meta, _ = self._call("status", {"task_id": task_id})
        error = meta.get("error")
        if not (error is None or isinstance(error, str)):
            raise BadRequest("malformed status response")
        return TaskStatus(
            TaskState(wire.get_str(meta, "state")), wire.get_int(meta, "attempts"), error
        )

    def result(self, task_id: str) -> bytes:
        _, payload = self._call("result", {"task_id": task_id})
        return payload


class HttpAdminClient(_HttpClient):
    """Room administration. Talks only to a loopback admin server."""

    def __init__(self, url: str, *, key: str, timeout: float) -> None:
        host = urllib.parse.urlsplit(url).hostname
        if host is None or not is_loopback(host):
            raise ValueError("the admin server is only reachable on loopback")
        super().__init__(url, key=key, timeout=timeout, max_body_bytes=ADMIN_MAX_REPLY)

    def create_room(self, name: str) -> NewRoom:
        meta, _ = self._call("create_room", {"name": name})
        return NewRoom(
            wire.get_str(meta, "room_id"),
            wire.get_str(meta, "name"),
            wire.get_str(meta, "owner_key"),
            wire.get_str(meta, "join_key"),
        )

    def close_room(self, room_id: str) -> None:
        self._call("close_room", {"room_id": room_id})

    def tls_pin(self) -> str | None:
        """The pin room codes must carry: set when the room server uses a
        self-signed certificate."""
        meta, _ = self._call("tls_pin", {})
        pin = meta.get("pin")
        if not (pin is None or (isinstance(pin, str) and PIN_PATTERN.fullmatch(pin))):
            raise BadRequest("malformed tls_pin response")
        return pin

    def room_url(self) -> str | None:
        """Where the room server listens, as seen from this machine."""
        meta, _ = self._call("room_url", {})
        return None if meta.get("url") is None else wire.get_str(meta, "url")

    def pool(self) -> list[tuple[RoomInfo, list[NodeInfo]]]:
        """Every room with its live nodes."""
        meta, _ = self._call("pool", {})
        rooms = meta.get("rooms")
        if not isinstance(rooms, list) or not all(isinstance(r, dict) for r in rooms):
            raise BadRequest("malformed pool response")
        out = []
        for r in rooms:
            nodes = r.get("nodes")
            if not isinstance(nodes, list) or not all(isinstance(n, dict) for n in nodes):
                raise BadRequest("malformed pool response")
            out.append((_room_info(r), [_node_info(n) for n in nodes]))
        return out

    def list_rooms(self) -> list[RoomInfo]:
        meta, _ = self._call("list_rooms", {})
        rooms = meta.get("rooms")
        if not isinstance(rooms, list) or not all(isinstance(r, dict) for r in rooms):
            raise BadRequest("malformed list_rooms response")
        return [_room_info(r) for r in rooms]


def _room_info(r: wire.Meta) -> RoomInfo:
    return RoomInfo(
        wire.get_str(r, "room_id"),
        wire.get_str(r, "name"),
        {k: int(v) for k, v in wire.get_float_map(r, "stats").items()},
    )


def _node_info(n: wire.Meta) -> NodeInfo:
    return NodeInfo(
        wire.get_str(n, "node_id"),
        wire.get_float_map(n, "capabilities"),
        wire.get_str_list(n, "kinds"),
        wire.get_float(n, "idle_seconds"),
        wire.get_int(n, "leases"),
        None if n.get("joined_seconds") is None else wire.get_float(n, "joined_seconds"),
    )
