import ssl
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lowcomm.connector.agent import AgentConfig, Handler, NodeAgent, NodeAPI
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig
from lowcomm.connector.http import HttpCoordinatorClient, room_server
from lowcomm.connector.rooms import NewRoom, RoomRegistry

MAX_BODY = 1 << 20
FAST_AGENT = AgentConfig(poll_interval=0.01, retry_min=0.01, retry_max=0.05)


def wait_until(condition: Callable[[], bool], timeout: float = 10.0) -> None:
    """Poll until ``condition`` holds. Tests assert eventual outcomes this way
    instead of sleeping for a guessed duration."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met before timeout")
        time.sleep(0.005)


@contextmanager
def running_agent(
    api: NodeAPI, handlers: Mapping[str, Handler], capabilities: Mapping[str, float] | None = None
) -> Iterator[None]:
    stop = threading.Event()
    agent = NodeAgent(api, handlers, capabilities or {}, FAST_AGENT, stop)
    thread = threading.Thread(target=agent.run)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=10)
        assert not thread.is_alive(), "agent did not shut down"


class CannedServer:
    """A plain HTTP server that answers every request with one fixed response,
    standing in for a proxy, tunnel or impostor in front of the coordinator."""

    def __init__(
        self,
        status: int,
        body: bytes,
        headers: Mapping[str, str],
        port: int = 0,
        chunked: bool = False,
    ) -> None:
        self.requests = 0
        self.user_agents: list[str | None] = []
        canned = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                canned.requests += 1
                canned.user_agents.append(self.headers.get("User-Agent"))
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(status)
                framing = (
                    {"Transfer-Encoding": "chunked"}
                    if chunked
                    else {"Content-Length": str(len(body))}
                )
                for name, value in {**headers, **framing}.items():
                    self.send_header(name, value)
                self.send_header("Connection", "close")
                self.end_headers()
                if chunked:
                    self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n")
                else:
                    self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __enter__(self) -> "CannedServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join()


@dataclass(frozen=True)
class ServedRoom:
    url: str
    room: NewRoom
    coordinator: Coordinator
    registry: RoomRegistry

    def owner(self, timeout: float = 5) -> HttpCoordinatorClient:
        return client(self.url, self.room.owner_key, timeout)

    def joiner(self, timeout: float = 5) -> HttpCoordinatorClient:
        return client(self.url, self.room.join_key, timeout)


def client(url: str, key: str, timeout: float = 5, pin: str | None = None) -> HttpCoordinatorClient:
    return HttpCoordinatorClient(url, key=key, timeout=timeout, max_body_bytes=MAX_BODY, pin=pin)


@contextmanager
def serve_room(
    rooms_file: Path,
    config: CoordinatorConfig,
    port: int = 0,
    tls: ssl.SSLContext | None = None,
) -> Iterator[ServedRoom]:
    """A room server with one fresh room in it."""
    registry = RoomRegistry(rooms_file, lambda _: Coordinator(config))
    room = registry.create("test")
    with room_server(
        registry, host="127.0.0.1", port=port, max_body_bytes=MAX_BODY, tls=tls
    ) as server:
        yield ServedRoom(server.url, room, registry.coordinator(room.room_id), registry)
