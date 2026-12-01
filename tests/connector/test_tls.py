import socket
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from lowcomm.connector import wire
from lowcomm.connector.coordinator import CoordinatorConfig
from lowcomm.connector.errors import PayloadTooLarge
from lowcomm.connector.http import Endpoint, Response, RpcServer
from lowcomm.connector.tls import (
    PinMismatch,
    cert_fingerprint,
    ensure_self_signed,
    server_context,
)
from tests.connector.conftest import MAX_BODY, ServedRoom, client, serve_room


@pytest.fixture(scope="module")
def cert(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    cert, key = ensure_self_signed(tmp_path_factory.mktemp("tls"))
    return cert, key, cert_fingerprint(cert)


@pytest.fixture
def served(tmp_path: Path, cert: tuple[Path, Path, str]) -> Iterator[ServedRoom]:
    config = CoordinatorConfig(lease_ttl=60)
    with serve_room(tmp_path / "rooms.json", config, tls=server_context(*cert[:2])) as s:
        yield s


def test_certificate_is_generated_once_and_kept_private(tmp_path: Path) -> None:
    cert, key = ensure_self_signed(tmp_path)
    pin = cert_fingerprint(cert)
    assert ensure_self_signed(tmp_path) == (cert, key)
    assert cert_fingerprint(cert) == pin  # reused, so handed-out codes stay valid
    if sys.platform != "win32":  # Windows has no POSIX permission bits
        assert stat.S_IMODE(key.stat().st_mode) == 0o600


def test_half_a_certificate_is_an_error(tmp_path: Path) -> None:
    cert, _ = ensure_self_signed(tmp_path)
    cert.unlink()
    with pytest.raises(ValueError, match="only one"):
        ensure_self_signed(tmp_path)


def test_pinned_client_talks_to_a_self_signed_server(
    served: ServedRoom, cert: tuple[Path, Path, str]
) -> None:
    assert served.url.startswith("https://")
    c = client(served.url, served.room.join_key, pin=cert[2])
    c.register({"gpu_count": 1}, ["echo"])
    assert served.coordinator.stats()["nodes"] == 1


def test_oversized_body_is_rejected_over_tls(
    served: ServedRoom, cert: tuple[Path, Path, str]
) -> None:
    with pytest.raises(PayloadTooLarge):
        client(served.url, served.room.owner_key, pin=cert[2]).submit(
            "echo", b"\0" * (MAX_BODY * 4), {}
        )


def test_unpinned_client_refuses_a_self_signed_server(served: ServedRoom) -> None:
    with pytest.raises(OSError, match="CERTIFICATE_VERIFY_FAILED"):
        client(served.url, served.room.join_key).register({}, ["echo"])


def test_wrong_pin_fails_before_the_key_is_sent(cert: tuple[Path, Path, str]) -> None:
    seen: list[str] = []

    def dispatch(key: str, method: str) -> Endpoint:
        seen.append(key)

        def endpoint(meta: wire.Meta, payload: bytes) -> Response:
            return {"node_id": "n", "lease_ttl": 60.0}, b""

        return endpoint

    server = RpcServer(
        dispatch, host="127.0.0.1", port=0, max_body_bytes=MAX_BODY, tls=server_context(*cert[:2])
    )
    with server:
        with pytest.raises(PinMismatch) as info:
            client(server.url, "secret", pin="0" * 64).register({}, ["echo"])
        assert not isinstance(info.value, OSError)  # fatal, not retried
        assert seen == []
        client(server.url, "secret", pin=cert[2]).register({}, ["echo"])
        assert seen == ["secret"]  # the same server does work with the right pin


def test_a_silent_connection_does_not_block_other_clients(
    served: ServedRoom, cert: tuple[Path, Path, str]
) -> None:
    host, port = served.url.removeprefix("https://").split(":")
    with socket.create_connection((host, int(port))):  # connects, never handshakes
        client(served.url, served.room.join_key, timeout=5, pin=cert[2]).register({}, ["echo"])


@pytest.mark.parametrize("pin", ["", "abc", "A" * 64, "g" * 64])
def test_malformed_pins_are_refused(pin: str) -> None:
    with pytest.raises(ValueError):
        client("https://example.com", "k", pin=pin)


def test_a_pin_needs_https() -> None:
    with pytest.raises(ValueError, match="https"):
        client("http://127.0.0.1:1", "k", pin="0" * 64)
