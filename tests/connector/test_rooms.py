import base64
import json
import stat
import sys
from pathlib import Path

import pytest

from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig
from lowcomm.connector.errors import Unauthorized, UnknownRoom
from lowcomm.connector.rooms import FILE_VERSION, Role, RoomCode, RoomRegistry


def registry(path: Path) -> RoomRegistry:
    return RoomRegistry(path, lambda _: Coordinator(CoordinatorConfig()))


def test_keys_map_to_their_room_and_role(tmp_path: Path) -> None:
    reg = registry(tmp_path / "rooms.json")
    a, b = reg.create("a"), reg.create("b")

    assert reg.authenticate(a.owner_key) == (reg.coordinator(a.room_id), Role.OWNER)
    assert reg.authenticate(a.join_key) == (reg.coordinator(a.room_id), Role.JOIN)
    assert reg.authenticate(b.join_key)[0] is reg.coordinator(b.room_id)
    assert reg.coordinator(a.room_id) is not reg.coordinator(b.room_id)
    assert len({a.owner_key, a.join_key, b.owner_key, b.join_key}) == 4


def test_closing_a_room_revokes_both_keys(tmp_path: Path) -> None:
    reg = registry(tmp_path / "rooms.json")
    room = reg.create("r")
    reg.close(room.room_id)

    for key in (room.owner_key, room.join_key):
        with pytest.raises(Unauthorized, match="invalid key"):
            reg.authenticate(key)
    with pytest.raises(UnknownRoom):
        reg.close(room.room_id)


def test_rooms_survive_a_restart_but_tasks_do_not(tmp_path: Path) -> None:
    path = tmp_path / "rooms.json"
    first = registry(path)
    kept, closed = first.create("kept"), first.create("closed")
    first.coordinator(kept.room_id).submit("k", b"", {})
    first.close(closed.room_id)

    second = registry(path)

    assert second.authenticate(kept.join_key)[1] is Role.JOIN
    with pytest.raises(Unauthorized):
        second.authenticate(closed.owner_key)
    assert [(r.name, r.stats["pending"]) for r in second.rooms()] == [("kept", 0)]


def test_file_holds_only_key_hashes_and_is_private(tmp_path: Path) -> None:
    path = tmp_path / "state" / "rooms.json"
    room = registry(path).create("r")

    text = path.read_text()
    assert room.owner_key not in text and room.join_key not in text
    if sys.platform != "win32":  # Windows has no POSIX permission bits
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize(
    "content",
    ["not json", json.dumps({"version": FILE_VERSION + 1, "rooms": []}), json.dumps({"rooms": []})],
)
def test_damaged_rooms_file_fails_loudly(tmp_path: Path, content: str) -> None:
    path = tmp_path / "rooms.json"
    path.write_text(content)
    with pytest.raises(ValueError, match="cannot load rooms file"):
        registry(path)


def test_room_needs_a_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        registry(tmp_path / "rooms.json").create("")


def test_room_code_round_trip() -> None:
    for code in (
        RoomCode("https://pool.example.ts.net", "k3y_with-symbols"),
        RoomCode("https://203.0.113.7:8443", "k", pin="ab" * 32),
    ):
        text = code.encode()
        assert text.startswith("lowcomm1:")
        assert RoomCode.decode(f"  {text}\n") == code


def _raw_code(fields: dict[str, object]) -> str:
    return "lowcomm1:" + base64.urlsafe_b64encode(json.dumps(fields).encode()).decode()


@pytest.mark.parametrize("pin", ["", "abc", "AB" * 32, 42])
def test_a_malformed_pin_is_rejected_not_dropped(pin: object) -> None:
    # Dropping it would make the node trust any CA-signed certificate instead.
    with pytest.raises(ValueError, match="pin"):
        RoomCode.decode(_raw_code({"url": "https://x", "key": "k", "pin": pin}))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "lowcomm2:abc",
        "lowcomm1:!!!not-base64!!!",
        "lowcomm1:" + "e30",  # {} : no url or key
        RoomCode("https://x", "k").encode()[:-6],
    ],
)
def test_damaged_room_codes_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        RoomCode.decode(text)
