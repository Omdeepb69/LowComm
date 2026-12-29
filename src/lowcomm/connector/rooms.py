"""Rooms: isolated pools on one coordinator, each with its own keys.

Each room is a separate Coordinator, so its nodes, tasks and leases never mix
with another room's. A room has two keys:

- the **owner key** submits work and reads results, and may also run nodes;
- the **join key** can only run nodes: register, heartbeat, take tasks, report.

Keys are 256-bit random secrets. Only their SHA-256 hashes are stored, so the
rooms file alone can't be used to join a room. A key's room and role are
looked up from its hash, so the key is the whole credential.

A *room code* packs a coordinator URL and a key into one copy-paste string,
plus the coordinator's certificate fingerprint when it uses a self-signed
certificate (see ``tls``). It contains a secret: pass it through an
environment variable or file, never on the command line.
"""

import base64
import binascii
import hashlib
import json
import os
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from lowcomm.connector.coordinator import Coordinator, new_id
from lowcomm.connector.errors import Unauthorized, UnknownRoom
from lowcomm.connector.tls import PIN_PATTERN

FILE_VERSION = 1
CODE_PREFIX = "lowcomm1:"


class Role(StrEnum):
    OWNER = "owner"
    JOIN = "join"


@dataclass(frozen=True)
class NewRoom:
    """Returned once at creation: the only time the plaintext keys exist."""

    room_id: str
    name: str
    owner_key: str
    join_key: str


@dataclass(frozen=True)
class RoomInfo:
    room_id: str
    name: str
    stats: dict[str, int]


@dataclass
class _Room:
    name: str
    owner_hash: str
    join_hash: str
    coordinator: Coordinator


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class RoomRegistry:
    """All rooms of one coordinator. Thread-safe; persists to ``path``."""

    def __init__(self, path: Path, make_coordinator: Callable[[str], Coordinator]) -> None:
        """``make_coordinator`` gets the room id, so each room can have its own journal."""
        self._path = path
        self._make_coordinator = make_coordinator
        self._lock = threading.Lock()
        self._rooms: dict[str, _Room] = {}
        self._keys: dict[str, tuple[str, Role]] = {}  # key hash -> (room id, role)
        if path.exists():
            self._load()

    def create(self, name: str) -> NewRoom:
        if not name:
            raise ValueError("room name must be non-empty")
        room = NewRoom(new_id(), name, secrets.token_urlsafe(32), secrets.token_urlsafe(32))
        with self._lock:
            self._add(room.room_id, name, _hash(room.owner_key), _hash(room.join_key))
            self._save()
        return room

    def close(self, room_id: str) -> None:
        """Delete a room and its tasks. Its keys stop working immediately."""
        with self._lock:
            room = self._rooms.pop(room_id, None)
            if room is None:
                raise UnknownRoom(f"no room {room_id}")
            del self._keys[room.owner_hash], self._keys[room.join_hash]
            self._save()
        room.coordinator.delete()

    def rooms(self) -> list[RoomInfo]:
        with self._lock:
            rooms = list(self._rooms.items())
        return [RoomInfo(room_id, r.name, r.coordinator.stats()) for room_id, r in rooms]

    def authenticate(self, key: str) -> tuple[Coordinator, Role]:
        with self._lock:
            entry = self._keys.get(_hash(key))
            if entry is None:
                # Same answer whether the key never existed or its room was closed.
                raise Unauthorized("invalid key")
            room_id, role = entry
            return self._rooms[room_id].coordinator, role

    def coordinator(self, room_id: str) -> Coordinator:
        with self._lock:
            room = self._rooms.get(room_id)
            if room is None:
                raise UnknownRoom(f"no room {room_id}")
            return room.coordinator

    def _add(self, room_id: str, name: str, owner_hash: str, join_hash: str) -> None:
        self._rooms[room_id] = _Room(name, owner_hash, join_hash, self._make_coordinator(room_id))
        self._keys[owner_hash] = (room_id, Role.OWNER)
        self._keys[join_hash] = (room_id, Role.JOIN)

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text())
            if data["version"] != FILE_VERSION:
                raise ValueError(f"rooms file version {data['version']}, expected {FILE_VERSION}")
            for r in data["rooms"]:
                self._add(
                    str(r["id"]), str(r["name"]), str(r["owner_sha256"]), str(r["join_sha256"])
                )
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ValueError(f"cannot load rooms file {self._path}: {e}") from e

    def _save(self) -> None:
        """Atomic write, readable only by the owner of the file."""
        data = {
            "version": FILE_VERSION,
            "rooms": [
                {"id": i, "name": r.name, "owner_sha256": r.owner_hash, "join_sha256": r.join_hash}
                for i, r in self._rooms.items()
            ],
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(self._path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._path)


@dataclass(frozen=True)
class RoomCode:
    """A coordinator URL, a room key and an optional certificate pin, as one string."""

    url: str
    key: str
    pin: str | None = None

    def encode(self) -> str:
        fields = {"url": self.url, "key": self.key}
        if self.pin is not None:
            fields["pin"] = self.pin
        raw = json.dumps(fields, separators=(",", ":")).encode()
        return CODE_PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")

    @classmethod
    def decode(cls, text: str) -> "RoomCode":
        text = text.strip()
        if not text.startswith(CODE_PREFIX):
            raise ValueError(f"not a lowcomm room code (expected prefix {CODE_PREFIX!r})")
        body = text.removeprefix(CODE_PREFIX)
        try:
            data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        except (binascii.Error, ValueError) as e:
            raise ValueError("room code is damaged") from e
        if not (
            isinstance(data, dict)
            and isinstance(data.get("url"), str)
            and isinstance(data.get("key"), str)
            and data["key"]
        ):
            raise ValueError("room code is damaged")
        pin = data.get("pin")
        # A bad pin is an error, never ignored: dropping it would silently
        # downgrade the node to trusting any CA-signed certificate.
        if not (pin is None or (isinstance(pin, str) and PIN_PATTERN.fullmatch(pin))):
            raise ValueError("room code has a malformed certificate pin")
        return cls(data["url"], data["key"], pin)
