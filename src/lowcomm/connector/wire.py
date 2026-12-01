"""Wire format: every message is one frame of JSON metadata plus a raw payload.

    magic "LCW" | u8 version | u32 meta length | 32-byte SHA-256 of payload
    | meta (UTF-8 JSON object) | payload (raw bytes)

Binary payloads (tensors, results) travel as raw bytes, not base64 inside JSON.
Nothing is ever unpickled: a frame is data we validate, never code we run.
"""

import hashlib
import json
import struct
from collections.abc import Mapping

from lowcomm.connector.errors import BadRequest

MAGIC = b"LCW"
VERSION = 1
HEADER = struct.Struct("<3sBI32s")

Meta = dict[str, object]


def encode(meta: Mapping[str, object], payload: bytes = b"") -> bytes:
    body = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).digest()
    return HEADER.pack(MAGIC, VERSION, len(body), digest) + body + payload


def decode(frame: bytes) -> tuple[Meta, bytes]:
    if len(frame) < HEADER.size:
        raise BadRequest("frame shorter than header")
    magic, version, meta_len, digest = HEADER.unpack_from(frame)
    if magic != MAGIC:
        raise BadRequest("not a lowcomm frame")
    if version != VERSION:
        raise BadRequest(f"frame version {version}, expected {VERSION}")
    meta_end = HEADER.size + meta_len
    if meta_end > len(frame):
        raise BadRequest("metadata runs past end of frame")
    payload = frame[meta_end:]
    if hashlib.sha256(payload).digest() != digest:
        raise BadRequest("payload checksum mismatch")
    try:
        meta = json.loads(frame[HEADER.size : meta_end], parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadRequest(f"invalid metadata: {e}") from e
    if not isinstance(meta, dict):
        raise BadRequest("metadata must be a JSON object")
    return meta, payload


def _reject_constant(name: str) -> object:
    raise BadRequest(f"non-finite number {name} in metadata")


# Typed accessors: the only way handlers read metadata, so every field is
# validated at the boundary before it reaches the coordinator.


def get_str(meta: Meta, key: str) -> str:
    value = meta.get(key)
    if not isinstance(value, str):
        raise BadRequest(f"{key!r} must be a string")
    return value


def get_str_list(meta: Meta, key: str) -> list[str]:
    value = meta.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise BadRequest(f"{key!r} must be a list of strings")
    return value


def get_float_map(meta: Meta, key: str) -> dict[str, float]:
    value = meta.get(key)
    if not isinstance(value, dict) or not all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in value.values()
    ):
        raise BadRequest(f"{key!r} must be an object of numbers")
    return {str(k): float(v) for k, v in value.items()}


def get_int(meta: Meta, key: str) -> int:
    value = meta.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise BadRequest(f"{key!r} must be an integer")
    return value


def get_float(meta: Meta, key: str) -> float:
    value = meta.get(key)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise BadRequest(f"{key!r} must be a number")
    return float(value)
