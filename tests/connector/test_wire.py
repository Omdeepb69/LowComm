import hashlib

import pytest

from lowcomm.connector import wire
from lowcomm.connector.errors import BadRequest


def test_round_trip_keeps_meta_and_binary_payload() -> None:
    payload = bytes(range(256)) * 10
    meta, out = wire.decode(wire.encode({"a": 1, "b": ["x"], "c": None}, payload))
    assert meta == {"a": 1, "b": ["x"], "c": None}
    assert out == payload


def _flip(frame: bytes, index: int) -> bytes:
    return frame[:index] + bytes([frame[index] ^ 0xFF]) + frame[index + 1 :]


FRAME = wire.encode({"k": "v"}, b"payload")


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (FRAME[:10], "shorter than header"),
        (_flip(FRAME, 0), "not a lowcomm frame"),
        (_flip(FRAME, 3), "version"),
        (_flip(FRAME, len(FRAME) - 1), "checksum"),
        (FRAME[:-3], "checksum"),
        (wire.encode({"k": "v"})[:-1], "past end"),
    ],
)
def test_rejects_damaged_frames(frame: bytes, message: str) -> None:
    with pytest.raises(BadRequest, match=message):
        wire.decode(frame)


def test_rejects_non_finite_numbers() -> None:
    meta = b'{"x":NaN}'
    head = wire.HEADER.pack(wire.MAGIC, wire.VERSION, len(meta), hashlib.sha256(b"").digest())
    with pytest.raises(BadRequest, match="non-finite"):
        wire.decode(head + meta)


def test_refuses_to_encode_non_finite_numbers() -> None:
    with pytest.raises(ValueError):
        wire.encode({"x": float("inf")})


def test_typed_accessors_reject_wrong_types() -> None:
    meta: wire.Meta = {"s": 1, "l": ["a", 2], "m": {"a": True}}
    with pytest.raises(BadRequest):
        wire.get_str(meta, "s")
    with pytest.raises(BadRequest):
        wire.get_str_list(meta, "l")
    with pytest.raises(BadRequest):
        wire.get_float_map(meta, "m")
    assert wire.get_float_map({"m": {"a": 2}}, "m") == {"a": 2.0}
