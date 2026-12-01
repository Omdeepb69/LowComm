from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from lowcomm.training.data import (
    FORMAT_VERSION,
    ShardFormatError,
    iter_batches,
    num_windows,
    read_shard,
    write_shard,
)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_shard_round_trip(tmp_path: Path, dtype: type) -> None:
    tokens: np.ndarray = np.arange(1000, dtype=dtype)
    path = tmp_path / "shard.bin"

    write_shard(path, tokens)

    assert np.array_equal(read_shard(path), tokens)
    assert list(tmp_path.iterdir()) == [path]


def test_rejects_unsupported_token_dtype(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uint16 or uint32"):
        write_shard(tmp_path / "s.bin", np.arange(10, dtype=np.int64))


def _corrupt(path: Path, offset: int, data: bytes) -> None:
    raw = bytearray(path.read_bytes())
    raw[offset : offset + len(data)] = data
    path.write_bytes(bytes(raw))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda p: _corrupt(p, 0, b"NOTTOKEN"), "bad magic"),
        (lambda p: _corrupt(p, 8, (FORMAT_VERSION + 1).to_bytes(4, "little")), "version"),
        (lambda p: p.write_bytes(p.read_bytes()[:-2]), "size"),
        (lambda p: p.write_bytes(p.read_bytes()[:10]), "shorter than header"),
    ],
)
def test_rejects_damaged_shard(
    tmp_path: Path, damage: Callable[[Path], None], message: str
) -> None:
    path = tmp_path / "shard.bin"
    write_shard(path, np.arange(100, dtype=np.uint16))
    damage(path)

    with pytest.raises(ShardFormatError, match=message):
        read_shard(path)


# With tokens = arange(n), a token's value is its position, so each batch row
# reveals exactly which window it came from.
TOKENS = np.arange(10_000, dtype=np.uint16)


def test_targets_are_inputs_shifted_by_one() -> None:
    for inputs, targets in iter_batches(TOKENS, 0, 1000, batch_size=4, seq_len=8, seed=0):
        assert inputs.shape == targets.shape == (4, 8)
        assert (targets == inputs + 1).all()


def test_windows_are_disjoint_and_stay_inside_range() -> None:
    start, end, seq_len, batch_size = 103, 1999, 16, 5
    starts = [
        int(row[0])
        for inputs, _ in iter_batches(TOKENS, start, end, batch_size, seq_len, seed=1)
        for row in inputs
    ]

    n = num_windows(start, end, seq_len)
    assert len(starts) == len(set(starts)) == (n // batch_size) * batch_size
    assert all((s - start) % seq_len == 0 for s in starts)


def test_every_token_read_is_inside_range() -> None:
    start, end = 50, 333
    for inputs, targets in iter_batches(TOKENS, start, end, batch_size=3, seq_len=10, seed=2):
        assert inputs.min() >= start
        assert targets.max() < end


def test_order_is_seeded() -> None:
    def first_batch(seed: int) -> list[int]:
        inputs, _ = next(iter_batches(TOKENS, 0, 5000, batch_size=8, seq_len=16, seed=seed))
        return inputs[:, 0].tolist()

    assert first_batch(0) == first_batch(0)
    assert first_batch(0) != first_batch(1)


def test_too_small_range_yields_nothing() -> None:
    assert list(iter_batches(TOKENS, 0, 16, batch_size=1, seq_len=16, seed=0)) == []
    assert len(list(iter_batches(TOKENS, 0, 17, batch_size=1, seq_len=16, seed=0))) == 1


def test_rejects_range_outside_shard() -> None:
    with pytest.raises(ValueError, match="outside"):
        iter_batches(TOKENS, 0, len(TOKENS) + 1, batch_size=1, seq_len=4, seed=0)
