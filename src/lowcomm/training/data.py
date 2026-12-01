"""Token shards on disk, and deterministic batches drawn from a token range.

Shard format (little-endian): an 8-byte magic, u32 format version, u32 bytes per
token, u64 token count, then the raw tokens. No pickle: a shard is plain bytes
plus a header we validate, so a corrupt or foreign file fails loudly.
"""

import os
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

MAGIC = b"LCTOKENS"
FORMAT_VERSION = 1
_HEADER = struct.Struct("<8sIIQ")
_DTYPES: dict[int, np.dtype[Any]] = {2: np.dtype("<u2"), 4: np.dtype("<u4")}


class ShardFormatError(ValueError):
    pass


def write_shard(path: Path, tokens: np.ndarray) -> None:
    """Write tokens atomically: a crash leaves either the old file or the new one."""
    if tokens.ndim != 1:
        raise ValueError(f"tokens must be 1-D, got shape {tokens.shape}")
    dtype = np.dtype(tokens.dtype).newbyteorder("<")
    if dtype not in _DTYPES.values():
        raise ValueError(f"tokens must be uint16 or uint32, got {tokens.dtype}")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(_HEADER.pack(MAGIC, FORMAT_VERSION, dtype.itemsize, len(tokens)))
        f.write(tokens.astype(dtype, copy=False).tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_shard(path: Path) -> np.ndarray:
    """Memory-map a shard read-only after validating its header and size."""
    with open(path, "rb") as f:
        header = f.read(_HEADER.size)
    if len(header) < _HEADER.size:
        raise ShardFormatError(f"{path}: file shorter than header")
    magic, version, itemsize, n_tokens = _HEADER.unpack(header)
    if magic != MAGIC:
        raise ShardFormatError(f"{path}: not a token shard (bad magic)")
    if version != FORMAT_VERSION:
        raise ShardFormatError(f"{path}: format version {version}, expected {FORMAT_VERSION}")
    if itemsize not in _DTYPES:
        raise ShardFormatError(f"{path}: unsupported token size {itemsize}")
    expected_size = _HEADER.size + n_tokens * itemsize
    if path.stat().st_size != expected_size:
        raise ShardFormatError(f"{path}: size {path.stat().st_size}, expected {expected_size}")
    shard: np.ndarray = np.memmap(
        path, dtype=_DTYPES[itemsize], mode="r", offset=_HEADER.size, shape=(n_tokens,)
    )
    return shard


def num_windows(start: int, end: int, seq_len: int) -> int:
    """Training windows in [start, end). Window j reads tokens [start + j*seq_len,
    start + j*seq_len + seq_len + 1): seq_len inputs plus one shifted target."""
    return max(0, (end - start - 1) // seq_len)


def iter_batches(
    tokens: np.ndarray, start: int, end: int, batch_size: int, seq_len: int, seed: int
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield (inputs, targets) batches of shape (batch_size, seq_len) from [start, end).

    Every window is used at most once and never crosses ``end``, so ranges handed
    to different workers stay disjoint. Windows are visited in a seeded random
    order so a batch doesn't come from one contiguous stretch of text. The
    iterator stops when the range runs out; it never wraps around. Leftover
    windows that can't fill a whole batch are not used.
    """
    # Validate here, not inside the generator, so a bad range fails at the call.
    if not 0 <= start <= end <= len(tokens):
        raise ValueError(f"range [{start}, {end}) is outside the {len(tokens)}-token shard")
    n = num_windows(start, end, seq_len)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()

    def generate() -> Iterator[tuple[Tensor, Tensor]]:
        for i in range(n // batch_size):
            offsets = (start + j * seq_len for j in order[i * batch_size : (i + 1) * batch_size])
            rows = np.stack([tokens[o : o + seq_len + 1] for o in offsets]).astype(np.int64)
            batch = torch.from_numpy(rows)
            yield batch[:, :-1], batch[:, 1:]

    return generate()
