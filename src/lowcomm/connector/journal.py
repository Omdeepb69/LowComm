"""An append-only journal on disk, so a coordinator's state survives a crash.

Every change to a coordinator is one *record*: a small JSON object plus raw
bytes. Records are appended to a file and flushed to the disk before the change
is acknowledged. After a crash, replaying the file rebuilds the same state.

File layout::

    "LCJRNL1\\n"  then frames, back to back:

    magic "LCJF" | u64 body length | u32 body CRC | u32 CRC of the 16 bytes before
    | body: records, each  u32 meta length | u64 blob length | meta (JSON) | blob

**Group commit.** ``append`` only queues a record in memory, so the coordinator
can call it while holding its lock. ``sync`` makes it durable. The first thread
to call ``sync`` writes everything queued so far as one frame, with one fsync;
threads that arrive meanwhile wait, and share the next one.

**Torn writes.** A crash can leave the last frame half written. Nobody was told
that frame succeeded, so recovery drops it. A bad frame anywhere *else* means
acknowledged data was damaged: recovery refuses to start instead of guessing.
(If the damage is in the very last frame the two cases look the same; it is
dropped with a warning.)

**Compaction.** ``compact`` replaces the history with records describing only
the present state: a new file is written, fsynced, then renamed over the old one.
"""

import json
import logging
import os
import struct
import sys
import threading
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

from lowcomm.connector.wire import Meta

log = logging.getLogger(__name__)

FILE_HEADER = b"LCJRNL1\n"
FRAME_MAGIC = b"LCJF"
FRAME_PREFIX = struct.Struct("<4sQI")  # magic, body length, body CRC
CRC = struct.Struct("<I")
FRAME_HEADER_SIZE = FRAME_PREFIX.size + CRC.size
RECORD_HEADER = struct.Struct("<IQ")  # meta length, blob length
DEFAULT_COMPACT_MIN_BYTES = 16 << 20

Record = tuple[Meta, bytes]


class JournalFailed(OSError):
    """The journal can't be written, so nothing more can be acknowledged.

    An OSError on purpose: to a client this is the coordinator going away, and
    clients already retry that."""


class JournalCorrupt(Exception):
    """Acknowledged data in the journal is damaged."""


class JournalLocked(Exception):
    """Another process is using this journal."""


def _fsync(fd: int) -> None:
    os.fsync(fd)


def _pack(meta: Mapping[str, object], blob: bytes) -> tuple[bytes, bytes]:
    body = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode()
    return RECORD_HEADER.pack(len(body), len(blob)) + body, blob


class Journal:
    """Call ``replay`` once, to the end, before the first ``append``. Thread-safe."""

    def __init__(
        self,
        path: Path,
        *,
        compact_min_bytes: int = DEFAULT_COMPACT_MIN_BYTES,
        on_failure: Callable[[], None] | None = None,
    ) -> None:
        self.path = path
        self._compact_min = compact_min_bytes
        self._on_failure = on_failure
        self._cond = threading.Condition()
        self._file: BinaryIO | None = None
        self._failed: BaseException | None = None
        self._flushing = False
        self._queue: list[tuple[bytes, bytes]] = []
        self._replacement: list[tuple[bytes, bytes]] | None = None  # set by compact
        self._seq = 0  # records appended
        self._durable = 0  # records known to be on disk
        self._size = 0  # bytes in the file once the queue is written
        self._base = 0  # the size just after the last compaction
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock_file = _lock(path.with_name(path.name + ".lock"))

    # ---- recovery ----------------------------------------------------------

    def replay(self) -> Iterator[Record]:
        """Yield every durable record in order, then open the file for appending."""
        if not self.path.exists():
            self._replace([])
            return
        with open(self.path, "rb") as f:
            total = os.fstat(f.fileno()).st_size
            if f.read(len(FILE_HEADER)) != FILE_HEADER:
                raise JournalCorrupt(f"{self.path} is not a lowcomm journal")
            good = f.tell()
            while (body := self._read_frame(f, total)) is not None:
                yield from _unpack(body, self.path)
                good = f.tell()
        self._file = _open(self.path, os.O_APPEND)
        if good < total:
            log.warning(
                "%s: dropped %d bytes of a write that never finished", self.path, total - good
            )
            self._file.truncate(good)
            _fsync(self._file.fileno())
        self._size = good

    def _read_frame(self, f: BinaryIO, total: int) -> bytes | None:
        """The next frame's body, or None at the end or at a torn last frame."""
        start = f.tell()
        header = f.read(FRAME_HEADER_SIZE)
        if len(header) < FRAME_HEADER_SIZE:
            return None  # the clean end of the file, or a torn header
        prefix, (header_crc,) = header[: FRAME_PREFIX.size], CRC.unpack(header[FRAME_PREFIX.size :])
        magic, length, body_crc = FRAME_PREFIX.unpack(prefix)
        if magic != FRAME_MAGIC or zlib.crc32(prefix) != header_crc:
            if _only_zeros(header) and _rest_is_zeros(f):
                return None  # the file grew, but the crash came before its contents
            raise JournalCorrupt(f"{self.path}: damaged frame header at byte {start}")
        end = f.tell() + length
        if end > total:
            return None
        body = f.read(length)
        if zlib.crc32(body) != body_crc:
            if end == total:
                return None
            raise JournalCorrupt(f"{self.path}: damaged frame at byte {start}")
        return body

    # ---- writing -----------------------------------------------------------

    @property
    def size(self) -> int:
        """Roughly how large the file is, in bytes."""
        with self._cond:
            return self._size

    @property
    def seq(self) -> int:
        """The number of the last record appended: what to pass to ``sync``."""
        with self._cond:
            return self._seq

    def append(self, meta: Mapping[str, object], blob: bytes = b"") -> None:
        """Queue a record. No disk I/O: it is durable only after ``sync``."""
        record = _pack(meta, blob)
        with self._cond:
            self._check()
            self._queue.append(record)
            self._seq += 1
            self._size += len(record[0]) + len(blob)

    def sync(self, seq: int) -> None:
        """Return once record ``seq`` and everything before it is on the disk."""
        with self._cond:
            while self._durable < seq:
                self._check()
                if not self._flushing:
                    break
                self._cond.wait()
            else:
                return
            # This thread writes on behalf of everyone queued so far.
            self._flushing = True
            queue, replacement, upto = self._queue, self._replacement, self._seq
            self._queue, self._replacement = [], None
        try:
            if replacement is not None:
                self._replace(replacement)
            if queue:
                assert self._file is not None, "replay the journal before writing to it"
                _write_frame(self._file, queue)
                _fsync(self._file.fileno())
        except BaseException as e:
            # The disk's contents are now unknown, and retrying an fsync can
            # report success for data it already lost. So stop for good; the
            # next start recovers from what really reached the disk.
            with self._cond:
                self._failed, self._flushing = e, False
                self._cond.notify_all()
            log.critical("cannot write %s: %s", self.path, e)
            if self._on_failure is not None:
                self._on_failure()
            raise JournalFailed(f"cannot write the journal: {e}") from e
        with self._cond:
            self._durable, self._flushing = upto, False
            self._cond.notify_all()

    def should_compact(self) -> bool:
        """Whether the file is mostly history: over the minimum size, and twice
        what the last compaction left. So compaction costs O(1) per byte written."""
        with self._cond:
            return self._size > max(self._compact_min, 2 * self._base)

    def compact(self, state: Sequence[tuple[Mapping[str, object], bytes]]) -> None:
        """Replace all records so far with ``state``, at the next write.

        The caller must hold the lock under which it appends, so that ``state``
        covers exactly the records appended before this call."""
        records = [_pack(meta, blob) for meta, blob in state]
        with self._cond:
            self._check()
            self._replacement, self._queue = records, []
            self._size = self._base = sum(len(head) + len(blob) for head, blob in records)

    def close(self) -> None:
        with self._cond:
            while self._flushing:
                self._cond.wait()
            self._failed = self._failed or ValueError("the journal is closed")
            if self._file is not None:
                self._file.close()
                self._file = None
            self._lock_file.close()

    def delete(self) -> None:
        """Close the journal and remove it from the disk."""
        self.close()
        self.path.unlink(missing_ok=True)
        self.path.with_name(self.path.name + ".lock").unlink(missing_ok=True)

    def _check(self) -> None:
        if self._failed is not None:
            raise JournalFailed(f"the journal has stopped: {self._failed}") from self._failed

    def _replace(self, records: list[tuple[bytes, bytes]]) -> None:
        """Atomically make ``records`` the whole journal: after a crash at any
        point, the path holds either the old file or the complete new one."""
        tmp = self.path.with_name(self.path.name + ".tmp")
        with _open(tmp, os.O_TRUNC) as f:
            _write(f, FILE_HEADER)
            for record in records:  # a frame each, so recovery reads them one by one
                _write_frame(f, [record])
            _fsync(f.fileno())
        if self._file is not None:
            self._file.close()  # Windows can't rename over an open file
        os.replace(tmp, self.path)
        _sync_directory(self.path.parent)
        self._file = _open(self.path, os.O_APPEND)


def _write_frame(f: BinaryIO, records: Sequence[tuple[bytes, bytes]]) -> None:
    length = crc = 0
    for part in (part for record in records for part in record):
        length += len(part)
        crc = zlib.crc32(part, crc)
    prefix = FRAME_PREFIX.pack(FRAME_MAGIC, length, crc)
    _write(f, prefix + CRC.pack(zlib.crc32(prefix)))
    for head, blob in records:
        _write(f, head)
        _write(f, blob)


def _unpack(body: bytes, path: Path) -> Iterator[Record]:
    at = 0
    while at < len(body):
        meta_len, blob_len = RECORD_HEADER.unpack_from(body, at)
        at += RECORD_HEADER.size
        meta = json.loads(body[at : at + meta_len])
        at += meta_len
        if not isinstance(meta, dict):
            raise JournalCorrupt(f"{path}: a record is not a JSON object")
        yield meta, body[at : at + blob_len]
        at += blob_len


def _open(path: Path, flags: int) -> BinaryIO:
    # Readable only by its owner: it holds prompts and results. Unbuffered, so
    # a failed write leaves nothing behind that a later close would write.
    mode = os.O_WRONLY | os.O_CREAT | flags | getattr(os, "O_BINARY", 0)
    return os.fdopen(os.open(path, mode, 0o600), "wb", buffering=0)


def _write(f: BinaryIO, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[f.write(view) :]


def _only_zeros(data: bytes) -> bool:
    return not any(data)


def _rest_is_zeros(f: BinaryIO) -> bool:
    while chunk := f.read(1 << 20):
        if not _only_zeros(chunk):
            return False
    return True


def _sync_directory(path: Path) -> None:
    """Make a rename durable: the new name lives in the directory, not the file."""
    if sys.platform == "win32":
        return  # directories can't be opened there
    fd = os.open(path, os.O_RDONLY)
    try:
        _fsync(fd)
    finally:
        os.close(fd)


def _lock(path: Path) -> BinaryIO:
    """Hold an exclusive lock for as long as the returned file is open. Two
    coordinators appending to one journal would destroy it."""
    f = _open(path, 0)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        f.close()
        raise JournalLocked(f"{path} is held by another coordinator") from e
    return f
