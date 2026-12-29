import json
import os
import threading
import time
from pathlib import Path

import pytest

from lowcomm.connector import journal as journal_module
from lowcomm.connector.journal import Journal, JournalCorrupt, JournalFailed, JournalLocked, Record


def write(path: Path, *batches: list[Record]) -> list[int]:
    """Write each batch as one frame. Returns the file size after each."""
    journal = Journal(path)
    list(journal.replay())
    sizes = [path.stat().st_size]
    for batch in batches:
        for meta, blob in batch:
            journal.append(meta, blob)
        journal.sync(journal.seq)
        sizes.append(path.stat().st_size)
    journal.close()
    return sizes


def read(path: Path) -> list[Record]:
    journal = Journal(path)
    try:
        return list(journal.replay())
    finally:
        journal.close()


A: Record = ({"n": 1}, b"")
B: Record = ({"n": 2, "text": "héllo"}, bytes(range(256)))
C: Record = ({"n": 3}, b"\0" * 50)


def test_records_come_back_in_order(tmp_path: Path) -> None:
    path = tmp_path / "j"
    write(path, [A, B], [C])
    assert read(path) == [A, B, C]
    assert read(path) == [A, B, C]  # reading changes nothing


def test_a_write_cut_short_at_any_byte_loses_only_that_write(tmp_path: Path) -> None:
    path = tmp_path / "j"
    sizes = write(path, [A], [B, C])
    whole = path.read_bytes()
    for cut in range(sizes[0], len(whole) + 1):
        path.write_bytes(whole[:cut])
        expected = [A, B, C] if cut == sizes[2] else [A] if cut >= sizes[1] else []
        assert read(path) == expected, f"cut at byte {cut}"
        # The torn tail is gone, so new records land after good ones.
        write(path, [C])
        assert read(path) == [*expected, C], f"cut at byte {cut}"


def test_damage_to_acknowledged_data_is_refused_not_skipped(tmp_path: Path) -> None:
    path = tmp_path / "j"
    sizes = write(path, [A], [B], [C])
    whole = bytearray(path.read_bytes())
    for at in range(sizes[2]):  # every byte before the last frame
        damaged = bytearray(whole)
        damaged[at] ^= 0xFF
        path.write_bytes(damaged)
        with pytest.raises(JournalCorrupt):
            read(path)
        assert path.read_bytes() == damaged  # and the evidence is left alone


def test_a_tail_of_zeros_is_a_torn_write(tmp_path: Path) -> None:
    # What some filesystems leave after a power cut: the size grew, the data didn't land.
    path = tmp_path / "j"
    write(path, [A])
    with open(path, "ab") as f:
        f.write(b"\0" * 500)
    assert read(path) == [A]


def test_compaction_replaces_history_and_keeps_later_records(tmp_path: Path) -> None:
    path = tmp_path / "j"
    journal = Journal(path, compact_min_bytes=1000)
    list(journal.replay())
    for _ in range(20):
        journal.append(*B)
    assert journal.should_compact()
    journal.sync(journal.seq)
    before = path.stat().st_size
    journal.compact([A])
    journal.append(*C)
    journal.sync(journal.seq)
    journal.close()

    assert path.stat().st_size < before / 5
    assert read(path) == [A, C]


def test_a_crash_during_compaction_keeps_the_old_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "j"
    write(path, [A, B])
    journal = Journal(path)
    list(journal.replay())
    journal.compact([A])
    journal.append(*C)

    def crash(src: object, dst: object) -> None:
        raise OSError("crash before the rename")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", crash)
        with pytest.raises(JournalFailed):
            journal.sync(journal.seq)
    journal.close()
    assert read(path) == [A, B]


def test_a_failed_fsync_stops_the_journal_for_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failures = []
    journal = Journal(tmp_path / "j", on_failure=lambda: failures.append(1))
    list(journal.replay())

    def fail(fd: int) -> None:
        raise OSError("disk error")

    journal.append(*A)
    with monkeypatch.context() as m:
        m.setattr(journal_module, "_fsync", fail)
        with pytest.raises(JournalFailed):
            journal.sync(journal.seq)
    assert failures == [1]
    # The disk works again, but what it holds is unknown: never say "saved" after this.
    with pytest.raises(JournalFailed):
        journal.sync(1)
    with pytest.raises(JournalFailed):
        journal.append(*B)


def test_only_one_process_may_use_a_journal(tmp_path: Path) -> None:
    first = Journal(tmp_path / "j")
    with pytest.raises(JournalLocked):
        Journal(tmp_path / "j")
    first.close()
    Journal(tmp_path / "j").close()


def test_concurrent_writers_share_fsyncs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    journal = Journal(tmp_path / "j")
    list(journal.replay())
    fsyncs = []

    def slow_fsync(fd: int) -> None:
        fsyncs.append(fd)
        time.sleep(0.01)

    monkeypatch.setattr(journal_module, "_fsync", slow_fsync)

    def work(worker: int) -> None:
        for i in range(10):
            journal.append({"worker": worker, "i": i})
            journal.sync(journal.seq)

    threads = [threading.Thread(target=work, args=(w,)) for w in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    journal.close()

    records = [meta for meta, _ in read(tmp_path / "j")]
    assert len(records) == 160
    for worker in range(16):
        assert [m["i"] for m in records if m["worker"] == worker] == list(range(10))
    assert len(fsyncs) < 80  # 160 if every writer paid for its own


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_the_file_is_private(tmp_path: Path) -> None:
    write(tmp_path / "dir" / "j", [A])
    assert (tmp_path / "dir" / "j").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "dir").stat().st_mode & 0o777 == 0o700


def test_a_file_that_is_not_a_journal_is_refused(tmp_path: Path) -> None:
    (tmp_path / "j").write_text(json.dumps({"not": "a journal"}))
    with pytest.raises(JournalCorrupt):
        read(tmp_path / "j")
