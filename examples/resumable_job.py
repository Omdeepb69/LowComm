"""A long job you can stop and start again without redoing finished work.

    python examples/resumable_job.py --out results      # Ctrl-C it halfway
    python examples/resumable_job.py --out results      # picks up where it was

Each result is written to its own file the moment it arrives, under a name made
from its input. A second run skips every input that already has a file. Use this
shape for anything that runs longer than you want to keep a terminal open: the
coordinator forgets finished results after ``--retain-finished`` seconds.
"""

import argparse
import hashlib
import os
import time
from pathlib import Path

import _example

from lowcomm.connector.batch import SubmitterAPI, cancel_all
from lowcomm.connector.coordinator import TaskState


def slow_reverse(payload: bytes) -> bytes:
    time.sleep(0.1)  # stands in for a model
    return payload[::-1]


def save(path: Path, data: bytes) -> None:
    """All or nothing: a crash mid-write never leaves half a result behind."""
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = [f"document {i}".encode() for i in range(args.count)]
    paths = {args.out / f"{hashlib.sha256(x).hexdigest()[:16]}.bin": x for x in inputs}
    todo = {path: x for path, x in paths.items() if not path.exists()}
    print(f"{len(paths) - len(todo)} of {len(paths)} already done, {len(todo)} to go", flush=True)

    waiting = {api.submit("reverse", x, {}): path for path, x in todo.items()}
    failed = 0
    try:
        while waiting:
            for task_id, path in list(waiting.items()):
                status = api.status(task_id)
                if status.state is TaskState.DONE:
                    save(path, api.result(task_id))
                elif status.state is TaskState.FAILED:
                    failed += 1  # no file, so the next run tries it again
                    print(f"{path.name}: {status.error}")
                else:
                    continue
                del waiting[task_id]
            time.sleep(args.poll)
    finally:
        cancel_all(api, waiting)
    print(f"finished: {len(todo) - failed} new results in {args.out}, {failed} failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("runs/resumable"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--poll", type=float, default=0.05, help="seconds between checks")
    _example.run({"reverse": slow_reverse}, submit, parser)
