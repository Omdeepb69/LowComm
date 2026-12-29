"""What happens to a task that crashes, one that hangs, and one that never works.

    python examples/retries_and_timeouts.py

- A handler that raises: the task goes to another try, up to ``max_attempts``.
- A handler that hangs: ``max_seconds`` takes the task back, even though the node
  is still sending heartbeats.
- A task that fails every time is marked failed, with the last error.
"""

import argparse
import time
from collections import Counter

import _example

from lowcomm.connector.batch import SubmitterAPI
from lowcomm.connector.coordinator import CoordinatorConfig, TaskState

tries: Counter[bytes] = Counter()


def unreliable(payload: bytes) -> bytes:
    """Misbehaves on purpose. Counting tries in the process works only because the
    local pool's nodes share one; a real handler shouldn't rely on that."""
    tries[payload] += 1
    if payload == b"crashes once" and tries[payload] == 1:
        raise ConnectionError("the model server hung up")
    if payload == b"hangs once" and tries[payload] == 1:
        time.sleep(1.5)
    if payload == b"never works":
        raise ValueError("this input is broken")
    return b"ok"


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    names = [b"works", b"crashes once", b"hangs once", b"never works"]
    ids = {name: api.submit("unreliable", name, {}, args.max_seconds) for name in names}
    for name, task_id in ids.items():
        while (status := api.status(task_id)).state not in (TaskState.DONE, TaskState.FAILED):
            time.sleep(0.02)
        error = "" if status.state is TaskState.DONE else status.error
        attempts = f"{status.attempts} attempt{'s' if status.attempts > 1 else ''}"
        print(f"{name.decode():<14}{status.state:<8}{attempts:<12}{error}".rstrip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--max-seconds", type=float, default=0.5, help="per attempt")
    config = CoordinatorConfig(max_attempts=3)
    _example.run({"unreliable": unreliable}, submit, parser, config=config, quiet=True)
