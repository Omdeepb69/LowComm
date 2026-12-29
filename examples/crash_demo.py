"""Kill the coordinator while it works, and watch whether the job survives.

    python examples/crash_demo.py               # with the journal: nothing is lost
    python examples/crash_demo.py --no-journal  # memory only: the job is gone

Starts a real coordinator process and two nodes on this machine, submits a job,
then sends the coordinator SIGKILL (no warning, no cleanup) and starts it again.
Uses a temporary directory; your real ~/.lowcomm is not touched. Linux and macOS.
"""

import argparse
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from lowcomm.connector.agent import AgentConfig, NodeAgent
from lowcomm.connector.coordinator import TaskState
from lowcomm.connector.errors import UnknownTask
from lowcomm.connector.http import HttpAdminClient, HttpCoordinatorClient

START = time.monotonic()


def say(text: str) -> None:
    print(f"{time.monotonic() - START:6.2f}s  {text}", flush=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--no-journal", action="store_true")
    parser.add_argument("--tasks", type=int, default=30)
    parser.add_argument("--kills", type=int, default=3)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)  # the nodes' own retry messages

    port, admin_port = free_port(), free_port()
    with tempfile.TemporaryDirectory() as tmp:
        argv = [
            sys.executable, "-m", "lowcomm.cli", "coordinator",
            "--port", str(port), "--admin-port", str(admin_port),
            "--rooms-file", str(Path(tmp) / "rooms.json"),
            "--lease-ttl", "3", "--max-attempts", "20",
        ]  # fmt: skip
        if args.no_journal:
            argv.append("--no-journal")
        env = os.environ | {"LOWCOMM_ADMIN_KEY": "demo"}
        admin = HttpAdminClient(f"http://127.0.0.1:{admin_port}", key="demo", timeout=5)

        def launch() -> "subprocess.Popen[bytes]":
            p = subprocess.Popen(argv, env=env, stderr=subprocess.DEVNULL)
            while p.poll() is None:
                try:
                    admin.list_rooms()
                    return p
                except OSError:
                    time.sleep(0.02)
            raise SystemExit("the coordinator did not start")

        def client(key: str) -> HttpCoordinatorClient:
            url = f"http://127.0.0.1:{port}"
            return HttpCoordinatorClient(url, key=key, timeout=5, max_body_bytes=1 << 20)

        def work(payload: bytes) -> bytes:
            time.sleep(0.15)  # stands in for a model
            return payload.upper()

        process = launch()
        stop = threading.Event()
        config = AgentConfig(poll_interval=0.05, retry_min=0.05, retry_max=0.3)
        try:
            room = admin.create_room("demo")
            owner = client(room.owner_key)
            say(
                f"coordinator up (pid {process.pid}), {args.tasks} tasks submitted, 2 nodes working"
            )
            tasks = [owner.submit("upper", b"task %d" % i, {}) for i in range(args.tasks)]
            for _ in range(2):
                node = NodeAgent(client(room.join_key), {"upper": work}, {}, config, stop)
                threading.Thread(target=node.run, daemon=True).start()

            def done() -> int:
                return sum(owner.status(t).state is TaskState.DONE for t in tasks)

            for _ in range(args.kills):
                time.sleep(0.6)
                say(f"{done()} of {args.tasks} done. KILL -9 the coordinator")
                process.send_signal(signal.SIGKILL)
                process.wait()
                process = launch()
                try:
                    say(f"restarted (pid {process.pid}): it remembers {done()} finished tasks")
                except UnknownTask:
                    say("restarted: it has never heard of these tasks. The job is LOST")
                    return 1
            while done() < args.tasks:
                time.sleep(0.05)
            correct = all(owner.result(t) == b"TASK %d" % i for i, t in enumerate(tasks))
            say(f"all {args.tasks} done, every result correct: {correct}")
            say(f"attempts per task: at most {max(owner.status(t).attempts for t in tasks)}")
            return 0 if correct else 1
        finally:
            stop.set()
            process.kill()
            process.wait()


if __name__ == "__main__":
    sys.exit(main())
