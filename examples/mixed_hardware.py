"""Send each task to a machine that can run it.

    python examples/mixed_hardware.py

Nodes report what they have, tasks ask for minimums. The names are up to you:
``dataset_v2`` below just means "this machine has the dataset on its disk". On a
real node you would add it with ``lowcomm node --capability dataset_v2=1`` or
``lowcomm.serve(handlers, capabilities={"dataset_v2": 1})``.

The local pool pretends to be three different machines.
"""

import argparse
import platform
import threading
import time

import _example

import lowcomm
from lowcomm.connector.batch import SubmitterAPI

MACHINES: dict[str, dict[str, float]] = {
    "laptop without a GPU": {"gpu_count": 0},
    "T4 notebook": {"gpu_count": 1, "gpu_vram_bytes": 16e9},
    "lab desktop": {"gpu_count": 1, "gpu_vram_bytes": 24e9, "dataset_v2": 1},
}
JOBS: dict[str, dict[str, float]] = {
    "clean text": {},
    "7B model, 4-bit": {"gpu_vram_bytes": 8e9},
    "13B model, 8-bit": {"gpu_vram_bytes": 20e9},
    "train on dataset v2": {"gpu_count": 1, "dataset_v2": 1},
}


def work(payload: bytes) -> bytes:
    """Reports which machine ran it."""
    time.sleep(0.05)
    thread = threading.current_thread().name
    if thread.startswith("node-"):  # the local pool
        return list(MACHINES)[int(thread.removeprefix("node-"))].encode()
    return platform.node().encode()


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    print(f"{'task':<21}{'needs':<33}ran on")
    for job, needs in JOBS.items():
        payloads = [job.encode()] * args.copies
        ran_on = set(lowcomm.map_tasks("work", payloads, api=api, require=needs))
        wanted = ", ".join(f"{k} >= {v:g}" for k, v in needs.items()) or "nothing special"
        print(f"{job:<21}{wanted:<33}{'; '.join(sorted(m.decode() for m in ran_on))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--copies", type=int, default=9, help="tasks of each kind")
    _example.run({"work": work}, submit, parser, nodes=list(MACHINES.values()))
