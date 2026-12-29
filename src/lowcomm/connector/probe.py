"""Measure what a node offers, reported as capabilities at registration.

A node is one agent driving one device. On a machine with two GPUs, run two
nodes (``cuda:0`` and ``cuda:1``). Each one reports only its own GPU, and a node
running on CPU reports no GPU. Values are measured, never assumed, and the
same code runs on Linux, Windows and macOS.
"""

import os
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    import torch


def probe_host() -> dict[str, float]:
    """The machine without its GPUs. Needs no torch."""
    return {
        "cpu_count": float(os.cpu_count() or 0),
        "ram_bytes": float(psutil.virtual_memory().total),
        "gpu_count": 0.0,
    }


def probe_capabilities(device: "torch.device") -> dict[str, float]:
    import torch

    caps = probe_host()
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        caps["gpu_count"] = 1.0
        caps["gpu_vram_bytes"] = float(props.total_memory)
        # e.g. 7.5 for a T4. bf16 needs >= 8.0, so a task can require it.
        caps["gpu_compute_capability"] = props.major + props.minor / 10
    elif device.type == "mps":
        caps["gpu_count"] = 1.0
        # Apple GPUs share system memory; this is the working set Metal recommends.
        caps["gpu_vram_bytes"] = float(torch.mps.recommended_max_memory())
    return caps
