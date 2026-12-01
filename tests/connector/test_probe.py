import os

import psutil
import pytest
import torch

from lowcomm.connector.probe import probe_capabilities


def test_cpu_node_reports_machine_values_and_no_gpu() -> None:
    caps = probe_capabilities(torch.device("cpu"))

    assert caps["cpu_count"] == os.cpu_count()
    assert caps["ram_bytes"] == psutil.virtual_memory().total
    assert caps["gpu_count"] == 0
    assert "gpu_vram_bytes" not in caps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_node_reports_its_own_device() -> None:
    caps = probe_capabilities(torch.device("cuda:0"))

    assert caps["gpu_count"] == 1
    assert caps["gpu_vram_bytes"] == torch.cuda.get_device_properties(0).total_memory


def test_apple_gpu_node_reports_metal_working_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 12 * 2**30)
    caps = probe_capabilities(torch.device("mps"))
    assert (caps["gpu_count"], caps["gpu_vram_bytes"]) == (1, 12 * 2**30)
