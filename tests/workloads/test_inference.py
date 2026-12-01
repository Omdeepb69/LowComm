import shutil
from pathlib import Path

import pytest
import torch
import transformers
from safetensors.torch import load_file

from lowcomm.connector.errors import BadRequest
from lowcomm.workloads.hf import HFGenerator, default_dtype, inference_handler
from lowcomm.workloads.inference import InferenceRequest, InferenceResult, make_requests

CPU = torch.device("cpu")


def allowed(model_dir: Path, dtype: torch.dtype = torch.float32) -> HFGenerator:
    """A generator whose operator allowed the local test model."""
    return HFGenerator(CPU, dtype, frozenset({str(model_dir)}))


def request(model: Path, *prompts: str) -> InferenceRequest:
    return InferenceRequest(str(model), prompts, max_new_tokens=5)


def test_request_and_result_round_trip() -> None:
    req = InferenceRequest("m", ("a", "b"), max_new_tokens=3, temperature=0.7, seed=9)
    res = InferenceResult(("x", "y"), "m", "cpu", "float32", 6, 0.5, 1.5)
    assert InferenceRequest.from_bytes(req.to_bytes()) == req
    assert InferenceResult.from_bytes(res.to_bytes()) == res


@pytest.mark.parametrize(
    "data",
    [
        b"not json",
        b"[]",
        b'{"model": "m", "prompts": [], "max_new_tokens": 1, "temperature": 0, "seed": 0}',
        b'{"model": "m", "prompts": ["a"], "max_new_tokens": 0, "temperature": 0, "seed": 0}',
        b'{"model": "m", "prompts": ["a"], "max_new_tokens": 1, "temperature": -1, "seed": 0}',
        b'{"model": "m", "prompts": [1], "max_new_tokens": 1, "temperature": 0, "seed": 0}',
        b'{"model": "m", "prompts": ["a"], "max_new_tokens": 1.5, "temperature": 0, "seed": 0}',
    ],
)
def test_rejects_invalid_requests(data: bytes) -> None:
    with pytest.raises(BadRequest):
        InferenceRequest.from_bytes(data)


def test_make_requests_chunks_in_order_with_distinct_seeds() -> None:
    prompts = [f"p{i}" for i in range(7)]
    requests = make_requests("m", prompts, chunk_size=3, max_new_tokens=4, temperature=0, seed=10)

    assert [r.prompts for r in requests] == [("p0", "p1", "p2"), ("p3", "p4", "p5"), ("p6",)]
    assert [r.seed for r in requests] == [10, 11, 12]


def test_generates_one_completion_per_prompt(tiny_model_dir: Path) -> None:
    result = allowed(tiny_model_dir)(request(tiny_model_dir, "the cat", "a big red dog"))

    assert len(result.completions) == 2
    assert 0 < result.new_tokens <= 2 * 5
    assert (result.device, result.dtype) == ("cpu", "float32")
    assert result.load_seconds > 0


def test_model_is_loaded_once_and_reused(tiny_model_dir: Path) -> None:
    generator = allowed(tiny_model_dir)
    generator(request(tiny_model_dir, "the cat"))
    assert generator(request(tiny_model_dir, "the dog")).load_seconds == 0


def test_greedy_is_deterministic(tiny_model_dir: Path) -> None:
    generator = allowed(tiny_model_dir)
    req = request(tiny_model_dir, "the cat sat")
    assert generator(req).completions == generator(req).completions


def test_batching_with_left_padding_does_not_change_greedy_output(tiny_model_dir: Path) -> None:
    generator = allowed(tiny_model_dir)
    alone = generator(request(tiny_model_dir, "the cat")).completions[0]
    batched = generator(request(tiny_model_dir, "the cat", "a big red dog ran fast on the mat"))
    assert batched.completions[0] == alone


def test_sampling_is_reproducible_per_seed(tiny_model_dir: Path) -> None:
    generator = allowed(tiny_model_dir)

    def sample(seed: int) -> tuple[str, ...]:
        prompts = ["the cat"] * 4
        req = InferenceRequest(str(tiny_model_dir), tuple(prompts), 8, temperature=1.5, seed=seed)
        return generator(req).completions

    assert sample(1) == sample(1)
    assert sample(1) != sample(2)


def test_handler_speaks_bytes(tiny_model_dir: Path) -> None:
    handler = inference_handler(CPU, torch.float32, frozenset({str(tiny_model_dir)}))
    out = InferenceResult.from_bytes(handler(request(tiny_model_dir, "a dog").to_bytes()))
    assert len(out.completions) == 1


def test_default_dtype_is_fp16_on_gpu_and_fp32_on_cpu() -> None:
    assert default_dtype(torch.device("cuda")) is torch.float16
    assert default_dtype(CPU) is torch.float32


def test_refuses_to_run_in_a_dtype_other_than_requested(
    tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older transformers that ignored ``dtype=`` would load fp32 weights while
    we report fp16. The node must refuse rather than mislabel its numbers."""
    real = transformers.AutoModelForCausalLM.from_pretrained

    def ignores_dtype(name: str, **kwargs: object) -> object:
        kwargs.pop("dtype")
        return real(name, **kwargs)

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", ignores_dtype)
    with pytest.raises(RuntimeError, match="loaded as"):
        allowed(tiny_model_dir, torch.float64)(request(tiny_model_dir, "the cat"))


def test_refuses_local_paths_unless_the_operator_allowed_them(tiny_model_dir: Path) -> None:
    with pytest.raises(BadRequest, match="local path"):
        HFGenerator(CPU, torch.float32, None)(request(tiny_model_dir, "the cat"))


def test_refuses_models_off_the_allow_list(tiny_model_dir: Path) -> None:
    generator = HFGenerator(CPU, torch.float32, frozenset({"org/only-this-one"}))
    with pytest.raises(BadRequest, match="allow-list"):
        generator(request(tiny_model_dir, "the cat"))


def test_refuses_pickle_weights(tiny_model_dir: Path, tmp_path: Path) -> None:
    """``.bin`` weights are pickles; loading one can execute code."""
    pickled = tmp_path / "pickled-model"
    shutil.copytree(tiny_model_dir, pickled)
    weights = load_file(pickled / "model.safetensors")
    (pickled / "model.safetensors").unlink()
    torch.save(weights, pickled / "pytorch_model.bin")

    with pytest.raises(OSError, match="safetensors"):
        allowed(pickled)(request(pickled, "the cat"))
