"""Runs inference tasks with a Hugging Face causal LM on one device.

The node loads a model on first use and keeps the most recent one in memory,
so later chunks for the same model skip the load.

A task names a model, and whoever submits tasks must never be able to run code
on a node that way. So:

- ``trust_remote_code`` is always off: no Python shipped in a model repo runs.
- Only safetensors weights load. Older ``.bin`` weights are pickles, and
  unpickling can execute arbitrary code.
- A name that is an existing local path is refused unless the node operator
  allowed it, so a task can't make a node read files from its disk.
- The node operator can restrict models to an explicit allow-list.
"""

import logging
import os
import time

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationMixin,
    PreTrainedTokenizerBase,
)

from lowcomm.connector.agent import Handler
from lowcomm.connector.errors import BadRequest
from lowcomm.workloads.inference import InferenceRequest, InferenceResult

log = logging.getLogger(__name__)


def default_dtype(device: torch.device) -> torch.dtype:
    # fp16 on GPUs: T4s (compute capability 7.5) have no bf16. fp32 on CPU,
    # where fp16 is slow or unsupported for many ops.
    return torch.float16 if device.type in ("cuda", "mps") else torch.float32


def describe(device: torch.device) -> str:
    if device.type == "cuda":
        return f"{device} ({torch.cuda.get_device_name(device)})"
    if device.type == "mps":
        return "mps (Apple GPU)"
    return str(device)


def _synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, so timings count the work and not just its launch."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


class HFGenerator:
    """Runs InferenceRequests on one device. Not thread-safe; one per agent."""

    def __init__(
        self, device: torch.device, dtype: torch.dtype, allowed_models: frozenset[str] | None
    ) -> None:
        """``allowed_models`` None means any Hub model; a set restricts to exactly those."""
        self._device = device
        self._dtype = dtype
        self._allowed = allowed_models
        self._name: str | None = None
        self._model: GenerationMixin | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None

    def __call__(self, request: InferenceRequest) -> InferenceResult:
        load_seconds = self._load(request.model)
        model, tokenizer = self._model, self._tokenizer
        assert model is not None and tokenizer is not None
        inputs = tokenizer(list(request.prompts), return_tensors="pt", padding=True)
        inputs = inputs.to(self._device)
        sampling = request.temperature > 0
        options = (
            {"do_sample": True, "temperature": request.temperature}
            if sampling
            else {"do_sample": False}
        )
        torch.manual_seed(request.seed)

        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                **options,
            )
        _synchronize(self._device)
        generate_seconds = time.perf_counter() - start

        new = output[:, inputs["input_ids"].shape[1] :]
        return InferenceResult(
            completions=tuple(tokenizer.batch_decode(new, skip_special_tokens=True)),
            model=request.model,
            device=describe(self._device),
            dtype=str(self._dtype).removeprefix("torch."),
            new_tokens=int((new != tokenizer.pad_token_id).sum()),
            generate_seconds=generate_seconds,
            load_seconds=load_seconds,
        )

    def _load(self, name: str) -> float:
        if name == self._name:
            return 0.0
        self._check_allowed(name)
        self._model = self._tokenizer = self._name = None  # free the old model first
        _empty_cache(self._device)
        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        # Decoder-only models generate after the last token, so pad on the left.
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=self._dtype, trust_remote_code=False, use_safetensors=True
        )
        if not isinstance(model, GenerationMixin):
            raise BadRequest(f"model {name!r} cannot generate text")
        loaded = {p.dtype for p in model.parameters()}
        if loaded != {self._dtype}:
            # Never report fp16 numbers for a model that silently loaded as fp32.
            raise RuntimeError(f"asked for {self._dtype}, weights loaded as {loaded}")
        model.to(self._device)  # type: ignore[arg-type]  # transformers' decorator mis-types .to()
        model.eval()
        self._model = model
        self._tokenizer, self._name = tokenizer, name
        return time.perf_counter() - start

    def _check_allowed(self, name: str) -> None:
        if self._allowed is not None:
            if name not in self._allowed:
                raise BadRequest(f"model {name!r} is not on this node's allow-list")
        elif os.path.exists(name):
            raise BadRequest(f"model {name!r} is a local path; the node operator must allow it")


def inference_handler(
    device: torch.device, dtype: torch.dtype, allowed_models: frozenset[str] | None
) -> Handler:
    log.info(
        "inference on %s in %s, transformers %s", describe(device), dtype, transformers.__version__
    )
    generator = HFGenerator(device, dtype, allowed_models)
    return lambda payload: generator(InferenceRequest.from_bytes(payload)).to_bytes()
