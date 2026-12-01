"""Batch inference workload: the task format.

A task carries an InferenceRequest (a model name plus a chunk of prompts) and
returns an InferenceResult. Both travel as JSON. This module has no ML
dependencies, so a submitter can build requests without torch or
transformers. The engine that runs them on a node is in ``hf.py``.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from lowcomm.connector import wire
from lowcomm.connector.errors import BadRequest

KIND = "infer"


@dataclass(frozen=True)
class InferenceRequest:
    model: str
    prompts: tuple[str, ...]
    max_new_tokens: int
    temperature: float = 0.0
    """0 means greedy decoding (deterministic); above 0 samples, seeded by ``seed``."""
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.model:
            raise BadRequest("model must be non-empty")
        if not self.prompts:
            raise BadRequest("prompts must be non-empty")
        if self.max_new_tokens < 1:
            raise BadRequest("max_new_tokens must be at least 1")
        if self.temperature < 0:
            raise BadRequest("temperature must be non-negative")

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self), allow_nan=False).encode()

    @classmethod
    def from_bytes(cls, data: bytes) -> "InferenceRequest":
        meta = _load_json(data)
        return cls(
            model=wire.get_str(meta, "model"),
            prompts=tuple(wire.get_str_list(meta, "prompts")),
            max_new_tokens=wire.get_int(meta, "max_new_tokens"),
            temperature=wire.get_float(meta, "temperature"),
            seed=wire.get_int(meta, "seed"),
        )


@dataclass(frozen=True)
class InferenceResult:
    completions: tuple[str, ...]
    model: str
    device: str
    dtype: str
    """The dtype the weights actually loaded in, checked on the node."""
    new_tokens: int
    """Generated tokens across the chunk, excluding padding."""
    generate_seconds: float
    load_seconds: float
    """Model load time paid by this task; 0 when the model was already loaded."""

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self), allow_nan=False).encode()

    @classmethod
    def from_bytes(cls, data: bytes) -> "InferenceResult":
        meta = _load_json(data)
        return cls(
            completions=tuple(wire.get_str_list(meta, "completions")),
            model=wire.get_str(meta, "model"),
            device=wire.get_str(meta, "device"),
            dtype=wire.get_str(meta, "dtype"),
            new_tokens=wire.get_int(meta, "new_tokens"),
            generate_seconds=wire.get_float(meta, "generate_seconds"),
            load_seconds=wire.get_float(meta, "load_seconds"),
        )


def _load_json(data: bytes) -> wire.Meta:
    try:
        meta = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadRequest(f"invalid JSON: {e}") from e
    if not isinstance(meta, dict):
        raise BadRequest("expected a JSON object")
    return meta


def make_requests(
    model: str,
    prompts: Sequence[str],
    chunk_size: int,
    max_new_tokens: int,
    temperature: float,
    seed: int,
) -> list[InferenceRequest]:
    """Split prompts into chunks, one task each. Chunk i is seeded ``seed + i`` so
    sampled outputs don't repeat across chunks but stay reproducible."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    return [
        InferenceRequest(
            model, tuple(prompts[i : i + chunk_size]), max_new_tokens, temperature, seed + n
        )
        for n, i in enumerate(range(0, len(prompts), chunk_size))
    ]
