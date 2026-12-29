"""Score a language model on questions with known answers, across the pool.

    pip install "lowcomm[inference]"
    python examples/evaluate_llm.py --model HuggingFaceTB/SmolLM2-135M-Instruct

Uses the built-in ``infer`` workload, so on a real pool the machines just run
``lowcomm node``; only this script changes with your benchmark. The first run
downloads the model on every node.
"""

import argparse
import functools
import json
from pathlib import Path

import _example

import lowcomm
from lowcomm.cli import parse_requirement, pick_device
from lowcomm.connector.agent import Handler
from lowcomm.connector.batch import SubmitterAPI
from lowcomm.workloads.inference import KIND, InferenceResult, make_requests

QUESTIONS = [
    ("The capital of France is", "paris"),
    ("The capital of Japan is", "tokyo"),
    ("The opposite of hot is", "cold"),
    ("Two plus two equals", "4|four"),
    ("The largest planet in the solar system is", "jupiter"),
    ("Water is made of hydrogen and", "oxygen"),
    ("The author of Romeo and Juliet is", "shakespeare"),
    ("The chemical symbol for gold is", "au"),
]


@functools.cache
def handler() -> Handler:
    """The built-in workload, loaded on the first task. It needs transformers."""
    from lowcomm.workloads.hf import default_dtype, inference_handler

    device = pick_device("auto")
    return inference_handler(device, default_dtype(device), None)


def infer(payload: bytes) -> bytes:
    return handler()(payload)


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    questions = QUESTIONS
    if args.questions:  # JSONL with "prompt" and "answer" ("a|b" accepts either)
        rows = map(json.loads, args.questions.read_text(encoding="utf-8").splitlines())
        questions = [(r["prompt"], r["answer"].lower()) for r in rows]
    requests = make_requests(
        args.model, [q for q, _ in questions], args.chunk_size, args.max_new_tokens,
        temperature=0.0, seed=0,
    )  # fmt: skip
    raw = lowcomm.map_tasks(KIND, (r.to_bytes() for r in requests), api=api,
                            require=dict(args.require), task_timeout=args.task_timeout)  # fmt: skip
    answers = [text for r in raw for text in InferenceResult.from_bytes(r).completions]
    right = 0
    for (prompt, wanted), answer in zip(questions, answers, strict=True):
        ok = any(w in answer.lower() for w in wanted.split("|"))
        right += ok
        print(f"{'right' if ok else 'wrong'}  {prompt} ->{' '.join(answer.split(' '))!r}")
    print(f"{args.model}: {right} of {len(questions)} right")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--questions", type=Path, help="JSONL file with prompt and answer")
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--task-timeout", type=float, default=900.0)
    parser.add_argument("--require", type=parse_requirement, action="append", default=[],
                        metavar="NAME=MIN")  # fmt: skip
    _example.run({KIND: infer}, submit, parser, nodes=1)
