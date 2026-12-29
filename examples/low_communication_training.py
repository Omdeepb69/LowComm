"""Train one model on several machines while sending very little between them.

    python examples/low_communication_training.py                  # DiLoCo-style
    python examples/low_communication_training.py --every-step     # ordinary data parallel

Averaging gradients after every step needs a fast network. DiLoCo lets each
worker take many steps alone, then averages how far the weights moved. This
script does both with the same model, data and number of steps, and counts the
bytes, so you can see what the difference costs and saves.

The model is a tiny byte-level GPT and the text is Python's own help pages, so it
runs on a CPU in about a minute with nothing to download. Workers keep no state
between rounds: any node can take any task, and one that vanishes costs only its
own task.
"""

import argparse
import io
import json
import time
from itertools import islice
from pathlib import Path
from typing import Any

import _example
import numpy as np
import torch

import lowcomm
from lowcomm.cli import parse_requirement
from lowcomm.connector.batch import SubmitterAPI
from lowcomm.connector.probe import probe_capabilities
from lowcomm.training.data import iter_batches
from lowcomm.training.model import GPT, GPTConfig, param_dict
from lowcomm.training.schedule import WarmupCosine
from lowcomm.training.trainer import InnerTrainer, TrainConfig, evaluate, lm_loss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Tensors = dict[str, torch.Tensor]
Job = dict[str, Any]


def load_tokens() -> np.ndarray:
    from pydoc_data.topics import topics

    return np.frombuffer("\n".join(topics.values()).encode(), dtype=np.uint8)


def pack(meta: Job, tensors: Tensors) -> bytes:
    buffer = io.BytesIO()
    arrays = {k: v.detach().cpu().numpy() for k, v in tensors.items()}
    np.savez(buffer, allow_pickle=False, _meta=np.array(json.dumps(meta)), **arrays)
    return buffer.getvalue()


def unpack(data: bytes) -> tuple[Job, Tensors]:
    with np.load(io.BytesIO(data), allow_pickle=False) as file:
        meta = json.loads(str(file["_meta"]))
        return meta, {k: torch.from_numpy(file[k]) for k in file.files if k != "_meta"}


def train_piece(payload: bytes) -> bytes:
    """Take the weights, train on one slice of the text, return the change."""
    job, weights = unpack(payload)
    model = GPT(GPTConfig(**job["model"])).to(DEVICE)
    params = param_dict(model)
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(weights[name])
    batches = iter_batches(load_tokens(), job["start"], job["end"], job["batch_size"],
                           model.config.seq_len, job["seed"])  # fmt: skip
    if job["inner_steps"] == 0:  # ordinary data parallel: one gradient
        inputs, targets = next(iter(batches))
        loss = lm_loss(model(inputs.to(DEVICE)), targets.to(DEVICE))
        loss.backward()
        return pack(
            {"loss": loss.item()}, {k: p.grad for k, p in params.items() if p.grad is not None}
        )
    trainer = InnerTrainer(model, TrainConfig(WarmupCosine(**job["schedule"])), DEVICE)
    result = trainer.train(batches, job["first_step"], job["inner_steps"])
    moved = {k: weights[k].to(DEVICE) - p.detach() for k, p in params.items()}
    return pack({"loss": result.mean_loss}, moved)


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    tokens = load_tokens()
    held_out = int(len(tokens) * 0.9)
    shard = held_out // args.workers
    config = GPTConfig(vocab_size=256, seq_len=args.seq_len, n_layer=args.layers,
                       n_head=args.heads, n_embd=args.width)  # fmt: skip
    torch.manual_seed(args.seed)
    model = GPT(config)
    params = param_dict(model)
    inner = 0 if args.every_step else args.inner_steps
    rounds = args.steps // max(1, inner)
    schedule = {"peak_lr": args.lr, "warmup_steps": args.steps // 10, "total_steps": args.steps}
    if args.every_step:
        outer: torch.optim.Optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    else:
        outer = torch.optim.SGD(params.values(), args.outer_lr, args.outer_momentum, nesterov=True)

    def held_out_loss() -> float:
        batches = iter_batches(tokens, held_out, len(tokens), 32, args.seq_len, seed=0)
        return evaluate(model, islice(batches, args.eval_batches), torch.device("cpu"))

    print(f"{sum(p.numel() for p in params.values()):,} parameters, {args.workers} workers, "
          f"{args.steps} steps each in {rounds} rounds")  # fmt: skip
    print(f"{'step':>5}  {'loss':>6}  {'MB moved':>8}")
    history = [{"step": 0, "loss": held_out_loss(), "mb": 0.0}]
    moved_bytes, start = 0, time.monotonic()
    for r in range(rounds):
        payloads = [
            pack({"model": config.__dict__, "schedule": schedule, "inner_steps": inner,
                  "first_step": r * inner, "batch_size": args.batch_size,
                  "start": w * shard, "end": (w + 1) * shard,
                  "seed": args.seed + r * args.workers + w}, params)
            for w in range(args.workers)
        ]  # fmt: skip
        results = lowcomm.map_tasks("train_piece", payloads, api=api,
                                    require=dict(args.require),
                                    task_timeout=args.task_timeout)  # fmt: skip
        changes = [unpack(data)[1] for data in results]
        for name, p in params.items():
            p.grad = torch.stack([change[name] for change in changes]).mean(0)
        if args.every_step:
            for group in outer.param_groups:
                group["lr"] = WarmupCosine(**schedule)(r)
        outer.step()
        moved_bytes += sum(map(len, payloads)) + sum(map(len, results))
        step = (r + 1) * max(1, inner)
        if step % args.eval_every < max(1, inner) or r == rounds - 1:
            history.append({"step": step, "loss": held_out_loss(), "mb": moved_bytes / 1e6})
            print("{step:5}  {loss:6.3f}  {mb:8.1f}".format(**history[-1]), flush=True)
    print(f"done in {time.monotonic() - start:.0f} s")
    if args.save:
        args.save.write_text(json.dumps(history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--every-step", action="store_true", help="average gradients every step")
    parser.add_argument("--workers", type=int, default=2, help="tasks per round")
    parser.add_argument("--steps", type=int, default=400, help="training steps per worker")
    parser.add_argument("--inner-steps", type=int, default=40, help="steps between averaging")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--outer-lr", type=float, default=0.7)
    parser.add_argument("--outer-momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=40, help="steps between evaluations")
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--task-timeout", type=float, default=900.0)
    parser.add_argument("--require", type=parse_requirement, action="append", default=[],
                        metavar="NAME=MIN")  # fmt: skip
    parser.add_argument("--save", type=Path, help="write the loss curve to this JSON file")
    _example.run({"train_piece": train_piece}, submit, parser,
                 capabilities=lambda: probe_capabilities(DEVICE))  # fmt: skip
