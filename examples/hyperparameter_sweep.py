"""Try many training settings at once, and keep going when some of them fail.

    python examples/hyperparameter_sweep.py

``lowcomm.map_tasks`` stops the whole job at the first task that fails for good.
A sweep shouldn't: a setting that diverges is a result too. So this one watches
the tasks itself, with ``submit_all``, ``status`` and ``result``.
"""

import argparse
import itertools
import json
import math
import time

import _example
import torch
from torch import nn

from lowcomm.connector.batch import SubmitterAPI, cancel_all, submit_all
from lowcomm.connector.coordinator import CoordinatorConfig, TaskState


def spirals(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaved spirals: easy to draw, not separable by a line."""
    g = torch.Generator().manual_seed(seed)
    turn = torch.rand(n, generator=g).sqrt() * 3 * math.pi
    label = torch.arange(n) % 2
    angle = turn + label * math.pi
    points = torch.stack([turn * angle.cos(), turn * angle.sin()], 1) / 10
    return points + 0.02 * torch.randn(n, 2, generator=g), label


def train(payload: bytes) -> bytes:
    p = json.loads(payload)
    # A generator of its own: nodes sharing one process mustn't share random state.
    g = torch.Generator().manual_seed(p["seed"])
    model = nn.Sequential(nn.Linear(2, p["width"]), nn.Tanh(),
                          nn.Linear(p["width"], p["width"]), nn.Tanh(),
                          nn.Linear(p["width"], 2))  # fmt: skip
    for w in model.parameters():
        nn.init.normal_(w, std=0.5 if w.dim() == 1 else w.shape[1] ** -0.5, generator=g)
    optimizer = torch.optim.SGD(model.parameters(), lr=p["lr"], momentum=0.9)
    points, labels = spirals(1000, seed=0)
    for _ in range(p["steps"]):
        loss = nn.functional.cross_entropy(model(points), labels)
        if loss.item() > 20 or not math.isfinite(loss.item()):
            raise ArithmeticError(f"training diverged, loss {loss.item():.0f}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    points, labels = spirals(1000, seed=1)
    with torch.no_grad():
        accuracy = (model(points).argmax(1) == labels).float().mean().item()
    return json.dumps({"accuracy": accuracy, "loss": loss.item()}).encode()


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    grid = [
        {"lr": lr, "width": width, "seed": args.seed, "steps": args.steps}
        for lr, width in itertools.product(args.lr, args.width)
    ]
    ids = submit_all(api, "train", (json.dumps(g).encode() for g in grid), {}, args.task_timeout)
    finished: dict[str, dict[str, float] | str] = {}
    try:
        while len(finished) < len(ids):
            for task_id in ids:
                if task_id in finished:
                    continue
                status = api.status(task_id)
                if status.state is TaskState.DONE:
                    finished[task_id] = json.loads(api.result(task_id))
                elif status.state is TaskState.FAILED:
                    finished[task_id] = status.error or "failed"
            time.sleep(args.poll)
    except KeyboardInterrupt:
        cancel_all(api, ids)
        raise

    rows = list(zip(grid, (finished[i] for i in ids), strict=True))
    rows.sort(key=lambda row: -1 if isinstance(row[1], str) else row[1]["accuracy"], reverse=True)
    print("accuracy    lr  width")
    for g, r in rows:
        shown = r if isinstance(r, str) else ""
        score = "  failed" if isinstance(r, str) else f"{r['accuracy']:8.1%}"
        print(f"{score}  {g['lr']:>4}  {g['width']:>5}  {shown}".rstrip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--lr", type=float, nargs="+", default=[0.01, 0.1, 30.0])
    parser.add_argument("--width", type=int, nargs="+", default=[8, 32])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-timeout", type=float, default=600.0)
    parser.add_argument("--poll", type=float, default=0.1, help="seconds between checks")
    # The same settings diverge again, so a second try is wasted here.
    config = CoordinatorConfig(max_attempts=1)
    _example.run({"train": train}, submit, parser, config=config, quiet=True)
