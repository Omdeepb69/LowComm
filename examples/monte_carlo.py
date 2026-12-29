"""Price an Asian option by simulation, with a reproducible answer.

    python examples/monte_carlo.py --paths 4000000 --tasks 40

Each task gets its own random stream, derived from one seed. A task that is
retried on another machine draws the same numbers again, so the result doesn't
depend on which nodes did the work or how often they failed.
"""

import argparse
import json
import math

import _example
import numpy as np

import lowcomm
from lowcomm.connector.batch import SubmitterAPI


def simulate(payload: bytes) -> bytes:
    job = json.loads(payload)
    rng = np.random.default_rng([job["seed"], job["stream"]])
    dt = job["years"] / job["steps"]
    moves = rng.normal(
        (job["rate"] - job["volatility"] ** 2 / 2) * dt,
        job["volatility"] * math.sqrt(dt),
        (job["paths"], job["steps"]),
    )
    average = (job["spot"] * np.exp(np.cumsum(moves, axis=1))).mean(axis=1)
    payoff = math.exp(-job["rate"] * job["years"]) * np.maximum(average - job["strike"], 0)
    # Sums, not the paths: a task should send back as little as it can.
    return json.dumps([len(payoff), float(payoff.sum()), float((payoff**2).sum())]).encode()


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    market = {"spot": args.spot, "strike": args.strike, "rate": args.rate,
              "volatility": args.volatility, "years": args.years, "steps": args.steps}  # fmt: skip
    each = args.paths // args.tasks
    payloads = [
        json.dumps(market | {"seed": args.seed, "stream": i, "paths": each}).encode()
        for i in range(args.tasks)
    ]
    parts = [json.loads(r) for r in lowcomm.map_tasks("simulate", payloads, api=api)]
    n, total, squares = (math.fsum(column) for column in zip(*parts, strict=True))
    price = total / n
    error = 1.96 * math.sqrt((squares / n - price**2) / n)
    print(f"price {price:.4f} ± {error:.4f} (95%), from {int(n):,} paths in {args.tasks} tasks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--paths", type=int, default=200_000)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--volatility", type=float, default=0.2)
    parser.add_argument("--years", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=50, help="averaging dates per path")
    _example.run({"simulate": simulate}, submit, parser)
