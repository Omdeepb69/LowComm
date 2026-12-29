"""The smallest useful job: split a range, count primes in each piece, add up.

    python examples/count_primes.py --below 2000000 --tasks 20

Use this shape for any pure function over many independent inputs.
"""

import argparse
import itertools
import json

import _example

import lowcomm
from lowcomm.connector.batch import SubmitterAPI


def count_primes(payload: bytes) -> bytes:
    low, high = json.loads(payload)
    found = sum(all(n % d for d in range(2, int(n**0.5) + 1)) for n in range(max(low, 2), high))
    return json.dumps(found).encode()


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    edges = [args.below * i // args.tasks for i in range(args.tasks + 1)]
    payloads = [json.dumps(edge).encode() for edge in itertools.pairwise(edges)]
    results = lowcomm.map_tasks("primes", payloads, api=api)
    print(f"{sum(map(json.loads, results)):,} primes below {args.below:,} ({args.tasks} tasks)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--below", type=int, default=200_000)
    parser.add_argument("--tasks", type=int, default=10)
    _example.run({"primes": count_primes}, submit, parser)
