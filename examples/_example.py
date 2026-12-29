"""What the examples share: running one file in three ways.

    python examples/NAME.py            # local: coordinator and nodes in this process
    python examples/NAME.py worker     # join a real pool    (LOWCOMM_CODE = join code)
    python examples/NAME.py submit     # send it the work    (LOWCOMM_CODE = owner code)

In your own project you need only two lines of this: ``lowcomm.serve(handlers)``
on the machines, and ``lowcomm.map_tasks(...)`` wherever you submit from.
"""

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence

import lowcomm
from lowcomm.connector.agent import Handler
from lowcomm.connector.batch import SubmitterAPI
from lowcomm.connector.coordinator import CoordinatorConfig


def run(
    handlers: Mapping[str, Handler],
    submit: Callable[[SubmitterAPI, argparse.Namespace], None],
    parser: argparse.ArgumentParser,
    *,
    nodes: int | Sequence[Mapping[str, float]] = 2,
    config: CoordinatorConfig | None = None,
    capabilities: Callable[[], Mapping[str, float]] = dict,
    quiet: bool = False,
) -> None:
    """``nodes`` and ``config`` describe the local pool; ``capabilities`` measures a
    real worker. ``quiet`` hides the nodes' log, for examples that fail on purpose."""
    parser.add_argument(
        "mode", nargs="?", choices=["local", "worker", "submit"], default="local",
        help="local needs no setup; the others use the room code in LOWCOMM_CODE",
    )  # fmt: skip
    args = parser.parse_args()
    if args.mode == "worker":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        lowcomm.serve(handlers, capabilities=capabilities())
    elif args.mode == "submit":
        submit(lowcomm.connect(), args)
    else:
        if quiet:
            logging.disable(logging.CRITICAL)
        with lowcomm.local_pool(handlers, nodes, config) as api:
            submit(api, args)
