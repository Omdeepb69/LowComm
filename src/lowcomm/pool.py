"""The short way to use a pool from Python.

    lowcomm.serve({"primes": count_primes})        # a machine that does work
    lowcomm.map_tasks("primes", payloads)          # results, in the order of payloads

    with lowcomm.local_pool({"primes": count_primes}) as api:    # no network, for tests
        lowcomm.map_tasks("primes", payloads, api=api)

``connect`` reads the room code from LOWCOMM_CODE (or a code file), and
everything else from the same settings the command line uses (see
``settings``), so scripts need no addresses, keys or timeouts in them.
"""

import dataclasses
import logging
import os
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from lowcomm import settings
from lowcomm.connector.agent import AgentConfig, Handler, NodeAgent, NodeAPI
from lowcomm.connector.batch import SubmitterAPI, cancel_all, gather, submit_all
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig
from lowcomm.connector.http import HttpCoordinatorClient
from lowcomm.connector.probe import probe_host
from lowcomm.connector.rooms import RoomCode

log = logging.getLogger(__name__)

MIB = 1 << 20
DEFAULT_HTTP_TIMEOUT = 30.0
DEFAULT_MAX_BODY_MIB = 512
"""Fits a 125M-parameter fp32 pseudo-gradient (about 500 MB)."""
DEFAULT_RESULT_POLL = 2.0
LOCAL_POLL = 0.01


def read_room_code(code_file: str | None, url: str | None) -> RoomCode:
    """The room code from ``code_file``, or from LOWCOMM_CODE. ``url`` replaces the
    address inside it: a tunnel's address can change; the room and key don't."""
    if code_file:
        text = Path(code_file).expanduser().read_text()
    else:
        text = os.environ.get(settings.CODE_ENV, "")
    if not text.strip():
        raise ValueError(f"no room code: set {settings.CODE_ENV} or give a code file")
    code = RoomCode.decode(text)
    return dataclasses.replace(code, url=url) if url else code


def connect(
    code: RoomCode | str | None = None,
    *,
    url: str | None = None,
    http_timeout: float | None = None,
    max_body_mib: float | None = None,
) -> HttpCoordinatorClient:
    """A client for one room. What you don't pass comes from the settings."""
    config = settings.ConfigFile()
    url = url or settings.text(config, "", "url")
    if code is None:
        code = read_room_code(settings.text(config, "", "code_file"), url)
    else:
        code = RoomCode.decode(code) if isinstance(code, str) else code
        code = dataclasses.replace(code, url=url) if url else code
    if http_timeout is None:
        http_timeout = settings.number(config, "", "http_timeout", DEFAULT_HTTP_TIMEOUT)
    if max_body_mib is None:
        max_body_mib = settings.number(config, "", "max_body_mib", DEFAULT_MAX_BODY_MIB)
    return HttpCoordinatorClient(
        code.url,
        key=code.key,
        pin=code.pin,
        timeout=http_timeout,
        max_body_bytes=int(max_body_mib * MIB),
    )


def _agent_config() -> AgentConfig:
    config = settings.ConfigFile()

    def value(name: str, default: float) -> float:
        return settings.number(config, "node", name, default)

    return AgentConfig(
        poll_interval=value("poll_interval", AgentConfig.poll_interval),
        retry_min=value("retry_min", AgentConfig.retry_min),
        retry_max=value("retry_max", AgentConfig.retry_max),
        heartbeats_per_ttl=int(value("heartbeats_per_ttl", AgentConfig.heartbeats_per_ttl)),
    )


def serve(
    handlers: Mapping[str, Handler],
    *,
    api: NodeAPI | None = None,
    capabilities: Mapping[str, float] | None = None,
    config: AgentConfig | None = None,
    stop: threading.Event | None = None,
) -> None:
    """Join a room and run its tasks until ``stop`` is set or Ctrl-C.

    ``handlers`` maps a workload name to a function from bytes to bytes.
    ``capabilities`` are added to the measured CPU count and RAM; tasks can ask
    for a minimum of any of them. For a GPU, pass ``probe_capabilities(device)``.
    """
    agent = NodeAgent(
        api or connect(),
        handlers,
        {**probe_host(), **(capabilities or {})},
        config or _agent_config(),
        stop or threading.Event(),
    )
    try:
        agent.run()
    except KeyboardInterrupt:
        # A task that was running goes back in the queue when its lease ends.
        log.info("stopped")


def map_tasks(
    kind: str,
    payloads: Iterable[bytes],
    *,
    api: SubmitterAPI | None = None,
    require: Mapping[str, float] | None = None,
    task_timeout: float | None = None,
    timeout: float | None = None,
    poll_interval: float | None = None,
    stop: threading.Event | None = None,
) -> list[bytes]:
    """Run one task per payload and return the results in the same order.

    ``require`` sets capability minimums. ``task_timeout`` limits one attempt, in
    seconds; ``timeout`` limits the whole job. If a task fails for good, or the
    job is stopped for any reason, the unfinished tasks are cancelled and the
    error is raised.
    """
    if api is None:
        api = connect()
    if poll_interval is None:
        local = isinstance(api, Coordinator)
        poll_interval = LOCAL_POLL if local else DEFAULT_RESULT_POLL
    task_ids = submit_all(api, kind, payloads, require or {}, task_timeout)
    try:
        return gather(
            api,
            task_ids,
            poll_interval=poll_interval,
            timeout=timeout,
            stop=stop or threading.Event(),
        )
    except BaseException:
        cancel_all(api, task_ids)
        raise


@contextmanager
def local_pool(
    handlers: Mapping[str, Handler],
    nodes: int | Sequence[Mapping[str, float]] = 2,
    config: CoordinatorConfig | None = None,
) -> Iterator[Coordinator]:
    """A coordinator and its nodes on threads of this process: no network, no codes.

    For trying a handler out and for tests. ``nodes`` is how many to run, or a
    list with each one's capabilities. Node i's handlers run on a thread named
    ``node-i``.
    """
    coordinator = Coordinator(config or CoordinatorConfig())
    machines = [{}] * nodes if isinstance(nodes, int) else nodes
    agent_config = AgentConfig(poll_interval=LOCAL_POLL)
    stop = threading.Event()
    threads = [
        threading.Thread(
            target=NodeAgent(
                coordinator, handlers, {**probe_host(), **machine}, agent_config, stop
            ).run,
            name=f"node-{i}",
        )
        for i, machine in enumerate(machines)
    ]
    for thread in threads:
        thread.start()
    try:
        yield coordinator
    finally:
        stop.set()
        for thread in threads:
            thread.join()
