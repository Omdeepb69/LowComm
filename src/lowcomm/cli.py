"""lowcomm: join GPU machines into one pool and run work on it.

    lowcomm key                          print a fresh random admin key
    lowcomm coordinator                  run the coordinator (room + admin servers)
    lowcomm room create NAME --public-url URL
    lowcomm room list | lowcomm room close ROOM_ID
    lowcomm node                         join a room and run tasks
    lowcomm infer --model M --prompts FILE
    lowcomm config show                  every setting, and where its value comes from

Every option can also be set in the environment or in a config file (see
``settings``). Secrets never go on the command line, where every user on the
machine can see them (``ps``). The admin key comes from LOWCOMM_ADMIN_KEY or
--admin-key-file, a room code from LOWCOMM_CODE or --code-file.
"""

import argparse
import importlib
import json
import logging
import os
import secrets
import signal
import ssl
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from lowcomm import settings
from lowcomm.connector.agent import AgentConfig, Handler, NodeAgent
from lowcomm.connector.batch import JobFailed, cancel_all, gather, submit_all
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig
from lowcomm.connector.errors import ConnectorError, Unauthorized
from lowcomm.connector.http import (
    DEFAULT_IDLE_TIMEOUT,
    LOOPBACK,
    DashboardConfig,
    HttpAdminClient,
    HttpCoordinatorClient,
    admin_server,
    is_loopback,
    room_server,
    url_host,
    validate_url,
)
from lowcomm.connector.journal import (
    DEFAULT_COMPACT_MIN_BYTES,
    Journal,
    JournalCorrupt,
    JournalLocked,
)
from lowcomm.connector.rooms import RoomCode, RoomRegistry
from lowcomm.connector.tls import (
    PinMismatch,
    cert_fingerprint,
    ensure_self_signed,
    server_context,
)
from lowcomm.pool import (
    DEFAULT_HTTP_TIMEOUT,
    DEFAULT_MAX_BODY_MIB,
    DEFAULT_RESULT_POLL,
    MIB,
    read_room_code,
)
from lowcomm.settings import ADMIN_KEY_ENV, CODE_ENV
from lowcomm.workloads.inference import KIND, InferenceResult, make_requests

if TYPE_CHECKING:
    # torch is imported only by commands that run work, so the coordinator
    # stays small (it may run on a 1 GB VPS).
    import torch

log = logging.getLogger("lowcomm")

# Uncommon ports, so lowcomm doesn't collide with dev servers on 8000/8001.
DEFAULT_PORT = 8470
DEFAULT_ADMIN_PORT = 8471


def _inference(
    device: "torch.device", dtype: "torch.dtype", allowed_models: frozenset[str] | None
) -> Handler:
    # Imported on demand: only nodes that run inference need transformers.
    from lowcomm.workloads.hf import inference_handler

    return inference_handler(device, dtype, allowed_models)


WORKLOADS: dict[str, Callable[["torch.device", "torch.dtype", frozenset[str] | None], Handler]] = {
    KIND: _inference
}

Command = Callable[[argparse.Namespace, threading.Event], int]


# ---- secrets ----------------------------------------------------------------


def _admin_key(args: argparse.Namespace) -> str:
    if args.admin_key_file:
        key = Path(args.admin_key_file).expanduser().read_text().strip()
        if not key:
            raise SystemExit(f"{args.admin_key_file} is empty")
        return key
    key = os.environ.get(ADMIN_KEY_ENV, "")
    if not key:
        raise SystemExit(
            f"{ADMIN_KEY_ENV} is not set. Generate one with `lowcomm key`, "
            "or keep it in a file and pass --admin-key-file."
        )
    return key


def _room_code(args: argparse.Namespace) -> RoomCode:
    try:
        return read_room_code(args.code_file, args.url)
    except FileNotFoundError as e:
        raise SystemExit(f"no room code: {e}") from None
    except ValueError as e:
        raise SystemExit(f"bad room code: {e}") from None


def _room_client(args: argparse.Namespace) -> HttpCoordinatorClient:
    code = _room_code(args)
    return HttpCoordinatorClient(
        code.url,
        key=code.key,
        timeout=args.http_timeout,
        max_body_bytes=args.max_body_mib * MIB,
        pin=code.pin,
    )


def _admin_client(args: argparse.Namespace) -> HttpAdminClient:
    return HttpAdminClient(
        f"http://{url_host(args.admin_host)}:{args.admin_port}",
        key=_admin_key(args),
        timeout=args.http_timeout,
    )


# ---- commands ---------------------------------------------------------------


def run_key(args: argparse.Namespace, stop: threading.Event) -> int:
    print(secrets.token_urlsafe(32))
    return 0


def _tls(args: argparse.Namespace) -> tuple[ssl.SSLContext | None, str | None]:
    """The room server's TLS context and, for a self-signed certificate, its pin."""
    if args.tls_self_signed:
        cert, key = ensure_self_signed(Path(args.tls_dir).expanduser())
        pin = cert_fingerprint(cert)
        log.info("self-signed TLS certificate %s, fingerprint %s", cert, pin)
        return server_context(cert, key), pin
    if args.tls_cert:
        log.info("TLS certificate %s", args.tls_cert)
        return server_context(
            Path(args.tls_cert).expanduser(), Path(args.tls_key).expanduser()
        ), None
    return None, None


def run_coordinator(args: argparse.Namespace, stop: threading.Event) -> int:
    admin_key = _admin_key(args)
    if bool(args.tls_cert) != bool(args.tls_key):
        raise SystemExit("--tls-cert and --tls-key go together")
    if args.tls_cert and args.tls_self_signed:
        raise SystemExit("use either --tls-self-signed or --tls-cert/--tls-key")
    config = CoordinatorConfig(
        lease_ttl=args.lease_ttl,
        max_attempts=args.max_attempts,
        retain_finished=args.retain_finished,
    )
    dashboard = DashboardConfig(
        refresh_seconds=args.dashboard_refresh,
        windows=tuple(args.dashboard_windows),
        rows=args.dashboard_rows,
        history=args.dashboard_history,
        error_chars=args.dashboard_error_chars,
    )
    if not is_loopback(args.admin_host):
        raise SystemExit(
            f"--admin-host {args.admin_host}: the admin server only listens on loopback. "
            "To reach it from elsewhere, use an SSH tunnel."
        )
    rooms_file = Path(args.rooms_file).expanduser()
    journal_dir = (
        Path(args.journal_dir).expanduser() if args.journal_dir else rooms_file.parent / "journal"
    )
    journal_broken = threading.Event()

    def on_journal_failure() -> None:
        # Exit rather than run on without durability. A restart recovers.
        journal_broken.set()
        stop.set()

    def make_coordinator(room_id: str) -> Coordinator:
        if not args.journal:
            return Coordinator(config)
        journal = Journal(
            journal_dir / f"{room_id}.journal",
            compact_min_bytes=int(args.journal_compact_mib * MIB),
            on_failure=on_journal_failure,
        )
        return Coordinator(config, journal=journal)

    try:
        registry = RoomRegistry(rooms_file, make_coordinator)
    except (JournalCorrupt, JournalLocked) as e:
        raise SystemExit(f"cannot recover the tasks: {e}") from None
    tls, pin = _tls(args)
    if tls is None and not is_loopback(args.host):
        log.warning("listening on %s without TLS; expose it only through a TLS tunnel", args.host)
    max_body = args.max_body_mib * MIB
    with (
        room_server(
            registry,
            host=args.host,
            port=args.port,
            max_body_bytes=max_body,
            tls=tls,
            idle_timeout=args.idle_timeout,
        ) as rooms,
        admin_server(
            registry,
            admin_key=admin_key,
            host=args.admin_host,
            port=args.admin_port,
            tls_pin=pin,
            room_url=rooms.url,
            dashboard=dashboard,
            idle_timeout=args.idle_timeout,
        ) as admin,
    ):
        log.info("rooms served on %s; admin on %s (loopback only)", rooms.url, admin.url)
        log.info("dashboard: %s/ (asks for the admin key)", admin.url)
        loaded = registry.rooms()
        log.info("%d room(s) loaded from %s", len(loaded), rooms_file)
        if not args.journal:
            log.warning("--no-journal: a restart will lose every task")
        else:
            unfinished = sum(r.stats["pending"] + r.stats["leased"] for r in loaded)
            log.info("%d unfinished task(s) recovered from %s", unfinished, journal_dir)
        stop.wait()
    if journal_broken.is_set():
        log.critical("coordinator stopped: it could no longer save tasks to %s", journal_dir)
        return 1
    log.info("coordinator stopped")
    return 0


def run_room_create(args: argparse.Namespace, stop: threading.Event) -> int:
    admin = _admin_client(args)
    url = args.public_url or _local_room_url(admin)
    try:
        validate_url(url)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    pin = admin.tls_pin()
    room = admin.create_room(args.name)
    print(f"room {room.name!r} created (id {room.room_id})\n")
    if pin:
        print(f"codes pin the coordinator's self-signed certificate ({pin[:16]}...)\n")
    print("OWNER code (keep private; submits work and reads results):")
    print(f"  {RoomCode(url, room.owner_key, pin).encode()}\n")
    print("JOIN code (give to people adding machines; can only run tasks):")
    print(f"  {RoomCode(url, room.join_key, pin).encode()}\n")
    print(f"Use a code via the {CODE_ENV} environment variable or --code-file.")
    if not args.public_url:
        print(f"\nThese codes point at {url}, so they only work on this machine.")
        print("For other machines, create a room with --public-url.")
    return 0


def _local_room_url(admin: HttpAdminClient) -> str:
    """The coordinator's own address, if this machine can use it as it is."""
    url = admin.room_url()
    if url is None or not is_loopback(urllib.parse.urlsplit(url).hostname or ""):
        raise SystemExit(
            "--public-url is needed: the coordinator can't know which address nodes reach it at"
        )
    return url


def run_room_list(args: argparse.Namespace, stop: threading.Event) -> int:
    for room, nodes in _admin_client(args).pool():
        stats = " ".join(f"{k}={v}" for k, v in room.stats.items())
        print(f"{room.room_id}  {room.name:<20} {stats}")
        for node in nodes:
            caps = node.capabilities
            gpus = int(caps.get("gpu_count", 0))
            vram = caps.get("gpu_vram_bytes", 0) / 1e9
            hardware = f"{gpus} GPU ({vram:.1f} GB)" if gpus else "CPU only"
            running = f"running {node.leases}" if node.leases else "idle"
            print(
                f"    node {node.node_id[:8]}  {hardware:<16} {int(caps.get('cpu_count', 0))} cores"
                f"  {running:<10} seen {node.idle_seconds:.0f}s ago"
            )
    return 0


def run_room_close(args: argparse.Namespace, stop: threading.Event) -> int:
    _admin_client(args).close_room(args.room_id)
    print(f"room {args.room_id} closed; its codes no longer work")
    return 0


def pick_device(name: str) -> "torch.device":
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"device {name} requested but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit(f"device {name} requested but the Apple GPU (MPS) is not available")
    return device


def _load_handler(spec: str) -> Handler:
    """Import ``module:function``, looking in the current directory first, like
    ``python -m`` does."""
    module_name, _, attribute = spec.partition(":")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        handler = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as e:
        raise SystemExit(f"cannot load handler {spec}: {e}") from None
    if not callable(handler):
        raise SystemExit(f"handler {spec} is not a function")
    loaded: Handler = handler
    return loaded


def run_node(args: argparse.Namespace, stop: threading.Event) -> int:
    import torch

    from lowcomm.connector.probe import probe_capabilities

    api = _room_client(args)
    device = pick_device(args.device)
    if args.dtype == "auto":
        from lowcomm.workloads.hf import default_dtype

        dtype = default_dtype(device)
    else:
        dtype = getattr(torch, args.dtype)
    allowed = frozenset(args.allow_model) if args.allow_model else None
    custom = dict(args.handler)
    # A node started for its own handlers runs only those, unless told otherwise.
    built_in = args.workload or ([] if custom else sorted(WORKLOADS))
    handlers = {name: WORKLOADS[name](device, dtype, allowed) for name in built_in}
    handlers |= {name: _load_handler(spec) for name, spec in custom.items()}
    capabilities = probe_capabilities(device) | dict(args.capability)
    log.info(
        "node on %s (%s), workloads %s, capabilities %s",
        device, dtype, sorted(handlers), capabilities,
    )  # fmt: skip
    config = AgentConfig(
        poll_interval=args.poll_interval,
        retry_min=args.retry_min,
        retry_max=args.retry_max,
        heartbeats_per_ttl=args.heartbeats_per_ttl,
    )
    try:
        NodeAgent(api, handlers, capabilities, config, stop).run()
    except Unauthorized:
        log.error(
            "the coordinator rejected this room code: the room was closed, or the code is wrong"
        )
        return 2
    except PinMismatch as e:
        log.error("%s", e)
        return 2
    return 0


def _read_prompts(path: str) -> list[str]:
    """One prompt per line; ``.jsonl`` files hold objects with a "prompt" field."""
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not path.endswith(".jsonl"):
        return lines
    prompts = [json.loads(line).get("prompt") for line in lines]
    if not all(isinstance(p, str) for p in prompts):
        raise SystemExit(f"every line of {path} needs a string 'prompt' field")
    return prompts


def parse_requirement(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    try:
        if not (sep and name):
            raise ValueError
        return name, float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected NAME=NUMBER, got {text!r}") from None


def _handler_spec(text: str) -> tuple[str, str]:
    name, _, target = text.partition("=")
    module, _, function = target.partition(":")
    if not (name and module and function):
        raise argparse.ArgumentTypeError(f"expected NAME=MODULE:FUNCTION, got {text!r}")
    return name, target


def run_infer(args: argparse.Namespace, stop: threading.Event) -> int:
    prompts = _read_prompts(args.prompts)
    if not prompts:
        raise SystemExit("no prompts given")
    api = _room_client(args)
    # Fail before spending GPU time, not after: a bad path would lose the results.
    out = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")  # noqa: SIM115
    try:
        return _infer(args, api, prompts, out, stop)
    finally:
        if out is not sys.stdout:
            out.close()


def _infer(
    args: argparse.Namespace,
    api: HttpCoordinatorClient,
    prompts: list[str],
    out: TextIO,
    stop: threading.Event,
) -> int:
    requests = make_requests(
        args.model, prompts, args.chunk_size, args.max_new_tokens, args.temperature, args.seed
    )
    start = time.monotonic()
    try:
        task_ids = submit_all(
            api, KIND, (r.to_bytes() for r in requests), dict(args.require), args.task_timeout
        )
    except OSError as e:
        log.error("cannot reach the coordinator: %s", e)
        return 1
    except ConnectorError as e:
        log.error("the coordinator refused the job: %s", e)
        return 1
    log.info("submitted %d prompts as %d tasks", len(prompts), len(task_ids))
    try:
        raw = gather(
            api, task_ids, poll_interval=args.poll_interval, timeout=args.timeout, stop=stop
        )
    except (JobFailed, TimeoutError, InterruptedError) as e:
        log.error("%s", e)
        # Don't leave the rest of the job running on other people's GPUs.
        log.info("cancelling the job's unfinished tasks")
        cancel_all(api, task_ids)
        return 1
    wall = time.monotonic() - start
    results = [InferenceResult.from_bytes(r) for r in raw]

    for request, result in zip(requests, results, strict=True):
        for prompt, completion in zip(request.prompts, result.completions, strict=True):
            record = {
                "prompt": prompt,
                "completion": completion,
                "device": result.device,
                "dtype": result.dtype,
            }
            out.write(json.dumps(record) + "\n")
    _summarize(results, wall)
    return 0


def _summarize(results: list[InferenceResult], wall: float) -> None:
    tokens = sum(r.new_tokens for r in results)
    gen = sum(r.generate_seconds for r in results)
    load = sum(r.load_seconds for r in results)
    devices = sorted({r.device for r in results})
    log.info(
        "%d new tokens in %.1fs wall (%.1f tok/s end to end); generation %.1fs, "
        "model loads %.1fs, summed over accepted results (re-run tasks' discarded "
        "results are not counted); devices: %s",
        tokens, wall, tokens / wall, gen, load, devices,
    )  # fmt: skip


# ---- lowcomm config ---------------------------------------------------------


def _rows(args: argparse.Namespace) -> Iterator[tuple[str, str, object, str, argparse.Action]]:
    """(section, option, value, origin, action) for every setting, as a command
    started now without any options would see them."""
    everywhere, sections = _sections(build_parser())
    config = settings.ConfigFile(args.config)
    for options in [everywhere, *sections]:
        values = argparse.Namespace()
        origins = options.resolve(values, config)
        for name, action in options.actions.items():
            yield options.section, name, getattr(values, name), origins[name], action


def run_config_show(args: argparse.Namespace, stop: threading.Event) -> int:
    path = settings.ConfigFile(args.config).path
    print(f"config file  {path}{'' if path.exists() else '  (none yet)'}")
    for name in (ADMIN_KEY_ENV, CODE_ENV):
        print(f"{name:<18} {'set' if os.environ.get(name) else 'not set'}")
    current = None
    seen = set()
    for section, name, value, origin, _ in _rows(args):
        if section != current:
            current = section
            print(f"\n[{section}]" if section else "")
        if (section, name) in seen:
            continue  # `room` has three commands that share options
        seen.add((section, name))
        shown = _toml(value) if value not in (None, []) else "-"
        source = "" if origin == "default" else f"  <- {origin}"
        print(f"  {name:<22} {shown}{source}".rstrip())
    for variable in settings.unknown_env(name for _, name in seen):
        print(f"\nwarning: {variable} is set, but no option reads it")
    return 0


def run_config_template(args: argparse.Namespace, stop: threading.Event) -> int:
    print("# lowcomm settings. Uncomment a line to change it.")
    print("# A command-line option beats its LOWCOMM_... environment variable, which beats")
    print("# this file. A setting moved above the first [section] applies to every command.")
    current = None
    seen = set()
    everywhere, sections = _sections(build_parser())
    for options in [everywhere, *sections]:
        if options.section != current:
            current = options.section
            print(f"\n[{current}]" if current else "")
        for name, action in options.actions.items():
            if (current, name) in seen:
                continue
            seen.add((current, name))
            default = options.defaults[name]
            print(f"# {action.help}")
            if default is None or default == []:
                example = "[]" if settings.is_list(action) else '""'
                print(f"# {name} = {example}\n")
            else:
                print(f"# {name} = {_toml(default)}\n")
    return 0


def _toml(value: object) -> str:
    if isinstance(value, list):
        return f"[{', '.join(_toml(v) for v in value)}]"
    if isinstance(value, tuple):  # NAME=VALUE options
        return json.dumps("=".join(map(str, value)))
    return json.dumps(value)  # strings, numbers and booleans look the same in TOML


# ---- argument parsing -------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lowcomm",
        description=(__doc__ or "").split("\n\n")[0],
        epilog="Every option can also be set in the environment (LOWCOMM_ and its name) or in "
        "a config file. `lowcomm config show` lists them all.",
        formatter_class=settings.HelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
        help="how much to log",
    )
    parser.add_argument("--config", metavar="FILE", help="config file to read")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    home = settings.home()

    def command(
        group: "argparse._SubParsersAction[argparse.ArgumentParser]",
        name: str,
        run: Command,
        help: str,
        section: str = "",
    ) -> argparse.ArgumentParser:
        p = group.add_parser(name, help=help, formatter_class=settings.HelpFormatter)
        p.set_defaults(run=run, section=section, parser=p)
        return p

    def http_options(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--http-timeout", type=float, default=DEFAULT_HTTP_TIMEOUT, help="seconds per request"
        )

    def max_body(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--max-body-mib",
            type=int,
            default=DEFAULT_MAX_BODY_MIB,
            help="largest task or result accepted, in MiB",
        )

    def room_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--code-file", help=f"file holding the room code, instead of ${CODE_ENV}")
        p.add_argument("--url", help="use this coordinator URL instead of the one in the code")
        max_body(p)
        http_options(p)

    def admin_address(p: argparse.ArgumentParser) -> None:
        p.add_argument("--admin-host", default=LOOPBACK, help="admin address, always loopback")
        p.add_argument(
            "--admin-port",
            type=int,
            default=DEFAULT_ADMIN_PORT,
            help="port of the admin server and dashboard; never expose it",
        )
        p.add_argument(
            "--admin-key-file", help=f"file holding the admin key, instead of ${ADMIN_KEY_ENV}"
        )

    command(commands, "key", run_key, "print a fresh random admin key")

    p = command(commands, "coordinator", run_coordinator, "run the coordinator", "coordinator")
    p.add_argument("--host", default=LOOPBACK, help="address the room server listens on")
    p.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="room server port (expose this one)"
    )
    admin_address(p)
    p.add_argument("--rooms-file", default=str(home / "rooms.json"), help="where rooms are saved")
    p.add_argument(
        "--journal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save tasks and results to disk, so they survive a restart",
    )
    p.add_argument(
        "--journal-dir",
        help="where they are saved, instead of a 'journal' directory next to the rooms file",
    )
    p.add_argument(
        "--journal-compact-mib",
        type=float,
        default=DEFAULT_COMPACT_MIN_BYTES / MIB,
        help="rewrite a journal without its expired tasks once it has grown past this size",
    )
    p.add_argument(
        "--lease-ttl",
        type=float,
        default=CoordinatorConfig.lease_ttl,
        help="seconds without a heartbeat before a node's task goes to another node",
    )
    p.add_argument(
        "--max-attempts",
        type=int,
        default=CoordinatorConfig.max_attempts,
        help="times a task is tried before it is marked failed",
    )
    p.add_argument(
        "--retain-finished",
        type=float,
        default=CoordinatorConfig.retain_finished,
        help="seconds finished tasks and their results are kept for the submitter",
    )
    max_body(p)
    p.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT,
        help="seconds before a silent connection is closed",
    )
    p.add_argument(
        "--tls-self-signed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="serve TLS with a self-signed certificate that room codes pin "
        "(for a VPS or a port forward; not needed behind a tunnel)",
    )
    p.add_argument("--tls-dir", default=str(home / "tls"), help="where that certificate lives")
    p.add_argument("--tls-cert", help="serve TLS with this certificate (PEM), e.g. Let's Encrypt")
    p.add_argument("--tls-key", help="private key (PEM) for --tls-cert")
    view = DashboardConfig()
    p.add_argument(
        "--dashboard-refresh",
        type=float,
        default=view.refresh_seconds,
        help="seconds between dashboard updates",
    )
    p.add_argument(
        "--dashboard-windows",
        type=float,
        nargs="+",
        default=list(view.windows),
        metavar="SECONDS",
        help="time spans the dashboard offers; the middle one is shown first",
    )
    p.add_argument(
        "--dashboard-rows", type=int, default=view.rows, help="tasks listed before 'Show more'"
    )
    p.add_argument(
        "--dashboard-history",
        type=int,
        default=view.history,
        help="waiting tasks, finished tasks and ended attempts shown per room",
    )
    p.add_argument(
        "--dashboard-error-chars",
        type=int,
        default=view.error_chars,
        help="longer error messages are cut to this on the dashboard",
    )

    room = commands.add_parser("room", help="create, list and close rooms").add_subparsers(
        required=True, metavar="ACTION"
    )
    p = command(room, "create", run_room_create, "create a room and print its codes", "room")
    p.add_argument("name")
    p.add_argument(
        "--public-url",
        help="the URL nodes reach the coordinator at; without it, codes work on this machine only",
    )
    admin_address(p)
    http_options(p)
    p = command(room, "list", run_room_list, "list rooms with node and task counts", "room")
    admin_address(p)
    http_options(p)
    p = command(room, "close", run_room_close, "close a room; its codes stop working", "room")
    p.add_argument("room_id")
    admin_address(p)
    http_options(p)

    p = command(commands, "node", run_node, "join a room and run tasks", "node")
    p.add_argument(
        "--workload",
        nargs="+",
        choices=sorted(WORKLOADS),
        help="built-in workloads to run; all of them, unless --handler is given",
    )
    p.add_argument(
        "--handler",
        type=_handler_spec,
        action="append",
        default=[],
        metavar="NAME=MODULE:FUNCTION",
        help="run tasks called NAME with your own function from bytes to bytes (repeatable)",
    )
    p.add_argument(
        "--capability",
        type=parse_requirement,
        action="append",
        default=[],
        metavar="NAME=NUMBER",
        help="something this machine has that tasks can require, or a corrected "
        "measurement (repeatable)",
    )
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    p.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="number format for models",
    )
    p.add_argument(
        "--allow-model",
        action="append",
        metavar="MODEL",
        help="only run these models (repeatable); without it, any Hub model with safetensors",
    )
    p.add_argument(
        "--poll-interval",
        type=float,
        default=AgentConfig.poll_interval,
        help="seconds between asking for work while there is none",
    )
    p.add_argument(
        "--retry-min",
        type=float,
        default=AgentConfig.retry_min,
        help="shortest wait before retrying an unreachable coordinator, in seconds",
    )
    p.add_argument(
        "--retry-max", type=float, default=AgentConfig.retry_max, help="longest such wait"
    )
    p.add_argument(
        "--heartbeats-per-ttl",
        type=int,
        default=AgentConfig.heartbeats_per_ttl,
        help="heartbeats sent in the time one lease lasts",
    )
    room_options(p)

    p = command(
        commands,
        "infer",
        run_infer,
        "run batch inference on a room (needs the owner code)",
        "infer",
    )
    p.add_argument("--model", required=True, help="Hugging Face model id (required)")
    p.add_argument(
        "--prompts", required=True, help="text file (one per line), .jsonl, or - (required)"
    )
    p.add_argument("--output", default="-", help="JSONL output file, or - for stdout")
    p.add_argument("--chunk-size", type=int, default=8, help="prompts per task")
    p.add_argument("--max-new-tokens", type=int, default=64, help="tokens generated per prompt")
    p.add_argument("--temperature", type=float, default=0.0, help="randomness; 0 is greedy")
    p.add_argument("--seed", type=int, default=0, help="seed for sampling")
    p.add_argument(
        "--require",
        type=parse_requirement,
        action="append",
        default=[],
        metavar="NAME=MIN",
        help="node capability minimum, e.g. gpu_vram_bytes=15e9 (repeatable)",
    )
    p.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_RESULT_POLL,
        help="seconds between checks for finished tasks",
    )
    p.add_argument("--timeout", type=float, help="give up on the job after this many seconds")
    p.add_argument(
        "--task-timeout",
        type=float,
        help="seconds one attempt at a task may take before it is retried elsewhere",
    )
    room_options(p)

    config = commands.add_parser("config", help="show settings, or write a config file")
    actions = config.add_subparsers(required=True, metavar="ACTION")
    command(actions, "show", run_config_show, "every setting, and where its value comes from")
    command(actions, "template", run_config_template, "print a config file to start from")
    return parser


def _leaves(parser: argparse.ArgumentParser) -> Iterator[argparse.ArgumentParser]:
    groups = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not groups:
        yield parser
    for group in groups:
        for child in group.choices.values():
            yield from _leaves(child)


def _sections(
    parser: argparse.ArgumentParser,
) -> tuple[settings.Options, list[settings.Options]]:
    """The options before the command, then those of each command that has any."""
    commands = [(p, p.get_default("section")) for p in _leaves(parser)]
    return settings.Options(parser, ""), [settings.Options(p, name) for p, name in commands if name]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line, then fill in the rest from the environment, the
    config file and the defaults."""
    parser = build_parser()
    everywhere, sections = _sections(parser)
    args = parser.parse_args(argv)
    known: dict[str, set[str]] = {"": set(everywhere.actions)}
    for options in sections:
        known.setdefault(options.section, set()).update(options.actions)
    try:
        config = settings.ConfigFile(args.config)
        config.check(known)
        everywhere.resolve(args, config)
        for options in sections:
            if options.parser is args.parser:
                options.resolve(args, config)
                if missing := options.missing(args):
                    flags = ", ".join("--" + name.replace("_", "-") for name in missing)
                    args.parser.error(f"the following arguments are required: {flags}")
    except settings.SettingError as e:
        raise SystemExit(f"lowcomm: {e}") from None
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    command: Command = args.run
    return command(args, stop)


if __name__ == "__main__":
    sys.exit(main())
