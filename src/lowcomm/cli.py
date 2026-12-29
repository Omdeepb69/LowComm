"""lowcomm: join GPU machines into one pool and run work on it.

    lowcomm key                          print a fresh random admin key
    lowcomm coordinator                  run the coordinator (room + admin servers)
    lowcomm room create NAME --public-url URL
    lowcomm room list | lowcomm room close ROOM_ID
    lowcomm node                         join a room and run tasks
    lowcomm infer --model M --prompts FILE

Secrets never go on the command line, where every user on the machine can see
them (``ps``). The admin key comes from LOWCOMM_ADMIN_KEY. A room code comes
from LOWCOMM_CODE, or from a file passed with --code-file.
"""

import argparse
import dataclasses
import json
import logging
import os
import secrets
import signal
import ssl
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from lowcomm.connector.agent import AgentConfig, Handler, NodeAgent
from lowcomm.connector.batch import JobFailed, cancel_all, gather, submit_all
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig
from lowcomm.connector.errors import ConnectorError, Unauthorized
from lowcomm.connector.http import (
    HttpAdminClient,
    HttpCoordinatorClient,
    admin_server,
    is_loopback,
    room_server,
    validate_url,
)
from lowcomm.connector.journal import Journal, JournalCorrupt, JournalLocked
from lowcomm.connector.rooms import RoomCode, RoomRegistry
from lowcomm.connector.tls import (
    PinMismatch,
    cert_fingerprint,
    ensure_self_signed,
    server_context,
)
from lowcomm.workloads.inference import KIND, InferenceResult, make_requests

if TYPE_CHECKING:
    # torch is imported only by commands that run work, so the coordinator
    # stays small (it may run on a 1 GB VPS).
    import torch

log = logging.getLogger("lowcomm")

ADMIN_KEY_ENV = "LOWCOMM_ADMIN_KEY"
CODE_ENV = "LOWCOMM_CODE"
MIB = 1 << 20
DEFAULT_MAX_BODY_MIB = 512  # fits a 125M-parameter fp32 pseudo-gradient (~500 MB)
# Uncommon ports, so lowcomm doesn't collide with dev servers on 8000/8001.
DEFAULT_PORT = 8470
DEFAULT_ADMIN_PORT = 8471
DEFAULT_ROOMS_FILE = Path.home() / ".lowcomm" / "rooms.json"
DEFAULT_TLS_DIR = Path.home() / ".lowcomm" / "tls"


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


def _admin_key() -> str:
    key = os.environ.get(ADMIN_KEY_ENV, "")
    if not key:
        raise SystemExit(f"{ADMIN_KEY_ENV} is not set. Generate one with `lowcomm key`.")
    return key


def _room_code(args: argparse.Namespace) -> RoomCode:
    text = Path(args.code_file).read_text() if args.code_file else os.environ.get(CODE_ENV, "")
    if not text.strip():
        raise SystemExit(f"no room code: set {CODE_ENV} or pass --code-file")
    try:
        code = RoomCode.decode(text)
    except ValueError as e:
        raise SystemExit(f"bad room code: {e}") from None
    # A tunnel's or a home connection's address can change; the room and key don't.
    return dataclasses.replace(code, url=args.url) if args.url else code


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
        f"http://127.0.0.1:{args.admin_port}", key=_admin_key(), timeout=args.http_timeout
    )


# ---- commands ---------------------------------------------------------------


def run_key(args: argparse.Namespace, stop: threading.Event) -> int:
    print(secrets.token_urlsafe(32))
    return 0


def _tls(args: argparse.Namespace) -> tuple[ssl.SSLContext | None, str | None]:
    """The room server's TLS context and, for a self-signed certificate, its pin."""
    if args.tls_self_signed:
        cert, key = ensure_self_signed(Path(args.tls_dir))
        pin = cert_fingerprint(cert)
        log.info("self-signed TLS certificate %s, fingerprint %s", cert, pin)
        return server_context(cert, key), pin
    if args.tls_cert:
        log.info("TLS certificate %s", args.tls_cert)
        return server_context(Path(args.tls_cert), Path(args.tls_key)), None
    return None, None


def run_coordinator(args: argparse.Namespace, stop: threading.Event) -> int:
    admin_key = _admin_key()
    if bool(args.tls_cert) != bool(args.tls_key):
        raise SystemExit("--tls-cert and --tls-key go together")
    if args.tls_cert and args.tls_self_signed:
        raise SystemExit("use either --tls-self-signed or --tls-cert/--tls-key")
    config = CoordinatorConfig(
        lease_ttl=args.lease_ttl,
        max_attempts=args.max_attempts,
        retain_finished=args.retain_finished,
    )
    rooms_file = Path(args.rooms_file)
    journal_dir = Path(args.journal_dir) if args.journal_dir else rooms_file.parent / "journal"
    journal_broken = threading.Event()

    def on_journal_failure() -> None:
        # Exit rather than run on without durability. A restart recovers.
        journal_broken.set()
        stop.set()

    def make_coordinator(room_id: str) -> Coordinator:
        if args.no_journal:
            return Coordinator(config)
        path = journal_dir / f"{room_id}.journal"
        return Coordinator(config, journal=Journal(path, on_failure=on_journal_failure))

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
            registry, host=args.host, port=args.port, max_body_bytes=max_body, tls=tls
        ) as rooms,
        admin_server(registry, admin_key=admin_key, port=args.admin_port, tls_pin=pin) as admin,
    ):
        log.info("rooms served on %s; admin on %s (loopback only)", rooms.url, admin.url)
        log.info("dashboard: %s/ (asks for the admin key)", admin.url)
        loaded = registry.rooms()
        log.info("%d room(s) loaded from %s", len(loaded), args.rooms_file)
        if args.no_journal:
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
    try:
        validate_url(args.public_url)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    admin = _admin_client(args)
    pin = admin.tls_pin()
    room = admin.create_room(args.name)
    print(f"room {room.name!r} created (id {room.room_id})\n")
    if pin:
        print(f"codes pin the coordinator's self-signed certificate ({pin[:16]}...)\n")
    print("OWNER code (keep private; submits work and reads results):")
    print(f"  {RoomCode(args.public_url, room.owner_key, pin).encode()}\n")
    print("JOIN code (give to people adding machines; can only run tasks):")
    print(f"  {RoomCode(args.public_url, room.join_key, pin).encode()}\n")
    print(f"Use a code via the {CODE_ENV} environment variable or --code-file.")
    return 0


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


def _device(name: str) -> "torch.device":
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


def run_node(args: argparse.Namespace, stop: threading.Event) -> int:
    import torch

    from lowcomm.connector.probe import probe_capabilities

    api = _room_client(args)
    device = _device(args.device)
    if args.dtype == "auto":
        from lowcomm.workloads.hf import default_dtype

        dtype = default_dtype(device)
    else:
        dtype = getattr(torch, args.dtype)
    allowed = frozenset(args.allow_model) if args.allow_model else None
    handlers = {name: WORKLOADS[name](device, dtype, allowed) for name in args.workload}
    capabilities = probe_capabilities(device)
    log.info(
        "node on %s (%s), workloads %s, capabilities %s", device, dtype, args.workload, capabilities
    )
    config = AgentConfig(
        poll_interval=args.poll_interval, retry_min=args.retry_min, retry_max=args.retry_max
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
    text = sys.stdin.read() if path == "-" else Path(path).read_text()
    lines = [line for line in text.splitlines() if line.strip()]
    if not path.endswith(".jsonl"):
        return lines
    prompts = [json.loads(line).get("prompt") for line in lines]
    if not all(isinstance(p, str) for p in prompts):
        raise SystemExit(f"every line of {path} needs a string 'prompt' field")
    return prompts


def _requirement(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    try:
        if not (sep and name):
            raise ValueError
        return name, float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected NAME=NUMBER, got {text!r}") from None


def run_infer(args: argparse.Namespace, stop: threading.Event) -> int:
    prompts = _read_prompts(args.prompts)
    if not prompts:
        raise SystemExit("no prompts given")
    api = _room_client(args)
    # Fail before spending GPU time, not after: a bad path would lose the results.
    out = sys.stdout if args.output == "-" else open(args.output, "w")  # noqa: SIM115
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


# ---- argument parsing -------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lowcomm", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    def http_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--http-timeout", type=float, default=30.0, help="seconds per request")

    def room_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--code-file", help=f"file holding the room code (default: ${CODE_ENV})")
        p.add_argument("--url", help="override the coordinator URL inside the code")
        p.add_argument("--max-body-mib", type=int, default=DEFAULT_MAX_BODY_MIB)
        http_options(p)

    def admin_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--admin-port", type=int, default=DEFAULT_ADMIN_PORT)
        http_options(p)

    p = commands.add_parser("key", help="print a fresh random admin key")
    p.set_defaults(run=run_key)

    p = commands.add_parser("coordinator", help="run the coordinator")
    p.add_argument("--host", default="127.0.0.1", help="room server address")
    p.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="room server port (expose this one)"
    )
    p.add_argument(
        "--admin-port", type=int, default=DEFAULT_ADMIN_PORT, help="admin port (loopback only)"
    )
    p.add_argument("--rooms-file", default=str(DEFAULT_ROOMS_FILE))
    p.add_argument(
        "--journal-dir",
        help="where tasks and results are saved, so they survive a restart "
        "(default: a 'journal' directory next to the rooms file)",
    )
    p.add_argument(
        "--no-journal",
        action="store_true",
        help="keep tasks in memory only; a restart loses them",
    )
    p.add_argument("--lease-ttl", type=float, default=CoordinatorConfig.lease_ttl)
    p.add_argument("--max-attempts", type=int, default=CoordinatorConfig.max_attempts)
    p.add_argument(
        "--retain-finished",
        type=float,
        default=CoordinatorConfig.retain_finished,
        help="seconds finished tasks and their results are kept for the submitter",
    )
    p.add_argument("--max-body-mib", type=int, default=DEFAULT_MAX_BODY_MIB)
    p.add_argument(
        "--tls-self-signed",
        action="store_true",
        help="serve TLS with a self-signed certificate that room codes pin "
        "(for a VPS or a port forward; not needed behind a tunnel)",
    )
    p.add_argument("--tls-dir", default=str(DEFAULT_TLS_DIR), help="where that certificate lives")
    p.add_argument("--tls-cert", help="serve TLS with this certificate (PEM), e.g. Let's Encrypt")
    p.add_argument("--tls-key", help="private key (PEM) for --tls-cert")
    p.set_defaults(run=run_coordinator)

    room = commands.add_parser("room", help="create, list and close rooms").add_subparsers(
        required=True, metavar="ACTION"
    )
    p = room.add_parser("create", help="create a room and print its codes")
    p.add_argument("name")
    p.add_argument(
        "--public-url", required=True, help="the URL nodes will reach the coordinator at"
    )
    admin_options(p)
    p.set_defaults(run=run_room_create)
    p = room.add_parser("list", help="list rooms with node and task counts")
    admin_options(p)
    p.set_defaults(run=run_room_list)
    p = room.add_parser("close", help="close a room; its codes stop working")
    p.add_argument("room_id")
    admin_options(p)
    p.set_defaults(run=run_room_close)

    p = commands.add_parser("node", help="join a room and run tasks")
    p.add_argument("--workload", nargs="+", choices=sorted(WORKLOADS), default=sorted(WORKLOADS))
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    p.add_argument(
        "--allow-model",
        action="append",
        metavar="MODEL",
        help="only run these models (repeatable); default: any Hub model, safetensors only",
    )
    p.add_argument("--poll-interval", type=float, default=AgentConfig.poll_interval)
    p.add_argument("--retry-min", type=float, default=AgentConfig.retry_min)
    p.add_argument("--retry-max", type=float, default=AgentConfig.retry_max)
    room_options(p)
    p.set_defaults(run=run_node)

    p = commands.add_parser("infer", help="run batch inference on a room (needs the owner code)")
    p.add_argument("--model", required=True, help="Hugging Face model id")
    p.add_argument("--prompts", required=True, help="text file (one per line), .jsonl, or -")
    p.add_argument("--output", default="-", help="JSONL output file, or - for stdout")
    p.add_argument("--chunk-size", type=int, default=8, help="prompts per task")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--require",
        type=_requirement,
        action="append",
        default=[],
        metavar="NAME=MIN",
        help="node capability minimum, e.g. gpu_vram_bytes=15e9 (repeatable)",
    )
    p.add_argument("--poll-interval", type=float, default=2.0)
    p.add_argument(
        "--timeout", type=float, default=None, help="give up on the job after this many seconds"
    )
    p.add_argument(
        "--task-timeout",
        type=float,
        default=None,
        help="seconds one attempt at a task may take before it is retried elsewhere",
    )
    room_options(p)
    p.set_defaults(run=run_infer)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
