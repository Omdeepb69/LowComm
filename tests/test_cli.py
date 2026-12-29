import argparse
import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

import lowcomm
from lowcomm import cli, settings
from lowcomm.connector.coordinator import Coordinator, CoordinatorConfig
from lowcomm.connector.http import HttpAdminClient, admin_server
from lowcomm.connector.rooms import RoomCode, RoomRegistry
from lowcomm.connector.tls import ensure_self_signed, server_context
from lowcomm.workloads.hf import HFGenerator
from lowcomm.workloads.inference import InferenceRequest
from tests.connector.conftest import ServedRoom, client, serve_room, wait_until

ADMIN_KEY = "admin-secret"


@pytest.fixture
def served(tmp_path: Path) -> Iterator[ServedRoom]:
    with serve_room(tmp_path / "rooms.json", CoordinatorConfig(lease_ttl=5, max_attempts=2)) as s:
        yield s


@pytest.fixture(scope="module")
def cert_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tls")


def parse(*argv: str) -> argparse.Namespace:
    return cli.parse_args(list(argv))


def code_file(tmp_path: Path, url: str, key: str) -> str:
    path = tmp_path / f"code-{key[:6]}"
    path.write_text(RoomCode(url, key).encode())
    return str(path)


class RunningNode:
    """``lowcomm node`` on a thread, stopped on exit."""

    def __init__(self, *argv: str) -> None:
        self.stop = threading.Event()
        self.exit_code: int | None = None
        self._args = parse("node", "--device", "cpu", "--poll-interval", "0.05", *argv)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        self.exit_code = cli.run_node(self._args, self.stop)

    def __enter__(self) -> "RunningNode":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self._thread.join(timeout=10)
        assert not self._thread.is_alive()


def test_key_command_prints_a_strong_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["key"]) == 0
    assert len(capsys.readouterr().out.strip()) >= 43  # 32 random bytes, base64url


def test_coordinator_refuses_to_run_without_an_admin_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(settings.ADMIN_KEY_ENV, raising=False)
    with pytest.raises(SystemExit, match=settings.ADMIN_KEY_ENV):
        cli.run_coordinator(parse("coordinator", "--port", "0"), threading.Event())


def test_room_commands_need_a_code(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(settings.CODE_ENV, raising=False)
    with pytest.raises(SystemExit, match=settings.CODE_ENV):
        cli._room_code(parse("node"))
    monkeypatch.setenv(settings.CODE_ENV, "lowcomm1:garbage")
    with pytest.raises(SystemExit, match="bad room code"):
        cli._room_code(parse("node"))


def test_code_from_file_and_url_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(settings.CODE_ENV, RoomCode("https://env.example", "env-key").encode())
    path = code_file(tmp_path, "https://old-tunnel.example", "file-key")

    assert cli._room_code(parse("node")) == RoomCode("https://env.example", "env-key")
    from_file = cli._room_code(parse("node", "--code-file", path))
    assert from_file == RoomCode("https://old-tunnel.example", "file-key")
    overridden = cli._room_code(parse("node", "--code-file", path, "--url", "https://new.example"))
    assert overridden == RoomCode("https://new.example", "file-key")


def test_requirements_parse_as_name_and_number() -> None:
    base = ("infer", "--model", "m", "--prompts", "p")
    args = parse(*base, "--require", "gpu_vram_bytes=15e9", "--require", "gpu_count=1")
    assert dict(args.require) == {"gpu_vram_bytes": 15e9, "gpu_count": 1.0}
    for bad in ("novalue", "=3", "x=abc"):
        with pytest.raises(SystemExit):
            parse(*base, "--require", bad)


def test_room_admin_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, ADMIN_KEY)
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    with admin_server(registry, admin_key=ADMIN_KEY, port=0) as server:
        port = server.url.rsplit(":", 1)[1]
        admin = ("--admin-port", port)
        url = "https://pool.example"

        assert cli.main(["room", "create", "friends", "--public-url", url, *admin]) == 0
        codes = [
            RoomCode.decode(w) for w in capsys.readouterr().out.split() if w.startswith("lowcomm1:")
        ]
        owner, join = codes
        assert owner.url == join.url == url
        [room] = registry.rooms()
        assert registry.authenticate(join.key)[0] is registry.coordinator(room.room_id)

        assert cli.main(["room", "list", *admin]) == 0
        assert "friends" in capsys.readouterr().out
        assert cli.main(["room", "close", room.room_id, *admin]) == 0
        assert registry.rooms() == []


def test_room_codes_carry_the_self_signed_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, ADMIN_KEY)
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    pin = "cd" * 32
    with admin_server(registry, admin_key=ADMIN_KEY, port=0, tls_pin=pin) as server:
        port = server.url.rsplit(":", 1)[1]
        url = "https://203.0.113.7:8443"
        assert cli.main(["room", "create", "r", "--public-url", url, "--admin-port", port]) == 0
    words = capsys.readouterr().out.split()
    codes = [RoomCode.decode(w) for w in words if w.startswith("lowcomm1:")]
    assert len(codes) == 2
    assert {c.pin for c in codes} == {pin}

    # A changed address (--url) keeps the pin: it is the same coordinator.
    path = tmp_path / "join-code"
    path.write_text(codes[1].encode())
    moved = cli._room_code(parse("node", "--code-file", str(path), "--url", "https://198.51.100.1"))
    assert moved == RoomCode("https://198.51.100.1", codes[1].key, pin)


def test_coordinator_tls_options_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, ADMIN_KEY)
    for argv in (
        ["--tls-cert", "c.pem"],
        ["--tls-self-signed", "--tls-cert", "c", "--tls-key", "k"],
    ):
        with pytest.raises(SystemExit, match="tls"):
            cli.run_coordinator(parse("coordinator", "--port", "0", *argv), threading.Event())


def test_room_create_refuses_a_plain_http_public_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, ADMIN_KEY)
    with pytest.raises(SystemExit, match="https"):
        cli.main(["room", "create", "r", "--public-url", "http://203.0.113.7:8000"])


def test_node_and_infer_run_a_job_end_to_end(
    served: ServedRoom, tiny_model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = ["the cat", "a dog ran", "the big red mat", "a small cat sat", "the dog"]
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("\n".join(prompts) + "\n\n")
    output = tmp_path / "out.jsonl"
    join = code_file(tmp_path, served.url, served.room.join_key)
    monkeypatch.setenv(settings.CODE_ENV, RoomCode(served.url, served.room.owner_key).encode())

    with RunningNode("--code-file", join, "--allow-model", str(tiny_model_dir)):
        code = cli.run_infer(
            parse("infer", "--model", str(tiny_model_dir), "--prompts", str(prompts_file),
                  "--output", str(output), "--chunk-size", "2", "--max-new-tokens", "4",
                  "--poll-interval", "0.05"),
            threading.Event(),
        )  # fmt: skip

    assert code == 0
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [r["prompt"] for r in records] == prompts
    expected = HFGenerator(torch.device("cpu"), torch.float32, frozenset({str(tiny_model_dir)}))(
        InferenceRequest(str(tiny_model_dir), tuple(prompts), max_new_tokens=4)
    ).completions
    assert [r["completion"] for r in records] == list(expected)
    assert {(r["device"], r["dtype"]) for r in records} == {("cpu", "float32")}


def test_infer_with_a_join_code_is_refused(
    served: ServedRoom, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts_file = tmp_path / "p.txt"
    prompts_file.write_text("hello\n")
    monkeypatch.setenv(settings.CODE_ENV, RoomCode(served.url, served.room.join_key).encode())
    args = parse(
        "infer", "--model", "m", "--prompts", str(prompts_file), "--output", str(tmp_path / "o")
    )
    assert cli.run_infer(args, threading.Event()) == 1


def test_infer_reports_failure_when_tasks_fail(
    served: ServedRoom, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts_file = tmp_path / "p.txt"
    prompts_file.write_text("hello\n")
    join = code_file(tmp_path, served.url, served.room.join_key)
    monkeypatch.setenv(settings.CODE_ENV, RoomCode(served.url, served.room.owner_key).encode())

    with RunningNode("--code-file", join):
        code = cli.run_infer(
            parse("infer", "--model", str(tmp_path / "no-such-model"), "--prompts",
                  str(prompts_file), "--poll-interval", "0.05", "--timeout", "30"),
            threading.Event(),
        )  # fmt: skip
    assert code == 1


def test_node_exits_with_an_error_on_a_wrong_pin(
    tmp_path: Path, cert_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert, key = ensure_self_signed(cert_dir)
    with serve_room(tmp_path / "r.json", CoordinatorConfig(), tls=server_context(cert, key)) as s:
        path = tmp_path / "join-code"
        path.write_text(RoomCode(s.url, s.room.join_key, pin="0" * 64).encode())
        with RunningNode("--code-file", str(path)) as node:
            wait_until(lambda: node.exit_code is not None)
        assert node.exit_code == 2
        assert s.coordinator.stats()["nodes"] == 0


def test_node_exits_with_an_error_when_its_room_is_closed(
    served: ServedRoom, tmp_path: Path
) -> None:
    join = code_file(tmp_path, served.url, served.room.join_key)
    with RunningNode("--code-file", join) as node:
        wait_until(lambda: served.coordinator.stats()["nodes"] == 1)
        served.registry.close(served.room.room_id)
        wait_until(lambda: node.exit_code is not None)
    assert node.exit_code == 2


def test_bad_output_path_fails_before_submitting(
    served: ServedRoom, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts_file = tmp_path / "p.txt"
    prompts_file.write_text("hello\n")
    monkeypatch.setenv(settings.CODE_ENV, RoomCode(served.url, served.room.owner_key).encode())
    args = parse("infer", "--model", "m", "--prompts", str(prompts_file),
                 "--output", str(tmp_path / "missing-dir" / "out.jsonl"))  # fmt: skip
    with pytest.raises(FileNotFoundError):
        cli.run_infer(args, threading.Event())
    assert served.coordinator.stats()["pending"] == 0


def test_prompts_from_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text('{"prompt": "line one\\nline two"}\n{"prompt": "b"}\n')
    assert cli._read_prompts(str(path)) == ["line one\nline two", "b"]


def test_prompt_files_are_utf8_on_every_system(tmp_path: Path) -> None:
    path = tmp_path / "p.txt"
    path.write_bytes("गोवा कसें आसा?\nCafé\n".encode())
    assert cli._read_prompts(str(path)) == ["गोवा कसें आसा?", "Café"]


def test_coordinator_side_does_not_import_torch() -> None:
    # The coordinator may run on a 1 GB VPS; torch alone takes hundreds of MB.
    code = "import sys, lowcomm.cli; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_node_runs_your_own_function(
    served: ServedRoom, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "my_worker.py").write_text("def shout(payload):\n    return payload.upper()\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    join = code_file(tmp_path, served.url, served.room.join_key)
    flags = ("--handler", "shout=my_worker:shout", "--capability", "microphone=1")
    with RunningNode("--code-file", join, *flags):
        result = lowcomm.map_tasks(
            "shout", [b"hi"], api=served.owner(), require={"microphone": 1},
            poll_interval=0.01, timeout=20,
        )  # fmt: skip
        [node] = served.coordinator.nodes()
    assert result == [b"HI"]
    assert node.kinds == ["shout"]  # and not the built-in ones
    assert node.capabilities["microphone"] == 1


@pytest.mark.parametrize("spec", ["no_such_module:f", "json:no_such_function", "json:__doc__"])
def test_a_handler_that_cannot_load_stops_the_node(spec: str) -> None:
    with pytest.raises(SystemExit, match="handler"):
        cli._load_handler(spec)


def test_handler_needs_a_name_module_and_function() -> None:
    for bad in ("primes", "primes=worker", "=worker:f", "primes=:f"):
        with pytest.raises(SystemExit):
            parse("node", "--handler", bad)


def test_admin_key_can_come_from_a_file(tmp_path: Path) -> None:
    path = tmp_path / "admin.key"
    path.write_text("from-a-file\n")
    assert cli._admin_key(parse("coordinator", "--admin-key-file", str(path))) == "from-a-file"
    path.write_text("\n")
    with pytest.raises(SystemExit, match="empty"):
        cli._admin_key(parse("coordinator", "--admin-key-file", str(path)))


def test_the_admin_server_stays_on_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, ADMIN_KEY)
    with pytest.raises(SystemExit, match="only listens on loopback"):
        cli.run_coordinator(parse("coordinator", "--admin-host", "0.0.0.0"), threading.Event())


@pytest.mark.parametrize("room_url", ["http://127.0.0.1:9123", "http://0.0.0.0:9123", None])
def test_room_create_without_a_public_url(
    room_url: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Uses the coordinator's own address if that works on this machine, and
    otherwise asks, before creating anything."""
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, ADMIN_KEY)
    registry = RoomRegistry(tmp_path / "rooms.json", lambda _: Coordinator(CoordinatorConfig()))
    with admin_server(registry, admin_key=ADMIN_KEY, port=0, room_url=room_url) as server:
        argv = ["room", "create", "r", "--admin-port", server.url.rsplit(":", 1)[1]]
        if room_url != "http://127.0.0.1:9123":
            with pytest.raises(SystemExit, match="--public-url is needed"):
                cli.main(argv)
            assert registry.rooms() == []
            return
        assert cli.main(argv) == 0
    out = capsys.readouterr().out
    codes = [RoomCode.decode(w) for w in out.split() if w.startswith("lowcomm1:")]
    assert [c.url for c in codes] == [room_url, room_url]
    assert "only work on this machine" in out


def test_coordinator_uses_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The whole command, configured by file only, on ports the system picks."""
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, ADMIN_KEY)
    config = tmp_path / "c.toml"
    config.write_text(
        "[coordinator]\nport = 0\nadmin_port = 0\nlease_ttl = 12\n"
        "dashboard_refresh = 5\ndashboard_windows = [60, 7200]\ndashboard_rows = 7\n"
    )
    stop = threading.Event()
    args = parse("--config", str(config), "coordinator")
    with caplog.at_level("INFO", logger="lowcomm"):
        thread = threading.Thread(target=cli.run_coordinator, args=(args, stop))
        thread.start()
        try:
            wait_until(lambda: "dashboard: " in caplog.text)
            url = caplog.text.split("dashboard: ")[1].split("/ (")[0]
            admin = HttpAdminClient(url, key=ADMIN_KEY, timeout=5)
            room = admin.create_room("r")
            meta, _ = admin._call("overview", {})
            assert meta["dashboard"] == {
                "refresh_seconds": 5.0, "windows": [60.0, 7200.0], "rows": 7,
            }  # fmt: skip
            room_url = admin.room_url()
            assert room_url is not None and room_url != url
            joiner = client(room_url, room.join_key)
            assert joiner.register({}, ["x"]).lease_ttl == 12
        finally:
            stop.set()
            thread.join(timeout=10)
    assert (tmp_path / "lowcomm-home" / "journal").is_dir()
