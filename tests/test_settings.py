import tomllib
from pathlib import Path

import pytest

from lowcomm import cli, settings


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "config.toml"
    path.write_text("")
    monkeypatch.setenv(settings.CONFIG_ENV, str(path))
    return path


def test_each_source_beats_the_next(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.parse_args(["coordinator"]).lease_ttl == 30.0
    config.write_text("lease_ttl = 40")
    assert cli.parse_args(["coordinator"]).lease_ttl == 40.0
    config.write_text("lease_ttl = 40\n[coordinator]\nlease_ttl = 50")
    assert cli.parse_args(["coordinator"]).lease_ttl == 50.0
    monkeypatch.setenv("LOWCOMM_LEASE_TTL", "60")
    assert cli.parse_args(["coordinator"]).lease_ttl == 60.0
    assert cli.parse_args(["coordinator", "--lease-ttl", "70"]).lease_ttl == 70.0


def test_a_flag_equal_to_the_default_still_wins(config: Path) -> None:
    config.write_text("lease_ttl = 40")
    assert cli.parse_args(["coordinator", "--lease-ttl", "30"]).lease_ttl == 30.0


def test_sections_keep_commands_apart(config: Path) -> None:
    config.write_text("[node]\npoll-interval = 3\n[infer]\nmodel = 'm'\nprompts = 'p.txt'")
    assert cli.parse_args(["node"]).poll_interval == 3.0
    args = cli.parse_args(["infer"])  # its required options come from the file
    assert (args.poll_interval, args.model, args.prompts) == (2.0, "m", "p.txt")


def test_required_options_are_still_required(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(["infer", "--model", "m"])
    assert "--prompts" in capsys.readouterr().err


def test_switches_and_lists(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config.write_text(
        "[coordinator]\njournal = false\ndashboard_windows = [60, 120]\n"
        "[node]\nallow_model = ['a/b', 'c/d']\ncapability = ['ssd=1']"
    )
    args = cli.parse_args(["coordinator"])
    assert (args.journal, args.dashboard_windows) == (False, [60.0, 120.0])
    assert cli.parse_args(["coordinator", "--journal"]).journal is True
    node = cli.parse_args(["node"])
    assert (node.allow_model, node.capability) == (["a/b", "c/d"], [("ssd", 1.0)])
    # A flag replaces the list. Adding to it would quietly widen an allow-list.
    assert cli.parse_args(["node", "--allow-model", "x/y"]).allow_model == ["x/y"]

    monkeypatch.setenv("LOWCOMM_JOURNAL", "yes")
    monkeypatch.setenv("LOWCOMM_ALLOW_MODEL", "e/f, g/h")
    assert cli.parse_args(["coordinator"]).journal is True
    assert cli.parse_args(["node"]).allow_model == ["e/f", "g/h"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("lease_tll = 5", "unknown setting 'lease_tll'"),
        ("[node]\nlease_ttl = 5", r"unknown setting 'lease_ttl' in \[node\]"),
        ("[nodes]\ndevice = 'cpu'", r"unknown section \[nodes\]"),
        ("admin_key = 'x'", "admin_key_file"),
        ("[coordinator]\nport = 'many'", "expected a whole number"),
        ("[coordinator]\nport = true", "expected a whole number"),
        ("[coordinator]\njournal = 'maybe'", "expected true or false"),
        ("log_level = 'LOUD'", "expected one of DEBUG"),
        ("port = ", "cannot read config file"),
    ],
)
def test_mistakes_in_the_file_stop_the_command(config: Path, text: str, message: str) -> None:
    config.write_text(text)
    with pytest.raises(SystemExit, match=message):
        cli.parse_args(["coordinator"])


def test_a_mistake_in_the_environment_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOWCOMM_PORT", "many")
    with pytest.raises(SystemExit, match="LOWCOMM_PORT: expected a whole number"):
        cli.parse_args(["coordinator"])


def test_a_named_file_must_exist_and_the_usual_one_need_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.parse_args(["coordinator"]).port == cli.DEFAULT_PORT
    with pytest.raises(SystemExit, match="does not exist"):
        cli.parse_args(["--config", str(tmp_path / "missing.toml"), "coordinator"])


def test_everything_on_disk_moves_with_lowcomm_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(settings.HOME_ENV, str(tmp_path / "elsewhere"))
    args = cli.parse_args(["coordinator"])
    assert Path(args.rooms_file).parent == Path(args.tls_dir).parent == tmp_path / "elsewhere"


def test_show_says_where_each_value_comes_from(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config.write_text("[coordinator]\nlease_ttl = 45")
    monkeypatch.setenv("LOWCOMM_PORT", "9000")
    monkeypatch.setenv("LOWCOMM_LEASE_TLL", "5")
    monkeypatch.setenv(settings.ADMIN_KEY_ENV, "very-secret")
    assert cli.main(["config", "show"]) == 0
    out = capsys.readouterr().out
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert lines["port"].split(maxsplit=1)[1] == "9000  <- LOWCOMM_PORT"
    assert "45.0" in lines["lease_ttl"] and str(config) in lines["lease_ttl"]
    assert "LOWCOMM_LEASE_TLL is set, but no option reads it" in out
    assert "very-secret" not in out


def test_the_template_is_a_config_file_that_changes_nothing(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["config", "template"]) == 0
    template = capsys.readouterr().out
    assert tomllib.loads(template).keys() == {"coordinator", "room", "node", "infer"}
    before = vars(cli.parse_args(["coordinator"]))
    # Uncomment every setting that has a value: the defaults must read back as they were.
    lines = [
        line.removeprefix("# ") if " = " in line and not line.endswith(('""', "[]")) else line
        for line in template.splitlines()
    ]
    config.write_text("\n".join(lines))
    after = vars(cli.parse_args(["coordinator"]))
    ignored = {"parser", "run"}
    assert {k: v for k, v in after.items() if k not in ignored} == {
        k: v for k, v in before.items() if k not in ignored
    }


DEPLOY = Path(__file__).parents[1] / "examples" / "deploy"


@pytest.mark.parametrize(
    ("name", "command"), [("server", "coordinator"), ("laptop", "coordinator"), ("node", "node")]
)
def test_the_example_config_files_are_valid(
    name: str, command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(settings.CONFIG_ENV, str(DEPLOY / f"{name}.toml"))
    args = cli.parse_args([command])
    if name == "server":
        assert (args.port, args.tls_self_signed) == (8443, True)
        room = cli.parse_args(["room", "create", "pool"])
        assert room.public_url == "https://203.0.113.7:8443"
    elif name == "node":
        assert len(args.allow_model) == 2
