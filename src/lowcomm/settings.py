"""Where a setting's value comes from.

Every option of every command can be given in four places. The first one that
has it wins:

1. the command line:            ``--lease-ttl 60``
2. the environment:             ``LOWCOMM_LEASE_TTL=60``
3. the config file:             ``lease_ttl = 60``
4. the default in the code

The config file is TOML, at ``~/.lowcomm/config.toml`` unless LOWCOMM_CONFIG or
``--config`` names another. Its top level applies to every command that has the
option; a ``[coordinator]``, ``[room]``, ``[node]`` or ``[infer]`` table applies
to that command and beats the top level. An unknown name is an error, because a
misspelt setting that is silently ignored is worse than one that stops you.

Secrets are not settings: a key or room code comes from its own environment
variable or a file, so that a config file can be shared and committed.
"""

import argparse
import os
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

ENV_PREFIX = "LOWCOMM_"
HOME_ENV = "LOWCOMM_HOME"
CONFIG_ENV = "LOWCOMM_CONFIG"
ADMIN_KEY_ENV = "LOWCOMM_ADMIN_KEY"
CODE_ENV = "LOWCOMM_CODE"
NOT_OPTIONS = frozenset({HOME_ENV, CONFIG_ENV, ADMIN_KEY_ENV, CODE_ENV})

TRUE = frozenset({"1", "true", "yes", "on"})
FALSE = frozenset({"0", "false", "no", "off"})


class SettingError(ValueError):
    """A setting outside the command line is wrong. Names where it came from."""


@dataclass(frozen=True)
class Found:
    value: object
    origin: str
    """Where the value came from, in words for the user."""


def home() -> Path:
    """The directory for everything lowcomm keeps on disk."""
    return Path(os.environ.get(HOME_ENV) or Path.home() / ".lowcomm").expanduser()


def env_name(option: str) -> str:
    return ENV_PREFIX + option.upper()


class ConfigFile:
    """The parsed config file. A missing file is an empty one, unless it was named."""

    def __init__(self, path: str | None = None) -> None:
        named = path or os.environ.get(CONFIG_ENV)
        self.path = Path(named).expanduser() if named else home() / "config.toml"
        self._tables: dict[str, dict[str, object]] = {"": {}}
        try:
            data = tomllib.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if named:
                raise SettingError(f"config file {self.path} does not exist") from None
            return
        except (OSError, ValueError) as e:
            raise SettingError(f"cannot read config file {self.path}: {e}") from None
        for name, value in data.items():
            if isinstance(value, dict):
                self._tables[name] = {_option(k): v for k, v in value.items()}
            else:
                self._tables[""][_option(name)] = value

    def get(self, section: str, option: str) -> Found | None:
        for table in dict.fromkeys((section, "")):
            values = self._tables.get(table, {})
            if option in values:
                where = f"[{table}] {option}" if table else option
                return Found(values[option], f"{self.path}: {where}")
        return None

    def check(self, known: Mapping[str, Iterable[str]]) -> None:
        """Raise unless every name is an option. ``known`` maps section to options;
        the section "" holds the options that go only at the top level."""
        anywhere = {option for options in known.values() for option in options}
        for section, values in self._tables.items():
            if section and section not in known:
                sections = ", ".join(f"[{s}]" for s in known if s)
                raise SettingError(f"{self.path}: unknown section [{section}]; use {sections}")
            allowed = set(known[section]) if section else anywhere
            for option in values:
                if option in allowed:
                    continue
                place = f"[{section}]" if section else "the top level"
                hint = ""
                if option in ("admin_key", "code"):
                    hint = (
                        f"; secrets don't go in the config file, use {option}_file "
                        f"or the {env_name(option)} environment variable"
                    )
                raise SettingError(f"{self.path}: unknown setting {option!r} in {place}{hint}")


def _option(name: str) -> str:
    return name.replace("-", "_")


def lookup(config: ConfigFile, section: str, option: str) -> Found | None:
    """The value from the environment or the config file, still unconverted."""
    text = os.environ.get(env_name(option))
    if text:
        return Found(text, env_name(option))
    return config.get(section, option)


def number(config: ConfigFile, section: str, option: str, default: float) -> float:
    """A numeric setting, for code that has no command line."""
    found = lookup(config, section, option)
    if found is None:
        return default
    try:
        if isinstance(found.value, bool):
            raise ValueError
        return float(str(found.value))
    except ValueError:
        raise SettingError(f"{found.origin}: expected a number, got {found.value!r}") from None


def text(config: ConfigFile, section: str, option: str) -> str | None:
    found = lookup(config, section, option)
    return None if found is None else str(found.value)


# ---- argparse ----------------------------------------------------------------


@dataclass(frozen=True)
class _Default:
    """Marks an option the command line didn't give. Prints as the real default,
    so ``--help`` stays right."""

    value: object

    def __str__(self) -> str:
        return str(self.value)


class HelpFormatter(argparse.HelpFormatter):
    """Shows each option's default."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        default = action.default.value if isinstance(action.default, _Default) else None
        if action.help is None or default is None or isinstance(default, bool | list):
            return action.help
        return f"{action.help} (default: %(default)s)"


class Options:
    """The options of one parser, resolved against the environment and config file."""

    def __init__(self, parser: argparse.ArgumentParser, section: str) -> None:
        self.parser = parser
        self.section = section
        self.actions: dict[str, argparse.Action] = {}
        self.defaults: dict[str, object] = {}
        self.required: set[str] = set()
        for action in parser._actions:
            if (
                not action.option_strings
                or action.default is argparse.SUPPRESS
                or action.dest == "config"
            ):
                continue  # a positional argument, --help, or the config file's own path
            self.actions[action.dest] = action
            self.defaults[action.dest] = action.default
            if action.required:
                self.required.add(action.dest)
                action.required = False  # checked in resolve(), after looking everywhere
            # argparse copies an append option's default, so that one stays None.
            action.default = None if _is_append(action) else _Default(action.default)

    def resolve(self, args: argparse.Namespace, config: ConfigFile) -> dict[str, str]:
        """Fill in what the command line left out. Returns each option's origin."""
        origins = {}
        for name, action in self.actions.items():
            value = getattr(args, name, None)
            if not (value is None or isinstance(value, _Default)):
                origins[name] = "command line"
                continue
            found = lookup(config, self.section, name)
            if found is None:
                setattr(args, name, self.defaults[name])
                origins[name] = "default"
            else:
                setattr(args, name, _convert(action, found))
                origins[name] = found.origin
        return origins

    def missing(self, args: argparse.Namespace) -> list[str]:
        return [n for n in self.actions if n in self.required and getattr(args, n) is None]


def _is_append(action: argparse.Action) -> bool:
    return isinstance(action, argparse._AppendAction)


def is_list(action: argparse.Action) -> bool:
    return _is_append(action) or action.nargs in ("+", "*")


def _convert(action: argparse.Action, found: Found) -> object:
    try:
        if action.nargs == 0:
            return _boolean(found.value)
        if is_list(action):
            raw = found.value
            items = raw.split(",") if isinstance(raw, str) else raw
            return [_scalar(action, i) for i in (items if isinstance(items, list) else [items])]
        return _scalar(action, found.value)
    except (ValueError, argparse.ArgumentTypeError) as e:
        detail = str(e) if isinstance(e, argparse.ArgumentTypeError) else _expected(action)
        raise SettingError(f"{found.origin}: {detail}, got {found.value!r}") from None


def _boolean(value: object) -> bool:
    word = str(value).strip().lower()
    if word in TRUE | FALSE:
        return word in TRUE
    raise ValueError


def _scalar(action: argparse.Action, value: object) -> object:
    if isinstance(value, bool | list | dict):
        raise ValueError
    text = str(value).strip()
    converted = action.type(text) if callable(action.type) else text
    if action.choices is not None and converted not in action.choices:
        raise ValueError
    return converted


def _expected(action: argparse.Action) -> str:
    if action.nargs == 0:
        return "expected true or false"
    if action.choices is not None:
        return f"expected one of {', '.join(map(str, action.choices))}"
    if action.type is int:
        return "expected a whole number"
    return "expected a number" if action.type is float else "expected a single value"


def unknown_env(known: Iterable[str]) -> Iterator[str]:
    """LOWCOMM_ variables that no option reads, most likely misspelt."""
    names = NOT_OPTIONS | {env_name(option) for option in known}
    return (n for n in sorted(os.environ) if n.startswith(ENV_PREFIX) and n not in names)
