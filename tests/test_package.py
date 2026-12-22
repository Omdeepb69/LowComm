import tomllib
from pathlib import Path

import lowcomm


def test_version_comes_from_installed_metadata() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert lowcomm.__version__ == pyproject["project"]["version"]
