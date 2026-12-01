import lowcomm


def test_version_comes_from_installed_metadata() -> None:
    assert lowcomm.__version__ == "0.1.0"
