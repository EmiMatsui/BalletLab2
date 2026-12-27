import pytest
from pydantic import ValidationError

from app.config import BIND_HOST, Settings


def test_defaults_are_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BALLETLAB_BACKEND_PORT", raising=False)

    assert BIND_HOST == "127.0.0.1"
    assert Settings(_env_file=None).backend_port == 8010


def test_port_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BALLETLAB_BACKEND_PORT", "8123")

    assert Settings(_env_file=None).backend_port == 8123


@pytest.mark.parametrize("port", ["80", "70000", "abc"])
def test_invalid_port_is_rejected(monkeypatch: pytest.MonkeyPatch, port: str) -> None:
    monkeypatch.setenv("BALLETLAB_BACKEND_PORT", port)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
