import pytest


@pytest.fixture(autouse=True)
def _with_colors(monkeypatch):
    """
    Colors as in a normal terminal, also if whoever runs the tests has turned them off. Without them, rich draws a
    pulsing bar with gaps. Tests of that turn them off themselves.
    """
    monkeypatch.delenv('NO_COLOR', raising=False)
