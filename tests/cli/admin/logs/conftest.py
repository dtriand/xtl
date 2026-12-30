"""
Logs of made-up commands, and what the tests of all commands for logs need.
"""

from datetime import datetime, timedelta, timezone

import pytest
from rich.text import Text

from tests.cli.helpers import invoke
from xtl.cli.admin import app
from xtl.shared.cli import Caller
from xtl.shared.cli.log_files import LogFile
from xtl.shared.cli.logging import CommandLog


STARTED = datetime(2026, 1, 31, 15, 45, tzinfo=timezone(timedelta(hours=1)))

TIME = '2026-01-31 15:45:'
INFO = f'{TIME}00,123 INFO     [AsyncPool#Xa3f9] b'
WARNING = f'{TIME}01,123 WARNING  [AsyncPool#Xa3f9.Fit|1.2] c'
ERROR = f'{TIME}02,123 ERROR    [AsyncPool#Xa3f9.Fit|1] d'
MESSAGES = f'a\n{INFO}\n{WARNING}\n{ERROR}\nTraceback (most recent call last):\nValueError: d\nWarning: e\n'


@pytest.fixture(autouse=True)
def state_dir(locs, monkeypatch):
    """An empty state directory, and no config file."""
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(locs.root / 'state'))
    return locs.root / 'state'


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')


def write(words: str, minute: int = 0, text: str = '', exit_code: int = 0) -> LogFile:
    """The log of a command, with the time it started."""
    program, *args = words.split()
    with CommandLog(Caller(program, tuple(args[:1])), args, STARTED + timedelta(minutes=minute)) as log:
        log.write(text)
        log.exit_code = exit_code
    return LogFile(log.path)


def show(*args) -> str:
    run = invoke(app, 'logs', 'show', *args)
    assert run.exit_code == 0, run.output
    return run.output


def styles(text: Text) -> dict[str, str]:
    """The parts of a line that have a style."""
    found = {text.plain[span.start : span.end]: str(span.style) for span in text.spans}
    return {**found, **({text.plain: str(text.style)} if text.style else {})}


@pytest.fixture
def logs() -> list[LogFile]:
    return [
        write('xtl.saxs compare a.dat', 1),
        write('xtl.math spacing 1', 2, exit_code=2),
        write('xtl.saxs subtract b.dat', 3, 'Error: b\n', exit_code=1),
        write('xtl.saxs compare c.dat', 4),
        write('xtl.admin logs list', 5),
    ]
