import io
from pathlib import Path

import pytest
import typer

from xtl.cli.autoproc._helpers.planning import plan_runs
from xtl.diffraction.jobs.gphl.autoproc.datasets import DatasetPaths
from xtl.shared.cli import Caller
from xtl.tui.console import ConsoleIO


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """Three sweeps, one with missing images. The current directory is the one above them."""
    images = {'a/xtal_1': range(1, 6), 'a/xtal_2': (1, 2, 5, 7, 9, 11), 'b/xtal_1': range(1, 4)}
    for name, numbers in images.items():
        for number in numbers:
            file = tmp_path / 'raw' / f'{name}_{number:05d}.cbf.gz'
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
    monkeypatch.chdir(tmp_path)
    return Path('raw')


@pytest.fixture
def make_console(monkeypatch, tmp_path):
    """Makes the console of a command, whose files don't go to the real state directory."""
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path / 'state'))
    return lambda: ConsoleIO(file=io.StringIO(), width=300, caller=Caller('xtl.autoproc', ('process',)))


@pytest.fixture
def plan(make_console, capsys):
    """
    Plan runs, and return them with what was printed, errors and warnings last. If it stopped, the exit code instead of
    the runs.
    """

    async def plan(*files, options=None, paths=None, **kwargs):
        console = make_console()
        try:
            planned = await plan_runs(console, files, DatasetPaths(**paths or {}), options or {}, **kwargs)
        except typer.Exit as e:
            planned = e.exit_code
        return planned, console.file.getvalue() + capsys.readouterr().err

    return plan
