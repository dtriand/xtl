"""
Tests for ``xtl.saxs subtract`` that don't need ATSAS.
"""

from types import SimpleNamespace

import pytest

from tests.cli.helpers import invoke
from xtl import settings
from xtl.cli.saxs import app
from xtl.shared.cli import ExitCode
from xtl.tui.pools.live_pool import LivePool


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.dependencies, 'check', False)
    files = [tmp_path / f'{name}.dat' for name in 'abc']
    for file in files:
        file.touch()
    return files


def test_wrong_number_of_backgrounds(files):
    run = invoke(app, 'subtract', *files, '-b', files[0], '-b', files[1])
    assert run.exit_code == ExitCode.USAGE
    assert run.output.startswith('The number of background files does not match')


@pytest.mark.parametrize(
    'successes, end',
    [
        ([True, True, True], 'Subtracted 3 datasets in'),
        ([False, True, True], 'Subtracted 2 datasets in'),
        ([False] * 3, ''),
    ],
    ids=['all', 'some', 'none'],
)
def test_counts_what_worked(files, tmp_path, monkeypatch, successes, end):
    async def launch(self, mode):
        # None if a job failed before it made a result
        return [SimpleNamespace(success=True) if success else None for success in successes]

    monkeypatch.setattr(LivePool, 'submit', lambda *args, **kwargs: None)
    monkeypatch.setattr(LivePool, 'launch', launch)
    run = invoke(app, 'subtract', *files, '-b', files[0], '-o', tmp_path)
    assert run.exit_code == 0
    assert run.output.count('Subtraction failed for dataset: ') == successes.count(False)
    assert end in run.output and ('Subtracted' in run.output) == bool(end)
