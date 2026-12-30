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


def test_missing_dataset(files, tmp_path):
    run = invoke(app, 'subtract', tmp_path / 'none.dat', '-b', files[0])
    assert run.exit_code == ExitCode.USAGE and 'does not exist' in run.output


def test_results_with_the_same_name(files, tmp_path, monkeypatch):
    # Both would be written to the same file
    monkeypatch.setattr(LivePool, 'submit', lambda *args, **kwargs: pytest.fail('Submitted'))
    other = tmp_path / 'other' / 'a.dat'
    other.parent.mkdir()
    other.touch()
    run = invoke(app, 'subtract', files[0], other, files[1], '-b', files[2])
    assert run.exit_code == ExitCode.USAGE
    first, *datasets = run.output.splitlines()
    assert first == 'Error: These datasets would have the same output file:'
    assert datasets == [f'- {file} -> subtracted_a_minus_c.dat' for file in (files[0], other)]


class TestExistingResults:
    @pytest.fixture
    def submitted(self, monkeypatch):
        """Whether each result existed when its job was submitted."""
        submitted = []

        async def launch(self, mode):
            return [SimpleNamespace(success=True) for _ in submitted]

        def submit(self, job, configs):
            submitted.extend(config.output.exists() for config in configs)

        monkeypatch.setattr(LivePool, 'submit', submit)
        monkeypatch.setattr(LivePool, 'launch', launch)
        return submitted

    @pytest.fixture
    def result(self, tmp_path):
        result = tmp_path / 'out' / 'subtracted_a_minus_c.dat'
        result.parent.mkdir()
        result.write_text('old')
        return result

    def test_stops(self, files, result, submitted):
        run = invoke(app, 'subtract', *files[:2], '-b', files[2], '-o', result.parent)
        assert run.exit_code == ExitCode.OUTPUT
        assert run.output.splitlines() == [
            'Error: These results already exist:',
            f'- {result}',
            'Use --force to replace them.',
        ]
        assert not submitted and result.read_text() == 'old'

    def test_force(self, files, result, submitted):
        other = result.with_name('other.dat')
        other.touch()
        run = invoke(app, 'subtract', *files[:2], '-b', files[2], '-o', result.parent, '--force')
        assert run.exit_code == 0, run.output
        assert submitted == [False, False]
        assert other.exists()

    def test_never_replaces_an_input(self, files, result, submitted):
        run = invoke(app, 'subtract', files[0], result, '-b', files[2], '-o', result.parent, '--force')
        assert run.exit_code == ExitCode.USAGE
        assert run.output.splitlines() == ['Error: These input files would be replaced by a result:', f'- {result}']
        assert not submitted and result.read_text() == 'old'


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
