"""
Tests for ``xtl.saxs`` that don't need ATSAS.
"""

import csv
import tempfile
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tests.cli.helpers import invoke
from xtl import settings
from xtl.cli.saxs import app
from xtl.jobs.exceptions import DependencyError
from xtl.jobs.jobs import Job
from xtl.scattering.jobs.atsas import DatcmpBatchJob
from xtl.shared.cli import ExitCode
from xtl.shared.directories import create_temp_dir
from xtl.tui.pools.live_pool import LivePool


def test_compare_prints_csv_as_it_is(tmp_path, monkeypatch):
    # Neither folded when it is piped, nor read as markup
    files = [tmp_path / f'{"long" * 20}_[red]{i}.dat' for i in range(6)]
    for file in files:
        file.touch()
    cliques = [files[:5], files[5:]]

    async def launch(self, mode):
        return [SimpleNamespace(success=True, data={'cliques': [list(clique) for clique in cliques]})]

    monkeypatch.setattr(settings.dependencies, 'check', False)
    monkeypatch.setattr(LivePool, 'submit', lambda *args, **kwargs: None)
    monkeypatch.setattr(LivePool, 'launch', launch)
    monkeypatch.setattr('xtl.scattering.jobs.compare.SAXSCompareJobConfig', lambda **kwargs: None)
    run = invoke(app, 'compare', *files, '--csv')
    assert run.exit_code == 0
    header, *rows = csv.reader(run.output.splitlines())
    assert header[:2] == ['# Clique', 'Files']
    assert [[cell for cell in row if cell] for row in rows] == [
        [str(i), *map(str, clique)] for i, clique in enumerate(cliques, start=1)
    ]


def test_compare_needs_two_datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.dependencies, 'check', False)
    file = tmp_path / 'a.dat'
    file.touch()
    run = invoke(app, 'compare', file)
    assert run == (ExitCode.USAGE, 'Error: At least two datasets are needed for a comparison\n')
    run = invoke(app, 'compare', file, tmp_path / 'none.dat')
    assert run.exit_code == ExitCode.USAGE and 'does not exist' in run.output


class TestCompareFailures:
    """A failed comparison names its temporary directory, which stays for the user to look into."""

    @pytest.fixture
    def temp(self, tmp_path, monkeypatch):
        """xtl's temporary directory, empty."""
        path = tmp_path / 'temp'
        path.mkdir()
        monkeypatch.setattr(tempfile, 'tempdir', str(path))
        monkeypatch.setattr(settings.dependencies, 'check', False)
        return create_temp_dir()

    @pytest.fixture
    def files(self, tmp_path):
        files = [tmp_path / 'a.dat', tmp_path / 'b.dat']
        for file in files:
            file.touch()
        return files

    def test_names_the_directory(self, temp, files, monkeypatch):
        async def fails(self):
            raise ValueError('boom')

        monkeypatch.setattr(DatcmpBatchJob, '_execute', fails)
        run = CliRunner().invoke(app, ['compare', *map(str, files), '--csv'], env={'COLUMNS': '300'})
        # Not where another program expects the results
        assert (run.exit_code, run.stdout) == (0, '')
        (directory,) = temp.iterdir()
        assert directory.name.startswith('xtl_saxs_compare_')
        assert f'Inspect job output: {directory}' in run.stderr

    def test_exit_code(self, temp, files, monkeypatch):
        async def fails(self):
            raise ValueError('boom')

        monkeypatch.setattr(DatcmpBatchJob, '_execute', fails)
        monkeypatch.setattr(settings.cli, 'job_failure_code', True)
        assert invoke(app, 'compare', *files).exit_code == ExitCode.JOB_FAILED

    def test_without_a_directory(self, temp, files, monkeypatch):
        async def missing(self):
            raise DependencyError('not found')

        # A log file would make the directory
        monkeypatch.setattr(settings.cli, 'job_logs', False)
        monkeypatch.setattr(Job, '_check_dependencies', missing)
        run = invoke(app, 'compare', *files)
        assert run.exit_code == 0
        assert 'The job completed unsuccessfully.' in run.output
        assert 'Inspect job output' not in run.output
        assert list(temp.iterdir()) == []
