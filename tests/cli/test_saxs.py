"""
Tests for ``xtl.saxs`` that don't need ATSAS.
"""

import tempfile

import pytest

from tests.cli.helpers import invoke
from xtl import settings
from xtl.cli.saxs import app
from xtl.jobs.exceptions import DependencyError
from xtl.jobs.jobs import Job
from xtl.scattering.jobs.atsas import DatcmpBatchJob


class TestCompareFailures:
    """A failed comparison names its temporary directory, which stays for the user to look into."""

    @pytest.fixture
    def temp(self, tmp_path, monkeypatch):
        """The temporary directory, empty."""
        path = tmp_path / 'temp'
        path.mkdir()
        monkeypatch.setattr(tempfile, 'tempdir', str(path))
        monkeypatch.setattr(settings.dependencies, 'check', False)
        return path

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
        run = invoke(app, 'compare', *files)
        assert run.exit_code == 1
        (directory,) = temp.iterdir()
        assert directory.name.startswith('xtl_saxs_compare_')
        assert f'Inspect job output: {directory}' in run.output

    def test_without_a_directory(self, temp, files, monkeypatch):
        async def missing(self):
            raise DependencyError('not found')

        # A log file would make the directory
        monkeypatch.setattr(settings.cli, 'job_log_files', False)
        monkeypatch.setattr(Job, '_check_dependencies', missing)
        run = invoke(app, 'compare', *files)
        assert run.exit_code == 1
        assert 'The job completed unsuccessfully.' in run.output
        assert 'Inspect job output' not in run.output
        assert list(temp.iterdir()) == []
