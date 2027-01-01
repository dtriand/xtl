"""
Tests for how a live pool reports its jobs, and for the list of runs.
"""

import asyncio
import io
from pathlib import Path
import re

import pytest

from tests.jobs.helpers import Failing, Naps, until
from tests.tui.pools.helpers import console, output
from xtl import settings
from xtl.jobs.config import JobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.jobs import Job
from xtl.jobs.provenance import JobSummary, Outcome
from xtl.shared.cli import Caller
from xtl.tui.console import ConsoleIO
from xtl_core.options import Option


class RunConfig(JobConfig):
    outcome: str = Option(default='complete', desc='The outcome in the summary')
    seconds: float = Option(default=0, desc='How long the job runs')


class RunSummary(JobSummary):
    outcome: str

    @classmethod
    def from_run(cls, run):
        return cls(outcome=run.config.outcome)

    def get_outcome(self):
        return Outcome(self.outcome, {'partial': 'only half', 'failed': 'nothing\nat all'}.get(self.outcome, ''))


class Runs(Job[RunConfig]):
    _provenance = True
    _summary = RunSummary
    _directory_mode = DirectoryMode.PERMANENT

    async def _execute(self):
        await asyncio.sleep(self.config.seconds)


class RunsInATemporaryDirectory(Runs):
    _directory_mode = DirectoryMode.TEMPORARY


@pytest.fixture
def state_dir(tmp_path, monkeypatch) -> Path:
    path = tmp_path / 'state'
    monkeypatch.setattr(ConsoleIO, 'state_dir', path)
    monkeypatch.chdir(tmp_path)
    return path


@pytest.fixture
def command(state_dir) -> ConsoleIO:
    """The console of a command. Stderr is apart, in the file of ``_stderr_console``."""
    c = console(caller=Caller('xtl.test', ('run',)))
    c._stderr_console = ConsoleIO(file=io.StringIO(), width=100)
    return c


def errors(c: ConsoleIO) -> str:
    return output(c._stderr_console)


def listed(state_dir: Path) -> list[str]:
    (file,) = state_dir.iterdir()
    assert re.fullmatch(r'xtl\.test_run_\d{8}-\d{6}_runs\.csv', file.name)
    column, *directories = file.read_text(encoding='utf-8').splitlines()
    assert column == 'job_dir'
    return directories


def configs(tmp_path: Path, *outcomes: str) -> list[RunConfig]:
    return [RunConfig(job_directory=tmp_path / f'run{i}', outcome=o) for i, o in enumerate(outcomes, start=1)]


class TestReport:
    @pytest.mark.asyncio
    async def test_report(self, command, tmp_path, state_dir):
        async with command.get_pool('simple', report_jobs=True) as pool:
            pool.submit(Runs, configs=configs(tmp_path, 'complete', 'partial', 'failed'))
            await pool.launch()
        lines = output(command).splitlines()
        start = lines.index('Run 1: completed, run1')
        assert lines[start + 1 : start + 5] == [
            'Run 2: partial (only half), run2',
            'Run 3: failed, run3',
            '  Error: nothing',
            '  at all',
        ]
        assert re.fullmatch(r'Ran 3 jobs in 0:00:\d\d: 2 completed \(1 partial\), 1 failed', lines[-3])
        assert lines[-2] == 'The full log of a run is in xtl.log, in its directory'
        assert lines[-1] == f'List of runs: {next(state_dir.iterdir())}'
        # The errors aren't reported twice
        assert errors(command) == ''
        assert command.failed_jobs == 1

    @pytest.mark.asyncio
    async def test_jobs_that_are_not_recorded(self, command, state_dir, monkeypatch):
        monkeypatch.setattr(settings.cli, 'job_logs', False)
        async with command.get_pool('async', max_jobs=2, report_jobs=True) as pool:
            pool.submit(Naps, job_ids=['slow'])
            pool.submit(Failing, job_ids=['b'])
            await pool.launch()
        text = output(command)
        # In the order in which they end, with the numbers of their submission
        assert 'Run 2: failed\n  Error: boom\n' in text
        assert text.index('Run 2: failed') < text.index('Run 1: completed\n')
        assert text.splitlines()[-1].endswith('1 completed, 1 failed')
        assert not state_dir.exists()

    @pytest.mark.asyncio
    async def test_several_pools(self, command, tmp_path):
        first, second = configs(tmp_path, 'complete', 'complete')
        async with command.get_pool('async', label='Merging', report_jobs=True) as merging:
            async with command.get_pool('async', label='Plotting', report_jobs=True) as plotting:
                merging.submit(Runs, configs=first)
                plotting.submit(Runs, configs=second)
                await asyncio.gather(merging.launch(), plotting.launch())
        text = output(command)
        assert 'Merging: Run 1: completed, run1\n' in text
        assert 'Plotting: Run 1: completed, run2\n' in text
        assert 'Merging: Ran 1 job in ' in text and 'Plotting: Ran 1 job in ' in text
        assert text.count('List of runs: ') == 1

    @pytest.mark.asyncio
    async def test_nothing_submitted(self, command):
        async with command.get_pool('async', report_jobs=True):
            pass
        assert 'Ran ' not in output(command)

    @pytest.mark.asyncio
    async def test_interrupted(self, command, tmp_path, state_dir):
        done, running, waiting = configs(tmp_path, 'complete', 'complete', 'complete')
        running.seconds = 30
        with pytest.raises(KeyboardInterrupt):
            async with command.get_pool('async', max_jobs=1, report_jobs=True) as pool:
                pool.submit(Runs, configs=[done, running, waiting])
                asyncio.create_task(pool.launch())
                await until((tmp_path / 'run2' / 'xtl-run.json').exists)
                raise KeyboardInterrupt
        text = output(command)
        assert text.index('User cancelled the job execution.') < text.index('Ran 3 jobs in ')
        assert '1 completed, 2 cancelled' in text
        # Not the one that never started
        assert listed(state_dir) == [str(tmp_path / 'run1'), str(tmp_path / 'run2')]


class TestRunList:
    @pytest.mark.parametrize('pool_type', ['async', 'threads', 'processes'])
    @pytest.mark.asyncio
    async def test_without_a_report(self, command, tmp_path, state_dir, pool_type):
        async with command.get_pool(pool_type, max_jobs=2) as pool:
            pool.submit(Runs, configs=configs(tmp_path, 'complete', 'failed'))
            await pool.launch()
        assert sorted(listed(state_dir)) == [str(tmp_path / 'run1'), str(tmp_path / 'run2')]
        assert 'Run 1' not in output(command) and 'List of runs' not in output(command)
        assert f'List of runs: {next(state_dir.iterdir())}\n' in errors(command)

    @pytest.mark.asyncio
    async def test_added_as_they_end(self, command, tmp_path, state_dir):
        fast, slow = configs(tmp_path, 'complete', 'complete')
        slow.seconds = 0.3
        async with command.get_pool('async', max_jobs=2) as pool:
            pool.submit(Runs, configs=[slow, fast])
            async for result in await pool.launch('stream'):
                assert listed(state_dir)[-1] == str(result.job_directory)
                if result.job_directory == fast.job_directory:
                    assert len(listed(state_dir)) == 1
        assert len(listed(state_dir)) == 2

    @pytest.mark.asyncio
    async def test_one_for_all_pools(self, command, tmp_path, state_dir):
        for config in configs(tmp_path, 'complete', 'complete'):
            async with command.get_pool('async') as pool:
                pool.submit(Runs, configs=config)
                await pool.launch()
        assert len(listed(state_dir)) == 2
        assert errors(command).count('List of runs: ') == 1

    @pytest.mark.asyncio
    async def test_directory_that_is_not_kept(self, command, tmp_path, state_dir):
        async with command.get_pool('async') as pool:
            pool.submit(RunsInATemporaryDirectory, configs=configs(tmp_path, 'complete', 'failed'))
            await pool.launch()
        assert not state_dir.exists()

    @pytest.mark.asyncio
    async def test_console_without_a_command(self, tmp_path):
        c = console()
        async with c.get_pool('async') as pool:
            pool.submit(Runs, configs=configs(tmp_path, 'complete'))
            (result,) = await pool.launch()
        assert result.success
        assert 'List of runs' not in output(c) and 'Warning' not in output(c)

    @pytest.mark.asyncio
    async def test_cannot_be_written(self, command, tmp_path, state_dir):
        state_dir.write_text('a file, not a directory', encoding='utf-8')
        async with command.get_pool('simple') as pool:
            pool.submit(Runs, configs=configs(tmp_path, 'complete', 'complete'))
            results = await pool.launch()
        assert all(result.success for result in results)
        # Only said once
        assert errors(command).count('Warning: Could not write the list of runs: ') == 1
        assert 'List of runs: ' not in errors(command)

    def test_name_that_is_taken(self, command, state_dir, tmp_path):
        # By another command that started in the same second
        state_dir.mkdir()
        taken = command.get_state_file('runs.csv')
        taken.write_text('other', encoding='utf-8')
        command.run_list.add(tmp_path / 'run1')
        assert command.run_list.path == taken.with_stem(f'{taken.stem}_2')
        assert taken.read_text(encoding='utf-8') == 'other'
