"""
Tests for batch jobs.
"""

import asyncio
import logging
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.conftest import skipif_not_linux
from tests.jobs.jobs.helpers import recorded, run_stepped
from xtl import settings
from xtl.jobs.batchfiles import BatchFile, BatchFileStatus
from xtl.jobs.config import BatchJobConfig, SteppedJobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.exceptions import SubprocessError
from xtl.jobs.jobs import BatchJob, SteppedJob, StepSpec, base
from xtl.jobs.results import BatchResults
from xtl.jobs.shells import DefaultShell, Shell
from xtl.jobs.sites import LocalSite
from xtl_core.options import Option
from xtl_core.system.os.permissions import FilePermissions
from xtl_core.system.compatibility import OS_WINDOWS

SYSTEM_SHELL = Shell(DefaultShell().name)
SLEEP_5 = 'ping -n 6 127.0.0.1 > nul' if OS_WINDOWS else 'sleep 5'
EXIT_3 = 'exit /b 3' if OS_WINDOWS else 'exit 3'


def batch_config(tmp_path: Path, *lines: str, **kwargs) -> BatchJobConfig:
    return BatchJobConfig(job_directory=tmp_path / 'job', templates={SYSTEM_SHELL: '\n'.join(lines)}, **kwargs)


class Judges(BatchJob[BatchJobConfig]):
    """A batch job for a program that returns 3 when it's done, and says so when it isn't."""

    def _check_results(self, results: BatchResults) -> None:
        if 'not done' in results.stdout:
            raise ValueError('The program was not done')
        if results.return_code != 3:
            super()._check_results(results)


class WhoConfig(BatchJobConfig):
    who: str = Option(default='me', desc='Who to name in the batch file')

    def get_context(self) -> dict:
        return super().get_context() | {'WHO': self.who}


class BatchSteps(SteppedJob[SteppedJobConfig]):
    """Two batch files, of which the second fails."""

    _directory_mode = DirectoryMode.PERMANENT
    _steps = (
        StepSpec(
            name='one', job_cls=BatchJob, config_cls=BatchJobConfig, defaults={'templates': {SYSTEM_SHELL: 'echo one'}}
        ),
        StepSpec(
            name='two', job_cls=BatchJob, config_cls=BatchJobConfig, defaults={'templates': {SYSTEM_SHELL: EXIT_3}}
        ),
    )


class TestBatchJob:
    def test_constructor(self):
        # Arguments and template values belong to the configuration, which is what reaches a worker
        logger = logging.getLogger('b1')
        job = BatchJob(BatchJobConfig(arguments=['a']), job_id='b1', logger=logger)
        assert (job.job_id, job.logger, job.config.arguments) == ('b1', logger, ['a'])
        with pytest.raises(TypeError):
            BatchJob(BatchJobConfig(), job_id='b1', batch_args=['a'])

    def test_config_class(self):
        assert BatchJob._config_class is BatchJobConfig

    def test_context(self, tmp_path):
        job = BatchJob(WhoConfig(job_directory=tmp_path / 'job'), job_id='b2')
        assert job.context == {'WHO': 'me'}
        with pytest.raises(ValueError, match='Job is not configured'):
            BatchJob(job_id='b2b').context

    @pytest.mark.asyncio
    async def test_run(self, tmp_path):
        job = BatchJob(batch_config(tmp_path, 'echo hello'), job_id='b3')
        result = await job.run()
        assert result.success, result.error
        assert isinstance(result.data, BatchResults)
        assert result.data.stdout.split() == ['hello']
        assert result.data.return_code == 0
        assert not (tmp_path / 'job').exists()

    @pytest.mark.asyncio
    async def test_run_with_arguments_and_context(self, tmp_path):
        line = 'echo [%~1] __WHO__' if OS_WINDOWS else 'echo "[$1]" __WHO__'
        config = WhoConfig(job_directory=tmp_path / 'job', templates={SYSTEM_SHELL: line}, arguments=['a b'])
        job = BatchJob(config, job_id='b4')
        result = await job.run()
        assert result.data.stdout.strip() == '[a b] me'

    @pytest.mark.asyncio
    async def test_run_creates_the_directory(self, tmp_path):
        config = BatchJobConfig(job_directory=tmp_path / 'a' / 'b', templates={SYSTEM_SHELL: EXIT_3})
        await BatchJob(config, job_id='b5').run()
        assert config.get_file(DefaultShell()).exists()
        assert config.stdout.exists() and config.stderr.exists()

    @pytest.mark.asyncio
    async def test_run_failing_program(self, tmp_path):
        job = BatchJob(batch_config(tmp_path, EXIT_3), job_id='b6')
        result = await job.run()
        assert isinstance(result.error, SubprocessError)
        assert 'failed with return code 3' in str(result.error)
        assert (tmp_path / 'job').exists()

    @pytest.mark.asyncio
    async def test_run_output_that_is_not_utf8(self, tmp_path):
        file = tmp_path / 'latin1.txt'
        file.write_bytes(b'caf\xe9\n')
        show = f'type "{file}"' if OS_WINDOWS else f"cat '{file}'"
        job = BatchJob(batch_config(tmp_path, show, f'{show} 1>&2'), job_id='b15')
        job._directory_mode = DirectoryMode.PERMANENT
        result = await job.run()
        assert result.success, result.error
        assert (result.data.stdout.strip(), result.data.stderr.strip()) == ('caf\ufffd', 'caf\ufffd')
        # As the program wrote it
        assert job.config.stdout.read_bytes().strip() == b'caf\xe9'

    @pytest.mark.asyncio
    async def test_run_judging_its_results(self, tmp_path):
        result = await Judges(batch_config(tmp_path, 'echo hello', EXIT_3), job_id='b12').run()
        assert result.success, result.error
        assert (result.data.stdout.split(), result.data.return_code) == (['hello'], 3)
        assert not (tmp_path / 'job').exists()

        # A return code of 0 can be a failure too
        result = await Judges(batch_config(tmp_path, 'echo not done'), job_id='b13').run()
        assert isinstance(result.error, ValueError)
        assert (tmp_path / 'job').exists()

    @pytest.mark.asyncio
    async def test_run_judging_other_return_codes(self, tmp_path):
        result = await Judges(batch_config(tmp_path, EXIT_3.replace('3', '4')), job_id='b14').run()
        assert isinstance(result.error, SubprocessError)
        assert 'failed with return code 4' in str(result.error)

    @pytest.mark.asyncio
    async def test_run_unconfigured(self):
        result = await BatchJob(job_id='b7').run()
        assert isinstance(result.error, ValueError)
        assert str(result.error) == 'Job is not configured.'

    @pytest.mark.asyncio
    async def test_run_without_a_directory(self, tmp_path):
        (tmp_path / 'file').write_text('')
        job = BatchJob(BatchJobConfig(job_directory=tmp_path / 'file' / 'job'), job_id='b8')
        records = recorded(job)
        result = await job.run()
        assert isinstance(result.error, OSError)
        assert any('Failed to create job directory' in m for m in records.messages(logging.ERROR))

    @pytest.mark.asyncio
    async def test_run_without_a_batch_file(self, tmp_path, monkeypatch):
        def fails(self, **kwargs):
            raise PermissionError('read-only')

        monkeypatch.setattr(BatchFile, 'save', fails)
        job = BatchJob(batch_config(tmp_path, 'echo'), job_id='b9')
        records = recorded(job)
        result = await job.run()
        assert isinstance(result.error, PermissionError)
        assert any('Failed to save batch file' in m for m in records.messages(logging.ERROR))

    @pytest.mark.asyncio
    async def test_run_without_log_files(self, tmp_path, monkeypatch):
        def fails(self, exist_ok=True):
            raise PermissionError('read-only')

        job = BatchJob(batch_config(tmp_path, 'echo'), job_id='b10')
        records = recorded(job)
        monkeypatch.setattr(Path, 'touch', fails)
        result = await job.run()
        assert isinstance(result.error, PermissionError)
        assert any('Failed to create log files' in m for m in records.messages(logging.ERROR))

    @pytest.mark.asyncio
    async def test_run_cancelled(self, tmp_path):
        job = BatchJob(batch_config(tmp_path, SLEEP_5), job_id='b11')
        records = recorded(job)
        task = asyncio.create_task(job.run())
        while job._batch is None or job._batch.status != BatchFileStatus.RUNNING:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 30)
        assert job._batch.status == BatchFileStatus.CANCELLED
        assert job._batch.process.returncode is not None
        # The site stops the batch; nothing tries to cancel it again
        assert not any(m.startswith('Cannot cancel batch file') for m in records.messages())

    @pytest.mark.asyncio
    async def test_signal_refused(self, monkeypatch):
        """
        macOS refuses signals to processes that have just ended, which must not replace the cancellation of the job.
        """
        signals = []

        def killpg(pgid, sig):
            signals.append(sig)
            # The group is there until the first signal
            raise ProcessLookupError if len(signals) > 2 else PermissionError

        monkeypatch.setattr('os.killpg', killpg, raising=False)
        monkeypatch.setattr('signal.SIGKILL', 9, raising=False)
        process = SimpleNamespace(pid=1, wait=AsyncMock())
        await LocalSite._signal_group(SimpleNamespace(process=process, file='a.sh', logger=logging.getLogger('test')))
        # Whether it is there, the signal, and whether it still is: twice, since the next signal checks again
        assert signals == [0, signal.SIGINT, 0, 0]
        process.wait.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_batch_files_keep_their_permissions(self, tmp_path, monkeypatch):
        skipped = []
        monkeypatch.setattr(base, 'OS_POSIX', True)
        monkeypatch.setattr(
            base, 'chmod_recursively', lambda path, skip_files, **kwargs: skipped.append((path, set(skip_files)))
        )
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        assert not (await run_stepped(BatchSteps, job_directory=tmp_path / 'job')).success
        first, second = (
            tmp_path / 'job' / step / f'batch_job{DefaultShell().batch_extension}' for step in ('1_one', '2_two')
        )
        # The stepped job goes through its steps' directories again, so it skips the batch files of both
        assert skipped == [
            (first.parent, {first}),
            (second.parent, {first, second}),
            (tmp_path / 'job', {first, second}),
        ]

    @skipif_not_linux
    @pytest.mark.asyncio
    async def test_batch_files_keep_their_permissions_on_disk(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        monkeypatch.setattr(settings.jobs.permissions, 'files', FilePermissions(0o640))
        monkeypatch.setattr(settings.jobs.permissions, 'scripts', FilePermissions(0o750))
        await run_stepped(BatchSteps, job_directory=tmp_path / 'job')
        for step in ('1_one', '2_two'):
            assert (tmp_path / 'job' / step / 'batch_job.sh').stat().st_mode & 0o777 == 0o750
            assert (tmp_path / 'job' / step / 'batch_job.stdout.log').stat().st_mode & 0o777 == 0o640
