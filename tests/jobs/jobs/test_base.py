"""
Tests for the base job, and the data that travels to workers.
"""

import asyncio
import logging

import pytest

from tests.conftest import skipif_not_linux, skipif_not_windows
from tests.jobs.helpers import Failing, Talker
from tests.jobs.jobs.helpers import LooksForDirectory, ReturnsValue, SeesDirectory, ValueConfig, recorded
from xtl import settings
from xtl.jobs.config import JobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.exceptions import SubprocessError
from xtl.jobs.jobs import Job, JobData, base
from xtl.jobs.logging import JobFileHandlerConfig, LoggerConfig
from xtl.jobs.pools import SimplePool
from xtl.jobs.resources import Resources
from xtl.jobs.results import JobResults
from xtl_core.options import OptionsValidationError
from xtl_core.system.os.permissions import FilePermissions


class Watches(Job[JobConfig]):
    """Returns whether it saw itself running."""

    async def _execute(self):
        return self.is_running, self.is_complete


class Waits(Job[JobConfig]):
    """Runs until it's cancelled."""

    async def _execute(self):
        await asyncio.sleep(30)


class Raises(Job[JobConfig]):
    error: BaseException = SubprocessError('the program failed', command=('prog', '--flag'))

    async def _execute(self):
        raise self.error


class KeptTalker(Talker):
    _directory_mode = DirectoryMode.PERMANENT


class KeptSees(SeesDirectory):
    _directory_mode = DirectoryMode.PERMANENT


class WritesBeside(SeesDirectory):
    beside = 'other.txt'


class FailsInItsDirectory(SeesDirectory):
    async def _execute(self):
        await super()._execute()
        raise ValueError('boom')


class HoldsAFile(SeesDirectory):
    """Leaves a file open in its directory, as a program that is still running would."""

    held: list = []

    async def _execute(self):
        self.held.append(open(self.config.job_directory / 'held.txt', 'w'))


class Limited(Talker):
    _resources = Resources(jobs=2)


class TestJobData:
    def test_job_cls(self):
        data = JobData(job_cls='tests.jobs.helpers.Talker', job_id='a', config=None)
        assert data.get_job_cls() is Talker
        assert data.log_handlers == {}
        assert data.pool_label is None

    @pytest.mark.parametrize('path', ['tests.jobs.helpers.Nope', 'no.such.module.Job', 'Talker'])
    def test_job_cls_that_cannot_be_imported(self, path):
        with pytest.raises(OptionsValidationError, match='Invalid `job_cls`'):
            JobData(job_cls=path, job_id='a', config=None)

    @pytest.mark.parametrize('path', ['tests.jobs.helpers.POOLS', 'xtl.jobs.config.JobConfig'])
    def test_job_cls_that_is_not_a_job(self, path):
        with pytest.raises(TypeError, match='must be a subclass of Job'):
            JobData(job_cls=path, job_id='a', config=None)


class TestJob:
    def test_init(self):
        job = ReturnsValue(job_id='a1')
        assert job.job_id == 'a1'
        assert job.config is None
        assert job.pool is None
        assert (job.is_running, job.is_complete) == (False, False)
        assert job.logger.name == 'a1'
        assert job.logger_config.level == logging.INFO

    def test_random_job_id(self, monkeypatch):
        monkeypatch.setattr(settings.jobs, 'job_digits', 6)
        first, second = ReturnsValue(), ReturnsValue()
        assert len(first.job_id) == 6
        assert first.job_id != second.job_id

    def test_job_id_is_used_as_given(self):
        # Two jobs given the same id keep it, and share its logger
        first, second = ReturnsValue(job_id='a2'), ReturnsValue(job_id='a2')
        assert first.job_id == second.job_id == 'a2'
        assert first.logger is second.logger
        assert ReturnsValue(job_id=3).job_id == '3'

    def test_config_class(self):
        class Plain(Job):
            async def _execute(self): ...

        class Inherits(ReturnsValue):
            pass

        assert ReturnsValue._config_class is ValueConfig
        assert Plain._config_class is JobConfig
        assert Inherits._config_class is ValueConfig

    def test_config_class_must_be_a_job_config(self):
        with pytest.raises(TypeError, match='must be a subclass of JobConfig, got int'):

            class Wrong(Job[int]):
                async def _execute(self): ...

    def test_configure(self):
        job = ReturnsValue(job_id='a3')
        config = ValueConfig(value=1)
        job.configure(config)
        assert job.config is config
        with pytest.raises(TypeError, match='Expected config of type ValueConfig, got JobConfig'):
            job.configure(JobConfig())

    @pytest.mark.parametrize(
        'job_id, label',
        [('Talker-1', 'Talker|1'), ('Talker-01', 'Talker|01'), ('Talker-x', 'Talker-x'), ('Other-1', 'Other-1')],
    )
    def test_label(self, job_id, label):
        # A pool's number is shown as before; any other id as it is
        job = Talker(job_id=job_id)
        assert (job.job_id, job.label, Talker.label_of(job_id)) == (job_id, label, label)
        assert job.logger.name == label

    @pytest.mark.parametrize('job_id', ['', 'a|b', 'a/b', 'a\\b', 'a:b', 'a*b', 'a?b', 'a"b', 'a<b', 'a>b', 'a\nb'])
    def test_ids_that_cannot_be_file_names_raise(self, job_id):
        with pytest.raises(ValueError, match='usable in file names and commands'):
            Talker(job_id=job_id)

    def test_constructor(self):
        config = ValueConfig()
        logger = logging.getLogger('a4_logger')
        job = ReturnsValue(config, job_id='a4', logger=logger)
        assert (job.job_id, job.config, job.logger) == ('a4', config, logger)
        assert ReturnsValue().config is None
        with pytest.raises(TypeError, match='Expected config of type ValueConfig'):
            ReturnsValue(JobConfig())

    def test_pool(self):
        job, pool = ReturnsValue(job_id='a5'), SimplePool()
        job.pool = pool
        assert job.pool is pool
        job.pool = None
        assert job.pool is None
        with pytest.raises(TypeError, match='`pool` must implement PoolProtocol, got str'):
            job.pool = 'pool'

    def test_get_resources(self):
        assert Talker(job_id='a6').get_resources() is None
        assert Limited(job_id='a6').get_resources() == Resources(jobs=2)
        job = Limited(JobConfig(resources=Resources(jobs=3)), job_id='a6')
        assert job.get_resources() == Resources(jobs=3)
        assert Limited(JobConfig(), job_id='a6').get_resources() == Resources(jobs=2)

    @pytest.mark.asyncio
    async def test_run(self):
        result = await ReturnsValue(ValueConfig(value=123), job_id='a7').run()
        assert isinstance(result, JobResults)
        assert (result.job_id, result.data, result.error, result.success) == ('a7', 123, None, True)

    @pytest.mark.asyncio
    async def test_run_failing(self):
        job = ReturnsValue(ValueConfig(should_fail=True), job_id='a8')
        records = recorded(job)
        result = await job.run()
        assert not result.success
        assert isinstance(result.error, ValueError)
        assert result.data is None
        assert 'Job failed due to an exception: Job execution failed' in records.messages(logging.ERROR)

    @pytest.mark.asyncio
    async def test_run_failing_program(self):
        job = Raises(job_id='a9')
        records = recorded(job)
        result = await job.run()
        assert result.error is Raises.error
        assert records.messages(logging.ERROR) == [
            "Job failed with subprocess error: the program failed, cmd_args: ('prog', '--flag')"
        ]

    @pytest.mark.parametrize('tracebacks', [True, False])
    @pytest.mark.asyncio
    async def test_run_failing_traceback(self, monkeypatch, tracebacks):
        monkeypatch.setattr(settings.jobs, 'tracebacks', tracebacks)
        job = Failing(job_id='a10')
        records = recorded(job)
        await job.run()
        [error] = [r for r in records.records if r.levelno == logging.ERROR]
        assert bool(error.exc_info) is tracebacks

    @pytest.mark.asyncio
    async def test_run_state(self):
        job = Watches(job_id='a11')
        result = await job.run()
        assert result.data == (True, False)
        assert (job.is_running, job.is_complete) == (False, True)

    @pytest.mark.asyncio
    async def test_run_only_once(self):
        job = Talker(job_id='a12')
        records = recorded(job)
        assert (await job.run()).success
        assert await job.run() is None
        assert 'Job has already completed' in records.messages(logging.WARNING)

    @pytest.mark.asyncio
    async def test_run_while_running(self):
        job = Waits(job_id='a13')
        records = recorded(job)
        task = asyncio.create_task(job.run())
        while not job.is_running:
            await asyncio.sleep(0.01)
        assert await job.run() is None
        assert 'Job is already running' in records.messages(logging.WARNING)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.parametrize('reason, message', [(None, 'Job was cancelled'), ('stop', 'with reason: stop')])
    @pytest.mark.asyncio
    async def test_run_cancelled(self, tmp_path, reason, message):
        job = Waits(JobConfig(job_directory=tmp_path), job_id='a14')
        records = recorded(job)
        task = asyncio.create_task(job.run())
        while not job.is_running:
            await asyncio.sleep(0.01)
        task.cancel(reason) if reason else task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert any(message in m for m in records.messages(logging.WARNING))
        assert (job.is_running, job.is_complete) == (False, False)
        # A cancelled job leaves its directory
        assert tmp_path.exists()

    @pytest.mark.asyncio
    async def test_creates_its_directory_when_it_runs(self, tmp_path):
        directory = tmp_path / 'job'
        job = SeesDirectory(JobConfig(job_directory=directory), job_id='a15')
        assert not directory.exists()
        assert (await job.run()).data is True

    @pytest.mark.asyncio
    async def test_plain_job_creates_no_directory(self, tmp_path):
        # Jobs that don't work in their directory (e.g. a step that only creates a folder elsewhere) make none
        directory = tmp_path / 'job'
        assert (await LooksForDirectory(JobConfig(job_directory=directory), job_id='a15g').run()).data is False
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_plain_job_removes_what_its_run_created(self, tmp_path):
        # E.g. a log file in its directory, whose handler makes the directory and parents
        directory = tmp_path / 'a' / 'job'
        log_file = JobFileHandlerConfig(filename='{job_directory}/xtl.log')
        config = JobConfig(job_directory=directory, log_handlers={'file': log_file})
        assert (await Talker(config, job_id='a15h').run()).success
        assert list(tmp_path.iterdir()) == []

    @pytest.fixture
    def chmods(self, monkeypatch):
        """The ``chmod()`` calls on paths, with permission updates on, as on POSIX."""
        calls = []
        monkeypatch.setattr(base, 'OS_POSIX', True)
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        monkeypatch.setattr(base.Path, 'chmod', lambda path, mode, **kwargs: calls.append((path, mode)))
        return calls

    @pytest.mark.asyncio
    async def test_creates_its_directory_with_the_permissions(self, tmp_path, chmods):
        directory = tmp_path / 'a' / 'job'
        assert (await KeptSees(JobConfig(job_directory=directory), job_id='a15p').run()).success
        mode = settings.jobs.permissions.directories.decimal
        # Deepest first, so that permissions without `x` don't lock the job out of the rest
        assert chmods[:2] == [(directory, mode), (tmp_path / 'a', mode)]

    @pytest.mark.asyncio
    async def test_creates_its_directory_without_updating_permissions(self, tmp_path, chmods, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', False)
        assert (await SeesDirectory(JobConfig(job_directory=tmp_path / 'job'), job_id='a15q').run()).success
        assert chmods == []

    @pytest.mark.asyncio
    async def test_existing_directory_keeps_its_permissions(self, tmp_path, chmods, monkeypatch):
        monkeypatch.setattr(base, 'chmod_recursively', lambda path, **kwargs: None)
        assert (await SeesDirectory(JobConfig(job_directory=tmp_path), job_id='a15r').run()).success
        assert chmods == []

    @pytest.mark.asyncio
    async def test_permissions_that_cannot_be_set(self, tmp_path, monkeypatch):
        def fails(path, mode, **kwargs):
            raise PermissionError('not allowed')

        monkeypatch.setattr(base, 'OS_POSIX', True)
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        monkeypatch.setattr(base.Path, 'chmod', fails)
        job = SeesDirectory(JobConfig(job_directory=tmp_path / 'job'), job_id='a15s')
        records = recorded(job)
        assert (await job.run()).success
        assert any('Failed to set the permissions of' in m for m in records.messages(logging.WARNING))

    @skipif_not_linux
    @pytest.mark.asyncio
    async def test_creates_its_directory_with_the_permissions_on_disk(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        monkeypatch.setattr(settings.jobs.permissions, 'directories', FilePermissions(0o750))
        directory = tmp_path / 'a' / 'job'
        assert (await KeptSees(JobConfig(job_directory=directory), job_id='a15t').run()).success
        for path in (directory, tmp_path / 'a'):
            assert path.stat().st_mode & 0o777 == 0o750

    @pytest.mark.asyncio
    async def test_tidy_up_removes_the_directory_on_success(self, tmp_path):
        directory = tmp_path / 'job'
        assert (await SeesDirectory(JobConfig(job_directory=directory), job_id='a15b').run()).success
        assert not directory.exists()

    @pytest.mark.asyncio
    async def test_tidy_up_removes_the_parents_it_created(self, tmp_path):
        directory = tmp_path / 'a' / 'b' / 'job'
        assert (await SeesDirectory(JobConfig(job_directory=directory), job_id='a15c').run()).success
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_tidy_up_keeps_a_directory_that_existed(self, tmp_path):
        # Regression: the job removed any directory it was given, whatever it held
        (tmp_path / 'mine.txt').write_text('keep me')
        assert (await SeesDirectory(JobConfig(job_directory=tmp_path), job_id='a15d').run()).data is True
        assert sorted(p.name for p in tmp_path.iterdir()) == ['mine.txt', 'output.txt']

    @pytest.mark.asyncio
    async def test_tidy_up_keeps_a_parent_that_existed(self, tmp_path):
        (tmp_path / 'shared').mkdir()
        directory = tmp_path / 'shared' / 'a' / 'job'
        assert (await SeesDirectory(JobConfig(job_directory=directory), job_id='a15e').run()).success
        assert list(tmp_path.iterdir()) == [tmp_path / 'shared']
        assert list((tmp_path / 'shared').iterdir()) == []

    @pytest.mark.asyncio
    async def test_tidy_up_keeps_a_parent_that_is_not_empty(self, tmp_path):
        # E.g. another job's files next to this one's directory
        directory = tmp_path / 'a' / 'job'
        assert (await WritesBeside(JobConfig(job_directory=directory), job_id='a15f').run()).success
        assert list((tmp_path / 'a').iterdir()) == [tmp_path / 'a' / 'other.txt']

    @pytest.mark.asyncio
    async def test_tidy_up_keeps_the_directory_on_failure(self, tmp_path):
        directory = tmp_path / 'a' / 'job'
        assert not (await FailsInItsDirectory(JobConfig(job_directory=directory), job_id='a16').run()).success
        assert (directory / 'output.txt').is_file()

    @pytest.mark.asyncio
    async def test_tidy_up_without_a_directory(self, tmp_path):
        assert (await Talker(JobConfig(job_directory=tmp_path / 'never'), job_id='a17').run()).success
        assert not (tmp_path / 'never').exists()
        assert (await Talker(job_id='a17b').run()).success

    @pytest.mark.parametrize('kept_by', ['class', 'settings'])
    @pytest.mark.asyncio
    async def test_tidy_up_keeps_the_directory(self, tmp_path, monkeypatch, kept_by):
        monkeypatch.setattr(base, 'OS_POSIX', False)
        if kept_by == 'settings':
            monkeypatch.setattr(settings.jobs, 'keep_temp', True)
        directory = tmp_path / 'a' / 'job'
        job_cls = KeptSees if kept_by == 'class' else SeesDirectory
        assert (await job_cls(JobConfig(job_directory=directory), job_id='a18').run()).success
        assert (directory / 'output.txt').is_file()

    @pytest.mark.asyncio
    async def test_tidy_up_warns_about_what_it_cannot_remove(self, tmp_path, monkeypatch):
        monkeypatch.setattr(base.shutil, 'rmtree', lambda path, ignore_errors=False: None)
        directory = tmp_path / 'job'
        job = SeesDirectory(JobConfig(job_directory=directory), job_id='a19')
        records = recorded(job)
        assert (await job.run()).success
        assert f'Job directory {directory} could not be removed completely' in records.messages(logging.WARNING)
        assert 'Job directory cleaned up successfully' not in records.messages()

    @skipif_not_windows
    @pytest.mark.asyncio
    async def test_tidy_up_with_an_open_file(self, tmp_path):
        directory = tmp_path / 'a' / 'job'
        job = HoldsAFile(JobConfig(job_directory=directory), job_id='a20')
        records = recorded(job)
        try:
            assert (await job.run()).success
        finally:
            for f in HoldsAFile.held:
                f.close()
            HoldsAFile.held.clear()
        assert any('could not be removed completely' in m for m in records.messages(logging.WARNING))
        # The parent isn't empty either, and stays
        assert directory.is_dir()

    @pytest.mark.asyncio
    async def test_tidy_up_updates_permissions(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(base, 'OS_POSIX', True)
        monkeypatch.setattr(base, 'chmod_recursively', lambda path, **kwargs: calls.append((path, kwargs)))
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        assert (await KeptTalker(JobConfig(job_directory=tmp_path), job_id='a21').run()).success
        assert calls == [
            (
                tmp_path,
                {
                    'files_permissions': settings.jobs.permissions.files,
                    'directories_permissions': settings.jobs.permissions.directories,
                    'skip_files': set(),
                },
            )
        ]

        calls.clear()
        monkeypatch.setattr(settings.jobs.permissions, 'update', False)
        assert (await KeptTalker(JobConfig(job_directory=tmp_path), job_id='a22').run()).success
        assert calls == []

    @pytest.fixture
    def updated(self, monkeypatch):
        """The directories whose permissions were updated with all that's in them, as on POSIX."""
        paths = []
        monkeypatch.setattr(base, 'OS_POSIX', True)
        monkeypatch.setattr(base, 'chmod_recursively', lambda path, **kwargs: paths.append(path))
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        return paths

    @pytest.mark.asyncio
    async def test_failed_run_updates_permissions(self, tmp_path, updated, monkeypatch):
        result = await FailsInItsDirectory(JobConfig(job_directory=tmp_path / 'a'), job_id='a25').run()
        assert isinstance(result.error, ValueError)
        assert updated == [tmp_path / 'a']

        updated.clear()
        monkeypatch.setattr(settings.jobs.permissions, 'update', False)
        await FailsInItsDirectory(JobConfig(job_directory=tmp_path / 'b'), job_id='a26').run()
        assert updated == []

    @pytest.mark.asyncio
    async def test_failed_run_without_a_directory(self, updated):
        assert not (await Failing(job_id='a27').run()).success
        assert updated == []

    @pytest.mark.asyncio
    async def test_run_that_never_started_leaves_permissions(self, tmp_path, updated, monkeypatch):
        async def fails(self):
            raise RuntimeError('missing')

        monkeypatch.setattr(Job, '_check_dependencies', fails)
        assert not (await SeesDirectory(JobConfig(job_directory=tmp_path), job_id='a28').run()).success
        assert updated == []

    @pytest.mark.asyncio
    async def test_cancelled_run_leaves_permissions(self, tmp_path, updated):
        task = asyncio.create_task(Waits(JobConfig(job_directory=tmp_path), job_id='a29').run())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert updated == []

    @skipif_not_linux
    @pytest.mark.asyncio
    async def test_failed_run_updates_permissions_on_disk(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        monkeypatch.setattr(settings.jobs.permissions, 'files', FilePermissions(0o640))
        monkeypatch.setattr(settings.jobs.permissions, 'directories', FilePermissions(0o750))
        directory = tmp_path / 'job'
        await FailsInItsDirectory(JobConfig(job_directory=directory), job_id='a30').run()
        assert directory.stat().st_mode & 0o777 == 0o750
        assert (directory / 'output.txt').stat().st_mode & 0o777 == 0o640

    @pytest.mark.asyncio
    async def test_tidy_up_permissions_that_cannot_be_updated(self, tmp_path, monkeypatch):
        def fails(path, **kwargs):
            raise PermissionError('not allowed')

        monkeypatch.setattr(base, 'OS_POSIX', True)
        monkeypatch.setattr(base, 'chmod_recursively', fails)
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        job = KeptTalker(JobConfig(job_directory=tmp_path), job_id='a23')
        records = recorded(job)
        assert (await job.run()).success
        assert any('Failed to update permissions' in m for m in records.messages(logging.ERROR))

    @pytest.mark.asyncio
    async def test_lock(self):
        job = Talker(job_id='a24')
        async with job.lock():
            pass
        async with SimplePool() as pool:
            job.pool = pool
            lock = job.lock('named')
            assert lock is pool.get_lock('named')

    @pytest.mark.parametrize(
        'pool_type, dimension, max_jobs',
        [('simple', 'jobs', 1), ('async', 'jobs', 2), ('threads', 'threads', 2), ('processes', 'processes', 2)],
    )
    @pytest.mark.asyncio
    async def test_get_pool(self, pool_type, dimension, max_jobs):
        job = Talker(job_id='a25')
        records = recorded(job)
        async with job.get_pool(pool_type, max_jobs=1_000, resources=Resources(jobs=2, threads=2, processes=2)) as pool:
            # Capped to the resources (a simple pool runs one job at a time anyway)
            assert pool.max_jobs == max_jobs
            assert pool.logger.parent is job.logger
        [warning] = records.messages(logging.WARNING)
        assert f'exceeds granted {dimension}=2' in warning

    @pytest.mark.parametrize('pool_type, max_jobs', [('simple', 1), ('async', 2), ('threads', 3), ('processes', 4)])
    @pytest.mark.asyncio
    async def test_get_pool_of_all_granted(self, pool_type, max_jobs, monkeypatch):
        # Outside a lease, the share is capped to the manager's total, which defaults to the CPU cores
        for field in ('max_jobs', 'max_threads', 'max_processes'):
            monkeypatch.setattr(settings.jobs.resources, field, 8)
        job = Talker(job_id='a25')
        records = recorded(job)
        async with job.get_pool(pool_type, max_jobs=None, resources=Resources(jobs=2, threads=3, processes=4)) as pool:
            assert pool.max_jobs == max_jobs
        assert not records.messages(logging.WARNING)

    def test_get_logger(self):
        logger = ReturnsValue.get_logger(42)
        assert logger.name == '42'
        assert len(logger.handlers) == 1
        with pytest.raises(TypeError, match='Expected a LoggerConfig instance, got dict'):
            ReturnsValue.get_logger('a26', config={'level': 10})

    def test_serialize(self):
        job = ReturnsValue(ValueConfig(value=5), job_id='a27')
        data = job.serialize(as_dict=False)
        assert isinstance(data, JobData)
        assert (data.job_cls, data.job_id) == ('tests.jobs.jobs.helpers.ReturnsValue', 'a27')
        assert data.config['value'] == 5
        assert job.serialize() == data.to_dict()
        assert ReturnsValue(job_id='a27b').serialize()['config'] is None

    @pytest.mark.parametrize('as_dict', [True, False])
    def test_deserialize(self, as_dict):
        job = ReturnsValue(ValueConfig(value=5), job_id='a28')
        job._log_handlers = {'file': JobFileHandlerConfig()}
        job._pool_label = 'SimplePool'
        restored = Job.deserialize(job.serialize(as_dict=as_dict))
        assert type(restored) is ReturnsValue
        assert (restored.job_id, restored.config.value) == ('a28', 5)
        assert isinstance(restored._log_handlers['file'], JobFileHandlerConfig)
        assert restored._pool_label == 'SimplePool'
        assert restored.logger is job.logger

    def test_deserialize_logger_and_no_config(self):
        logger = logging.getLogger('a29_worker')
        restored = Job.deserialize(ReturnsValue(job_id='a29').serialize(), logger=logger)
        assert restored.logger is logger
        assert restored.config is None

    def test_deserialize_something_else(self):
        with pytest.raises(TypeError, match='Expected a JobData instance or dict, got str'):
            Job.deserialize('job')

    @pytest.mark.asyncio
    async def test_create_child(self):
        parent = ReturnsValue(job_id='a30')
        child = parent._create_child(ReturnsValue, ValueConfig(value=1), suffix='x')
        assert (child.job_id, child.logger.name, child.config.value) == ('a30.x', 'a30.x', 1)
        assert child.logger_config is parent.logger_config
        assert child.pool is None
        override = LoggerConfig(handlers=[])
        assert (
            parent._create_child(ReturnsValue, ValueConfig(), suffix=2, logger_config=override).logger_config
            is override
        )

        async with SimplePool() as pool:
            parent.pool = pool
            assert parent._create_child(ReturnsValue, ValueConfig(), suffix=3).pool is pool
            assert parent._create_child(ReturnsValue, ValueConfig(), suffix=4, inherit_pool=False).pool is None
