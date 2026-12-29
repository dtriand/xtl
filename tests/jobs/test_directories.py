import asyncio
import logging
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.conftest import skipif_not_linux
from tests.jobs.helpers import POOLS, Failing, FailsAfterClaim, KeepsDirectory, Talker, claim
from xtl import settings
from xtl.jobs import directories, jobs
from xtl.jobs.config import BatchJobConfig, JobConfig, SteppedJobConfig
from xtl.jobs.directories import DirectoryMode, RunDirectory, check_job_prefix, temporary_directory
from xtl.jobs.exceptions import DependencyError
from xtl.jobs.jobs import HOUSEKEEPING_LOCK, BatchJob, Job, SteppedJob
from xtl.jobs.logging import JobFileHandlerConfig
from xtl.jobs.pools import AsyncPool
from xtl.jobs.provenance import read_record
from xtl.jobs.shells import DefaultShell, Shell
from xtl.jobs.steps import StepSpec
from xtl.nanobragg.jobs.nanobragg import NanoBraggJob
from xtl.scattering.jobs.atsas import DatcmpBatchJob
from xtl.scattering.jobs.compare import SAXSCompareJob
from xtl.scattering.jobs.operations import SAXSSubtractJob
from xtl.shared.directories import create_temp_dir
from xtl_core.system.os.permissions import FilePermissions


class RemovesDirectory(KeepsDirectory):
    _directory_mode = DirectoryMode.TEMPORARY


class WithoutDirectory(Job[JobConfig]):
    """Returns the path of its directory, and whether it was there while the job ran."""

    async def _execute(self):
        return self.directory, self.directory is not None and self.directory.is_dir()


class Steps(SteppedJob[SteppedJobConfig]):
    _job_prefix = 'xtl_test'
    _directory_mode = DirectoryMode.PERMANENT
    _provenance = True
    _steps = (
        StepSpec(name='one', job_cls=KeepsDirectory, config_cls=JobConfig),
        StepSpec(
            name='two',
            job_cls=BatchJob,
            config_cls=BatchJobConfig,
            defaults={'templates': {Shell(DefaultShell().name): 'echo two'}},
        ),
    )


class RunsAnother(Job[JobConfig]):
    """Runs a job that claims a directory, while it holds the pool's default lock."""

    child_cls: type[Job]
    child_config: JobConfig

    async def _execute(self):
        async with self.lock():
            child = self._create_child(self.child_cls, self.child_config, suffix='child')
            return (await child.run()).data


class TestRunDirectory:
    def test_nothing_on_disk_before_the_claim(self, tmp_path):
        run_directory = RunDirectory(parent=tmp_path / 'processed')
        run_directory.to_dict(), run_directory.to_json(), repr(run_directory)
        assert list(tmp_path.iterdir()) == []

    def test_is_not_a_path(self, tmp_path):
        run_directory = RunDirectory(parent=tmp_path)
        with pytest.raises(TypeError, match="Cannot join 'file.txt' to a RunDirectory.*Use the `directory` of the job"):
            run_directory / 'file.txt'
        with pytest.raises(TypeError):
            Path(run_directory)

    @pytest.mark.parametrize('label', ['p21', 'P212121', '1.8A', 'low-res_2', '_'])
    def test_labels(self, tmp_path, label):
        assert RunDirectory(parent=tmp_path, label=label).claim('xtl_test').name == f'xtl_test_run01_{label}'

    @pytest.mark.parametrize(
        'name',
        ['', 'a b', 'a/b', 'a\\b', '..', 'a.', 'a\n', 'é', 'a:b', '*'],
        ids=[
            'empty',
            'space',
            'slash',
            'backslash',
            'parent',
            'dot-at-end',
            'newline',
            'non-ascii',
            'colon',
            'asterisk',
        ],
    )
    def test_bad_names(self, tmp_path, name):
        with pytest.raises(ValueError):
            RunDirectory(parent=tmp_path, label=name)
        with pytest.raises(ValueError):
            RunDirectory(parent=tmp_path).claim(name)
        with pytest.raises(ValueError, match='Job prefixes may have'):
            type('BadPrefix', (Talker,), {'_job_prefix': name})
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize('label', [None, 'p21'])
    def test_round_trip(self, tmp_path, label):
        run_directory = RunDirectory(parent=tmp_path, label=label)
        assert RunDirectory.from_dict(run_directory.to_dict()) == run_directory
        assert RunDirectory.from_json(run_directory.to_json()) == run_directory


class TestClaim:
    def test_creates_the_directory(self, tmp_path):
        directory = RunDirectory(parent=tmp_path / 'a' / 'b').claim('xtl_test')
        assert directory == tmp_path / 'a' / 'b' / 'xtl_test_run01'
        assert directory.is_dir()

    def test_each_claim_is_a_new_run(self, tmp_path):
        run_directory = RunDirectory(parent=tmp_path)
        names = [run_directory.claim('xtl_test').name for _ in range(3)]
        assert names == ['xtl_test_run01', 'xtl_test_run02', 'xtl_test_run03']

    @pytest.mark.parametrize(
        'existing, expected',
        [
            (['xtl_test_run01', 'xtl_test_run04'], 'xtl_test_run05_new'),
            (['xtl_test_run01_a', 'xtl_test_run02_b'], 'xtl_test_run03_new'),
            (['xtl_test_run02_7'], 'xtl_test_run03_new'),
            (['xtl_test_run99'], 'xtl_test_run100_new'),
            (['xtl_test_run99', 'xtl_test_run100'], 'xtl_test_run101_new'),
            (['xtl_other_run07', 'xtl_test_wf_run08', 'my_xtl_test_run09', 'test_run10'], 'xtl_test_run01_new'),
            (['xtl_test_run', 'xtl_test_runs05', 'xtl_test_run06b'], 'xtl_test_run01_new'),
        ],
        ids=['gap', 'labels', 'numeric-label', 'past-99', 'past-100', 'other-jobs', 'not-runs'],
    )
    def test_number(self, tmp_path, existing, expected):
        for name in existing:
            (tmp_path / name).mkdir()
        assert RunDirectory(parent=tmp_path, label='new').claim('xtl_test').name == expected

    def test_prefix_is_not_a_pattern(self, tmp_path):
        (tmp_path / 'xtl_aXb_run05').mkdir()
        assert RunDirectory(parent=tmp_path).claim('xtl_a.b').name == 'xtl_a.b_run01'

    def test_file_with_the_name_of_a_run(self, tmp_path):
        (tmp_path / 'xtl_test_run01').touch()
        assert RunDirectory(parent=tmp_path).claim('xtl_test').name == 'xtl_test_run02'

    def test_parent_is_a_file(self, tmp_path):
        (tmp_path / 'file').touch()
        with pytest.raises(OSError):
            RunDirectory(parent=tmp_path / 'file').claim('xtl_test')

    def test_name_taken_but_not_listed(self, tmp_path, monkeypatch):
        # Another run made its directory after the listing, or a network disk doesn't show it yet
        (tmp_path / 'xtl_test_run01').mkdir()
        (tmp_path / 'xtl_test_run02').mkdir()
        monkeypatch.setattr(directories.os, 'listdir', lambda path: [])
        assert RunDirectory(parent=tmp_path).claim('xtl_test').name == 'xtl_test_run03'

    def test_gives_way_to_the_same_number(self, tmp_path, monkeypatch):
        # Another label gets number 1 between the listing and the claim
        listdir, calls = os.listdir, []

        def listdir_with_other(path):
            names = listdir(path)
            if not calls:
                (tmp_path / 'xtl_test_run01_other').mkdir()
            calls.append(names)
            return names

        monkeypatch.setattr(directories.os, 'listdir', listdir_with_other)
        directory = RunDirectory(parent=tmp_path, label='mine').claim('xtl_test')
        assert directory.name == 'xtl_test_run02_mine'
        assert sorted(listdir(tmp_path)) == ['xtl_test_run01_other', 'xtl_test_run02_mine']

    def test_gives_up(self, tmp_path, monkeypatch):
        # The listing always shows another run with the number just claimed
        monkeypatch.setattr(directories.time, 'sleep', lambda seconds: None)
        monkeypatch.setattr(RunDirectory, '_runs', lambda self, prefix: {'other': len(os.listdir(self.parent))})
        with pytest.raises(FileExistsError, match='Could not claim'):
            RunDirectory(parent=tmp_path).claim('xtl_test')
        assert list(tmp_path.iterdir()) == []

    @pytest.fixture
    def chmods(self, monkeypatch):
        """The ``chmod()`` calls on paths, with permission updates on, as on POSIX."""
        calls = []
        monkeypatch.setattr(directories, 'OS_POSIX', True)
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        monkeypatch.setattr(directories.Path, 'chmod', lambda path, mode, **kwargs: calls.append((path, mode)))
        return calls

    def test_permissions(self, tmp_path, chmods):
        run_directory = RunDirectory(parent=tmp_path / 'a' / 'b')
        mode = settings.jobs.permissions.directories.decimal
        first = run_directory.claim('xtl_test')
        # Deepest first, so that permissions without `x` don't lock the job out of the rest
        assert chmods == [(first, mode), (tmp_path / 'a' / 'b', mode), (tmp_path / 'a', mode)]
        # The parents exist by now, and keep their own
        chmods.clear()
        second = run_directory.claim('xtl_test')
        assert chmods == [(second, mode)]

    def test_permissions_not_updated(self, tmp_path, chmods, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', False)
        assert RunDirectory(parent=tmp_path / 'a').claim('xtl_test').is_dir()
        assert chmods == []

    def test_permissions_that_cannot_be_set(self, tmp_path, chmods, monkeypatch):
        def fails(path, mode, **kwargs):
            raise PermissionError('not allowed')

        monkeypatch.setattr(directories.Path, 'chmod', fails)
        messages = []
        monkeypatch.setattr(directories.logger, 'warning', lambda msg, *args: messages.append(msg % args))
        directory = RunDirectory(parent=tmp_path).claim('xtl_test')
        assert directory.is_dir()
        assert messages == [f'Failed to set the permissions of {directory}: not allowed']

    @skipif_not_linux
    def test_permissions_on_disk(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        # Wider than what the usual umask (022) lets through
        monkeypatch.setattr(settings.jobs.permissions, 'directories', FilePermissions(0o770))
        directory = RunDirectory(parent=tmp_path / 'a').claim('xtl_test')
        for path in (directory, tmp_path / 'a'):
            assert path.stat().st_mode & 0o777 == 0o770

    @pytest.mark.parametrize('executor', [ThreadPoolExecutor, ProcessPoolExecutor], ids=['threads', 'processes'])
    @pytest.mark.parametrize('labelled', [False, True], ids=['no-labels', 'labels'])
    def test_many_at_once(self, tmp_path, executor, labelled):
        runs = [RunDirectory(parent=tmp_path, label=f'l{i}' if labelled else None) for i in range(24)]
        with executor(max_workers=8) as pool:
            claimed = list(pool.map(claim, runs))
        # No two runs share a directory, or a number; those that gave way left nothing
        assert sorted(claimed) == sorted(tmp_path.iterdir())
        numbers = {directory.name.split('_')[2] for directory in claimed}
        assert len(numbers) == len(runs)


class TestClaimByJobs:
    @pytest.fixture
    def run_directory(self, tmp_path):
        return RunDirectory(parent=tmp_path / 'processed', label='p21')

    @pytest.fixture
    def first(self, run_directory):
        """The directory of the first run."""
        return run_directory.parent / 'xtl_test_run01_p21'

    @pytest.mark.asyncio
    async def test_job_claims_when_it_runs(self, run_directory, first):
        config = JobConfig(job_directory=run_directory)
        job = KeepsDirectory(config, job_id='d1')
        assert job.directory is None
        assert not run_directory.parent.exists()
        results = await job.run()
        assert results.success
        assert results.data == job.directory == job.config.job_directory == first
        assert (first / 'output.txt').is_file()
        # The configuration that the job was given is as it was, for another run
        assert config.job_directory == run_directory
        assert (await KeepsDirectory(config, job_id='d2').run()).data.name == 'xtl_test_run02_p21'

    def test_directory_of_other_jobs(self, tmp_path):
        assert KeepsDirectory(job_id='d3').directory is None
        assert RemovesDirectory(JobConfig(), job_id='d4').directory is None
        assert KeepsDirectory(JobConfig(job_directory=tmp_path / 'a'), job_id='d5').directory == tmp_path / 'a'

    @pytest.mark.asyncio
    async def test_claim_before_the_run(self, run_directory, first):
        # As a pool of cluster jobs does on submission
        job = KeepsDirectory(JobConfig(job_directory=run_directory), job_id='d6')
        assert await job.claim_directory() == first
        assert await job.claim_directory() == first
        assert (await job.run()).data == first
        assert list(first.parent.iterdir()) == [first]

    @pytest.mark.asyncio
    async def test_claim_without_a_run_directory(self, tmp_path):
        assert await KeepsDirectory(job_id='d7').claim_directory() is None
        job = KeepsDirectory(JobConfig(job_directory=tmp_path / 'a'), job_id='d8')
        assert await job.claim_directory() == tmp_path / 'a'
        assert not (tmp_path / 'a').exists()

    @pytest.mark.asyncio
    async def test_log_file_in_the_directory(self, run_directory, first):
        config = JobConfig(job_directory=run_directory, log_handlers={'file': JobFileHandlerConfig()})
        job = KeepsDirectory(config, job_id='d9')
        job.logger.setLevel(logging.DEBUG)
        assert (await job.run()).success
        assert 'Launching job' in (first / 'xtl.log').read_text()
        assert list(first.parent.iterdir()) == [first]

    @pytest.mark.asyncio
    async def test_removed_on_success_unless_kept(self, run_directory):
        assert (await RemovesDirectory(JobConfig(job_directory=run_directory), job_id='d10').run()).success
        # The parent is for other runs too, and stays
        assert list(run_directory.parent.iterdir()) == []

    @pytest.mark.asyncio
    async def test_kept_after_a_failure(self, run_directory, first):
        assert not (await FailsAfterClaim(JobConfig(job_directory=run_directory), job_id='d11').run()).success
        assert (first / 'output.txt').is_file()

    @pytest.mark.asyncio
    async def test_missing_dependency_uses_no_number(self, run_directory, monkeypatch):
        async def missing(self):
            raise DependencyError('not found')

        monkeypatch.setattr(Job, '_check_dependencies', missing)
        config = JobConfig(job_directory=run_directory, log_handlers={'file': JobFileHandlerConfig()})
        job = KeepsDirectory(config, job_id='d12')
        results = await job.run()
        assert isinstance(results.error, DependencyError)
        assert job.directory is None
        assert not run_directory.parent.exists()

    @pytest.mark.asyncio
    async def test_failed_claim_fails_the_job(self, tmp_path):
        (tmp_path / 'file').touch()
        run_directory = RunDirectory(parent=tmp_path / 'file')
        results = await KeepsDirectory(JobConfig(job_directory=run_directory), job_id='d13').run()
        assert isinstance(results.error, OSError)

    @pytest.mark.asyncio
    async def test_steps_and_record(self, run_directory, first):
        config = SteppedJobConfig(job_directory=run_directory)
        assert (await Steps(config, job_id='d14').run()).success
        assert (first / '1_one' / 'output.txt').is_file()
        assert (first / '2_two' / 'batch_job.stdout.log').read_text().strip() == 'two'
        # The record names the directory, not how it was claimed
        record = read_record(first)
        assert (record.status, record.job['config']['job_directory']) == ('succeeded', str(first))

    @pytest.mark.parametrize('pool_cls', POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_pools(self, run_directory, pool_cls):
        config = JobConfig(job_directory=run_directory)
        async with pool_cls(max_jobs=4) as pool:
            pool.submit(KeepsDirectory, configs=[config] * 6)
            results = await pool.launch()
        assert [r.error for r in results] == [None] * 6
        # One at a time, so without gaps
        names = [f'xtl_test_run{i:02d}_p21' for i in range(1, 7)]
        assert sorted(r.data.name for r in results) == names
        assert sorted(p.name for p in run_directory.parent.iterdir()) == names

        # Also from workers, where the job is a copy of the one submitted
        assert [r.job_directory for r in results] == [r.data for r in results]

    @pytest.mark.parametrize('pool_cls', POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_results_of_failed_jobs_name_the_directory(self, run_directory, first, pool_cls):
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(FailsAfterClaim, configs=JobConfig(job_directory=run_directory))
            (results,) = await pool.launch()
        assert not results.success
        assert results.job_directory == first

    @pytest.mark.asyncio
    async def test_results_without_a_directory(self, tmp_path, run_directory):
        # None given, a path that the job doesn't create, and a directory removed on success
        configs = [JobConfig(), JobConfig(job_directory=tmp_path / 'a'), JobConfig(job_directory=run_directory)]
        for config in configs:
            results = await Talker(config).run()
            assert results.success and results.job_directory is None

    @pytest.mark.parametrize('keep', [True, False], ids=['kept', 'removed'])
    @pytest.mark.asyncio
    async def test_results_of_steps(self, run_directory, first, keep):
        # The first step keeps its directory either way, unless it goes with the directory of the whole job
        job = Steps(SteppedJobConfig(job_directory=run_directory), job_id='d17')
        job._directory_mode = DirectoryMode.PERMANENT if keep else DirectoryMode.TEMPORARY
        results = await job.run()
        assert results.success
        directories = [results.job_directory, *(step.job_directory for step in results.steps.values())]
        assert directories == ([first, first / '1_one', first / '2_two'] if keep else [None, None, None])

    @pytest.mark.asyncio
    async def test_waits_for_the_pool_lock(self, run_directory):
        async with AsyncPool(max_jobs=1) as pool:
            job = KeepsDirectory(JobConfig(job_directory=run_directory), job_id='d15')
            job.pool = pool
            async with pool.get_lock(HOUSEKEEPING_LOCK):
                task = asyncio.create_task(job.run())
                await asyncio.sleep(0.05)
                assert not run_directory.parent.exists()
                # A job that is cancelled while it waits has created nothing
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        assert not run_directory.parent.exists()

    @pytest.mark.parametrize('child_cls', [RemovesDirectory, KeepsDirectory], ids=['removed', 'kept'])
    @pytest.mark.asyncio
    async def test_housekeeping_inside_the_default_lock(self, run_directory, first, child_cls, monkeypatch):
        # The inner job claims its directory, and then deletes it or sets its permissions
        updated = []
        monkeypatch.setattr(jobs, 'OS_POSIX', True)
        monkeypatch.setattr(jobs, 'chmod_recursively', lambda path, **kwargs: updated.append(path))
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        async with AsyncPool(max_jobs=1) as pool:
            job = RunsAnother(job_id='d16')
            job.child_cls = child_cls
            job.child_config = JobConfig(job_directory=run_directory)
            job.pool = pool
            assert (await asyncio.wait_for(job.run(), timeout=10)).data == first
        assert (first.exists(), updated) == ((True, [first]) if child_cls is KeepsDirectory else (False, []))


class TestDirectoryModes:
    """What a job does with its directory, given one or not, by its ``_directory_mode``."""

    @pytest.fixture
    def temp(self, tmp_path, monkeypatch):
        """xtl's temporary directory, empty."""
        path = tmp_path / 'temp'
        path.mkdir()
        monkeypatch.setattr(tempfile, 'tempdir', str(path))
        return create_temp_dir()

    def test_defaults(self):
        jobs_ = (Job, BatchJob, SteppedJob)
        assert [(j._job_prefix, j._directory_mode) for j in jobs_] == [
            ('xtl_job', 'none'),
            ('xtl_batch', 'temporary'),
            ('xtl_stepped', 'none'),
        ]

    @pytest.mark.parametrize(
        'module, name, prefix',
        [
            ('xtl.scattering.jobs.compare', 'SAXSCompareJob', 'xtl_saxs_compare'),
            ('other_package.jobs', 'MergeFrames', 'other_package_merge_frames'),
            ('module', 'JobsOfJob', 'module_jobs_of'),
            ('xtl.jobs.jobs', 'Job', 'xtl_job'),
            ('__main__', 'MyJob', 'my'),
            ('__mp_main__', 'MyJob', 'my'),
            ('_private.jobs', '_HiddenJob', 'private_hidden'),
            ('xtl', 'Bézier', 'xtl_bzier'),
            ('__main__', '_', 'job'),
        ],
    )
    def test_default_prefix(self, module, name, prefix):
        job_cls = type(name, (Talker,), {'__module__': module})
        assert job_cls._job_prefix == prefix
        assert check_job_prefix(prefix) == prefix

    def test_prefix_that_is_set_is_inherited(self):
        class NamedJob(Talker):
            _job_prefix = 'mine'

        class InheritsJob(NamedJob): ...

        class RenamedJob(InheritsJob):
            _job_prefix = 'other'

        assert (InheritsJob._job_prefix, RenamedJob._job_prefix) == ('mine', 'other')

        # One that follows from the name isn't
        class UnnamedJob(Talker): ...

        class OtherJob(UnnamedJob): ...

        assert (UnnamedJob._job_prefix, OtherJob._job_prefix) == ('tests_unnamed', 'tests_other')

    @staticmethod
    def stepped(*job_classes, base=SteppedJob, **attributes):
        """A stepped job class with these jobs as its steps."""
        steps = tuple(
            StepSpec(name=f's{i}', job_cls=job_cls, config_cls=job_cls._config_class)
            for i, job_cls in enumerate(job_classes)
        )
        return type('Stepped', (base,), {'_steps': steps, **attributes})

    def test_mode_of_a_stepped_job_follows_from_its_steps(self):
        assert self.stepped(Talker, Talker)._directory_mode is DirectoryMode.NONE
        assert self.stepped(BatchJob, Talker)._directory_mode is DirectoryMode.TEMPORARY
        assert self.stepped(BatchJob, KeepsDirectory, Talker)._directory_mode is DirectoryMode.PERMANENT
        # Also through steps that are stepped jobs themselves
        assert self.stepped(self.stepped(BatchJob))._directory_mode is DirectoryMode.TEMPORARY

    def test_mode_of_a_stepped_job_that_sets_its_own(self):
        kept = self.stepped(Talker, _directory_mode=DirectoryMode.PERMANENT)
        assert kept._directory_mode is DirectoryMode.PERMANENT
        assert self.stepped(KeepsDirectory, _directory_mode='temporary')._directory_mode is DirectoryMode.TEMPORARY
        # Classes that inherit from it keep the mode, with other steps too; otherwise it follows from the new steps
        assert self.stepped(BatchJob, base=kept)._directory_mode is DirectoryMode.PERMANENT
        assert self.stepped(BatchJob, base=self.stepped(Talker))._directory_mode is DirectoryMode.TEMPORARY
        assert self.stepped(Talker, base=self.stepped(BatchJob))._directory_mode is DirectoryMode.NONE

    def test_jobs_in_xtl(self):
        jobs_ = (SAXSCompareJob, SAXSSubtractJob, DatcmpBatchJob, NanoBraggJob)
        assert [(j._job_prefix, j._directory_mode) for j in jobs_] == [
            ('xtl_saxs_compare', 'temporary'),
            ('xtl_saxs_subtract', 'temporary'),
            ('xtl_atsas', 'temporary'),
            ('xtl_nanobragg', 'permanent'),
        ]

    @pytest.mark.asyncio
    async def test_steps_that_need_no_directory(self, temp):
        results = await self.stepped(WithoutDirectory, Failing)(SteppedJobConfig(), job_id='m13').run()
        assert results.steps['s0'].data == (None, False)
        assert not results.success
        assert results.job_directory is None and list(temp.iterdir()) == []

    def test_unknown_mode(self):
        with pytest.raises(ValueError, match='sometimes'):
            type('BadMode', (Talker,), {'_directory_mode': 'sometimes'})
        assert type('AsText', (Talker,), {'_directory_mode': 'temporary'})._directory_mode is DirectoryMode.TEMPORARY

    def test_temporary_directory(self, temp):
        first, second = temporary_directory('xtl_test'), temporary_directory('xtl_test')
        assert first.parent == temp and first.name.startswith('xtl_test_')
        assert first != second
        assert list(temp.iterdir()) == []

    @pytest.mark.asyncio
    async def test_none(self, tmp_path, temp):
        assert (await WithoutDirectory(JobConfig(), job_id='m1').run()).data == (None, False)
        # One that is given isn't created for the job
        config = JobConfig(job_directory=tmp_path / 'a')
        assert (await WithoutDirectory(config, job_id='m2').run()).data == (tmp_path / 'a', False)
        assert list(temp.iterdir()) == []

    @pytest.mark.asyncio
    async def test_temporary(self, temp):
        config = JobConfig()
        job = RemovesDirectory(config, job_id='m3')
        results = await job.run()
        assert results.success
        assert results.data == job.directory
        assert results.data.parent == temp and results.data.name.startswith('xtl_test_')
        # Deleted after the run, and the configuration can be used for another
        assert results.job_directory is None and list(temp.iterdir()) == []
        assert config.job_directory is None
        assert (await RemovesDirectory(config, job_id='m4').run()).data != results.data

    @pytest.mark.parametrize('pool_cls', POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_temporary_after_a_failure(self, temp, pool_cls):
        async with pool_cls(max_jobs=2) as pool:
            pool.submit(FailsAfterClaim, configs=[JobConfig()] * 2)
            results = await pool.launch()
        directories = [r.job_directory for r in results]
        assert all((d / 'output.txt').is_file() for d in directories)
        assert len(set(directories)) == 2
        for directory in directories:
            shutil.rmtree(directory)

    @pytest.mark.asyncio
    async def test_temporary_with_a_log_file(self, temp):
        config = JobConfig(log_handlers={'file': JobFileHandlerConfig()})
        results = await FailsAfterClaim(config, job_id='m5').run()
        assert 'boom' in (results.job_directory / 'xtl.log').read_text()

    @pytest.mark.asyncio
    async def test_temporary_claimed_before_the_run(self, temp):
        job = RemovesDirectory(JobConfig(), job_id='m6')
        directory = await job.claim_directory()
        assert not directory.exists()
        assert await job.claim_directory() == directory
        assert (await job.run()).data == directory
        assert list(temp.iterdir()) == []

    @pytest.mark.asyncio
    async def test_temporary_missing_dependency_creates_nothing(self, temp, monkeypatch):
        async def missing(self):
            raise DependencyError('not found')

        monkeypatch.setattr(Job, '_check_dependencies', missing)
        results = await RemovesDirectory(JobConfig(), job_id='m7').run()
        assert isinstance(results.error, DependencyError)
        assert results.job_directory is None and list(temp.iterdir()) == []

    @pytest.mark.asyncio
    async def test_temporary_directory_that_cannot_be_used(self, monkeypatch):
        """It's an error of the job, like any other."""

        def refuse():
            raise PermissionError('not safe to use')

        monkeypatch.setattr('xtl.jobs.directories.create_temp_dir', refuse)
        results = await RemovesDirectory(JobConfig(), job_id='m14').run()
        assert isinstance(results.error, PermissionError)
        assert results.job_directory is None

    @pytest.mark.asyncio
    async def test_temporary_shared_by_steps(self, temp):
        job = Steps(SteppedJobConfig(job_directory=temp / 'unused'), job_id='m8')
        job._directory_mode = DirectoryMode.TEMPORARY
        job.configure(SteppedJobConfig())
        results = await job.run()
        assert results.success
        directory = results.steps['one'].data.parent
        assert directory.parent == temp and directory.name.startswith('xtl_test_')
        assert job.directory == directory
        assert list(temp.iterdir()) == []

    @pytest.mark.asyncio
    async def test_permanent_needs_a_directory(self, tmp_path, temp):
        for create in (
            lambda: KeepsDirectory(JobConfig(), job_id='m9'),
            lambda: KeepsDirectory(job_id='m10').configure(JobConfig()),
        ):
            with pytest.raises(ValueError, match='KeepsDirectory keeps its output.*must set `job_directory`'):
                create()
        # A job that was never configured fails when it runs
        results = await KeepsDirectory(job_id='m11').run()
        assert isinstance(results.error, ValueError) and 'must set `job_directory`' in str(results.error)
        assert list(temp.iterdir()) == []

    @pytest.mark.parametrize('pool_cls', POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_permanent_needs_a_directory_in_pools(self, temp, pool_cls):
        async with pool_cls(max_jobs=1) as pool:
            with pytest.raises(ValueError, match='must set `job_directory`'):
                pool.submit(KeepsDirectory, configs=JobConfig())

    @pytest.mark.parametrize('mode', [DirectoryMode.PERMANENT, DirectoryMode.TEMPORARY])
    @pytest.mark.asyncio
    async def test_steps_without_a_directory_get_none(self, tmp_path, mode):
        # Also in a job that keeps its directory: only what its steps create stays
        class OneStep(SteppedJob[SteppedJobConfig]):
            _directory_mode = mode
            _steps = (StepSpec(name='only', job_cls=WithoutDirectory, config_cls=JobConfig),)

        results = await OneStep(SteppedJobConfig(job_directory=tmp_path / 'job'), job_id='m12').run()
        assert results.steps['only'].data == (tmp_path / 'job' / '1_only', False)
        assert (tmp_path / 'job').exists() is (mode is DirectoryMode.PERMANENT)
