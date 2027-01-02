"""
Tests for recording the runs of jobs: what goes in their records, and how the records link up.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import ClassVar

import pytest

from tests.jobs.helpers import until
from tests.jobs.jobs.helpers import recorded
from tests.jobs.provenance.helpers import (
    Copies,
    CopyConfig,
    TwoCopies,
    TwoCopiesConfig,
    TwoCopiesDeclared,
    copy_config,
)
from xtl.jobs.config import BatchJobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.exceptions import JobFailedError
from xtl.jobs.jobs import BatchJob, Job
from xtl.jobs.pools import MultiprocessPool
from xtl.jobs.provenance import (
    RECORD_NAME,
    ArtifactRef,
    JobRun,
    JobSummary,
    Outcome,
    artifact,
    read_record,
    recorder,
)
from xtl.jobs.provenance.runs import SUMMARY_NAME
from xtl.jobs.shells import DefaultShell, Shell
from xtl_core.options import Option


class Unrecorded(Copies):
    _provenance = False


class FailsAfterCopying(Copies):
    """Fails (or is cancelled) once it has written the copy; its metrics don't need the result."""

    error: BaseException = ValueError('too late')

    async def _execute(self):
        await super()._execute()
        raise self.error

    def _provenance_metrics(self, result) -> dict:
        return {'result': str(result)}


class CancelledAfterCopying(FailsAfterCopying):
    error = asyncio.CancelledError()


class NeedsTheResult(FailsAfterCopying):
    """Its outputs can't be told without the result."""

    def _provenance_outputs(self, result) -> list[ArtifactRef]:
        return [artifact(result.path, 'text.copy')]


class NeedsTheResultForMetrics(FailsAfterCopying):
    def _provenance_metrics(self, result) -> dict:
        return {'bytes': result.size}


class BrokenHook(Copies):
    """Succeeds, but can't tell its outputs."""

    def _provenance_outputs(self, result) -> list[ArtifactRef]:
        raise RuntimeError('broken hook')


class DeclaresOldFile(Copies):
    """Declares a file that it doesn't write, next to the copy."""

    def _provenance_outputs(self, result) -> list[ArtifactRef]:
        return [artifact(self.config.target.with_name('old.txt'), 'text')] + super()._provenance_outputs(result)


class FailsWithOldFile(DeclaresOldFile, FailsAfterCopying):
    pass


class HasVersions(Copies):
    def _provenance_versions(self, result) -> dict[str, str | None]:
        return {'copier': '1.2', 'unknown': None}


class FailsWithVersions(HasVersions, FailsAfterCopying):
    pass


class CancelledWithVersions(HasVersions, CancelledAfterCopying):
    pass


class BrokenVersions(Copies):
    def _provenance_versions(self, result) -> dict[str, str | None]:
        raise RuntimeError('no version')


class FailsWithBrokenVersions(BrokenVersions, FailsAfterCopying):
    pass


class DeclaresTooMuch(Copies):
    def _provenance_outputs(self, result) -> list[ArtifactRef]:
        return [artifact(self.config.target.with_name('missing.txt'), 'text')] + super()._provenance_outputs(result)


class Temporary(Copies):
    """Records its run if it's given a directory, but doesn't keep it."""

    _directory_mode = DirectoryMode.NONE


class RunsInAPool(Job[CopyConfig]):
    """Runs a Copies job in a pool of its own."""

    _provenance = True
    _directory_mode = DirectoryMode.PERMANENT

    async def _execute(self):
        config = CopyConfig(
            job_directory=self.config.job_directory / 'child', source=self.config.source, target=self.config.target
        )
        async with self.get_pool('async') as pool:
            pool.submit(Copies, configs=[config])
            (result,) = await pool.launch()
        return result.success


class RecordedBatch(BatchJob[BatchJobConfig]):
    _provenance = True
    _directory_mode = DirectoryMode.PERMANENT


class Local:
    @staticmethod
    def job_cls() -> type[Job]:
        class Defined(Copies):
            pass

        return Defined


class TestRunRecorder:
    @pytest.mark.asyncio
    async def test_not_by_default(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        assert (await Unrecorded(config).run()).success
        assert not (config.job_directory / RECORD_NAME).exists()

    @pytest.mark.asyncio
    async def test_success(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        job = Copies(config, job_id='copy')
        assert (await job.run()).success
        record = read_record(config.job_directory)
        assert record.status == 'succeeded'
        assert (record.kind, record.parent_id, record.slug) == ('run', None, 'Copies')
        assert record.started <= record.finished
        assert record.error is None
        assert record.job['job_cls'] == 'tests.jobs.provenance.helpers.Copies'
        assert record.job['job_id'] == 'copy'
        assert [(ref.role, ref.path) for ref in record.inputs] == [('text', source.resolve())]
        assert [(ref.role, ref.path) for ref in record.outputs] == [('text.copy', config.target.resolve())]
        assert record.outputs[0].sha256 == record.inputs[0].sha256
        assert record.metrics == {'bytes': 9}
        assert record.env['xtl'] and record.env['python'] and record.env['host'] is not None

    @pytest.mark.asyncio
    async def test_command_in_a_worker_process(self, tmp_path, source, monkeypatch):
        """It's the command that the user typed, not that of the worker."""
        monkeypatch.setattr(sys, 'argv', ['/opt/bin/xtl.copy', 'a b'])
        config = copy_config(tmp_path, source)
        async with MultiprocessPool(max_jobs=1) as pool:
            pool.submit(Copies, configs=[config])
            (result,) = await pool.launch()
        assert result.success
        env = read_record(config.job_directory).env
        assert env['pid'] != os.getpid()
        assert (env['command'], env['cwd']) == (['xtl.copy', 'a b'], os.getcwd())

    @pytest.mark.asyncio
    async def test_is_json(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        await Copies(config).run()
        data = json.loads((config.job_directory / RECORD_NAME).read_text(encoding='utf-8'))
        assert data['schema_version'] == 1
        assert data['job']['config']['source'] == str(source)
        assert not list(config.job_directory.glob('*.tmp'))

    @pytest.mark.asyncio
    async def test_rerun_from_the_record(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        await Copies(config).run()
        config.target.unlink()
        job = Job.deserialize(read_record(config.job_directory).job)
        assert isinstance(job, Copies)
        assert (await job.run()).success
        assert config.target.read_text(encoding='utf-8') == 'some text'

    @pytest.mark.asyncio
    async def test_unique_run_ids(self, tmp_path, source):
        ids = set()
        for name in ('a', 'b'):
            config = copy_config(tmp_path, source, name)
            await Copies(config, job_id='same').run()
            ids.add(read_record(config.job_directory).run_id)
        assert len(ids) == 2

    @pytest.mark.asyncio
    async def test_failure(self, tmp_path, source):
        config = copy_config(tmp_path, source, should_fail=True)
        assert not (await Copies(config).run()).success
        record = read_record(config.job_directory)
        assert record.status == 'failed'
        assert (record.error.type, record.error.message) == ('builtins.ValueError', 'boom')
        assert record.outputs == [] and record.metrics == {}
        assert len(record.inputs) == 1

    @pytest.mark.asyncio
    async def test_without_job_directory(self, tmp_path, source):
        config = CopyConfig(source=source, target=tmp_path / 'copy.txt')
        assert (await Temporary(config).run()).success
        assert not list(tmp_path.rglob(RECORD_NAME))

    @pytest.mark.asyncio
    async def test_goes_with_a_temporary_directory(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        assert (await Temporary(config).run()).success
        assert not config.job_directory.exists()

    @pytest.mark.asyncio
    async def test_unwritable_record_doesnt_fail_the_job(self, tmp_path, source, monkeypatch):
        def fails(*args):
            raise OSError('disk full')

        monkeypatch.setattr(recorder, 'write_record', fails)
        config = copy_config(tmp_path, source)
        assert (await Copies(config).run()).success
        assert not (config.job_directory / RECORD_NAME).exists()

    @pytest.mark.asyncio
    async def test_unserializable_job_still_runs(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        assert (await Local.job_cls()(config).run()).success
        record = read_record(config.job_directory)
        assert record.status == 'succeeded' and record.job is None


class TestFailedRuns:
    @pytest.mark.asyncio
    async def test_outputs_and_metrics(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        assert not (await FailsAfterCopying(config).run()).success
        record = read_record(config.job_directory)
        assert record.status == 'failed' and record.error.message == 'too late'
        assert [(ref.role, ref.path) for ref in record.outputs] == [('text.copy', config.target.resolve())]
        assert record.metrics == {'result': 'None'}

    @pytest.mark.asyncio
    async def test_not_after_a_cancellation(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        with pytest.raises(asyncio.CancelledError):
            await CancelledAfterCopying(config).run()
        assert config.target.exists()
        record = read_record(config.job_directory)
        assert record.status == 'cancelled'
        assert record.outputs == [] and record.metrics == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'job_cls, outputs, metrics', [(NeedsTheResult, 0, {'result': 'None'}), (NeedsTheResultForMetrics, 1, {})]
    )
    async def test_hook_that_needs_the_result(self, tmp_path, source, caplog, job_cls, outputs, metrics):
        config = copy_config(tmp_path, source)
        job = job_cls(config)
        job.logger.addHandler(caplog.handler)
        job.logger.setLevel(logging.DEBUG)
        result = await job.run()
        assert str(result.error) == 'too late'
        record = read_record(config.job_directory)
        assert record.error.message == 'too late'
        assert len(record.outputs) == outputs and record.metrics == metrics
        levels = {r.levelno for r in caplog.records if r.getMessage().startswith('Could not')}
        assert levels == {logging.DEBUG}

    @pytest.mark.asyncio
    async def test_broken_hook_is_reported_after_a_success(self, tmp_path, source, caplog):
        config = copy_config(tmp_path, source)
        job = BrokenHook(config)
        job.logger.addHandler(caplog.handler)
        assert (await job.run()).success
        record = read_record(config.job_directory)
        assert record.outputs == [] and record.metrics == {'bytes': 9}
        levels = {r.levelno for r in caplog.records if 'broken hook' in r.getMessage()}
        assert levels == {logging.WARNING}

    @pytest.mark.asyncio
    async def test_missing_outputs_are_left_out(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        assert (await DeclaresTooMuch(config).run()).success
        assert [ref.path for ref in read_record(config.job_directory).outputs] == [config.target.resolve()]

    @pytest.mark.asyncio
    @pytest.mark.parametrize('fails, listed', [(True, False), (False, True)])
    async def test_files_of_earlier_runs(self, tmp_path, source, fails, listed):
        # Only a failed run may not have written its outputs
        config = copy_config(tmp_path, source)
        old = config.target.with_name('old.txt')
        old.write_text('from an earlier run', encoding='utf-8')
        os.utime(old, (1e9, 1e9))
        job_cls = FailsWithOldFile if fails else DeclaresOldFile
        assert (await job_cls(config).run()).success is not fails
        names = [ref.path.name for ref in read_record(config.job_directory).outputs]
        assert names == (['old.txt'] if listed else []) + [config.target.name]

    @pytest.mark.asyncio
    async def test_old_directories_are_kept(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        old = config.target.with_name('old.txt')
        old.mkdir()
        os.utime(old, (1e9, 1e9))
        await FailsWithOldFile(config).run()
        assert len(read_record(config.job_directory).outputs) == 2

    @pytest.mark.asyncio
    async def test_named_by_the_runs_that_read_its_files(self, tmp_path, source):
        failed = copy_config(tmp_path, source, 'failed')
        await FailsAfterCopying(failed).run()
        reader = CopyConfig(job_directory=tmp_path / 'reader', source=failed.target, target=tmp_path / 'r.txt')
        await Copies(reader).run()
        assert read_record(reader.job_directory).inputs[0].produced_by == read_record(failed.job_directory).run_id

    @pytest.mark.asyncio
    async def test_failed_step(self, tmp_path, source):
        # The stepped job's own code doesn't raise, but its record says that it failed, and why
        directory = tmp_path / 'stepped'
        config = TwoCopiesConfig(job_directory=directory, source=source, steps={'second': {'should_fail': True}})
        assert not (await TwoCopies(config).run()).success
        for record in (read_record(directory), read_record(directory / '2_second')):
            assert (record.status, record.error.message) == ('failed', 'boom')
        assert read_record(directory / '1_first').status == 'succeeded'


class TestVersions:
    @pytest.mark.asyncio
    async def test_none_by_default(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        await Copies(config).run()
        assert 'dependencies' not in read_record(config.job_directory).env

    @pytest.mark.asyncio
    async def test_known_versions(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        await HasVersions(config).run()
        env = read_record(config.job_directory).env
        assert env['dependencies'] == {'copier': '1.2'}
        assert env['python'] and env['xtl']

    @pytest.mark.asyncio
    async def test_after_a_failure(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        assert not (await FailsWithVersions(config).run()).success
        assert read_record(config.job_directory).env['dependencies'] == {'copier': '1.2'}

    @pytest.mark.asyncio
    async def test_not_after_a_cancellation(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        with pytest.raises(asyncio.CancelledError):
            await CancelledWithVersions(config).run()
        assert 'dependencies' not in read_record(config.job_directory).env

    @pytest.mark.asyncio
    @pytest.mark.parametrize('fails, level', [(False, logging.WARNING), (True, logging.DEBUG)])
    async def test_error_in_the_hook(self, tmp_path, source, caplog, fails, level):
        config = copy_config(tmp_path, source)
        job = (FailsWithBrokenVersions if fails else BrokenVersions)(config)
        job.logger.addHandler(caplog.handler)
        job.logger.setLevel(logging.DEBUG)
        assert (await job.run()).success is not fails
        record = read_record(config.job_directory)
        assert 'dependencies' not in record.env
        assert len(record.outputs) == 1 and record.metrics
        assert {r.levelno for r in caplog.records if 'no version' in r.getMessage()} == {level}


class TestLinks:
    @pytest.mark.asyncio
    async def test_produced_by(self, tmp_path, source):
        first = copy_config(tmp_path, source, 'first')
        await Copies(first).run()
        second = CopyConfig(job_directory=tmp_path / 'second', source=first.target, target=tmp_path / 'second.txt')
        await Copies(second).run()
        produced = read_record(first.job_directory)
        assert read_record(second.job_directory).inputs[0].produced_by == produced.run_id
        assert produced.inputs[0].produced_by is None

    @pytest.mark.asyncio
    async def test_changed_file_has_no_producer(self, tmp_path, source):
        first = copy_config(tmp_path, source, 'first')
        await Copies(first).run()
        first.target.write_text('changed since', encoding='utf-8')
        second = CopyConfig(job_directory=tmp_path / 'second', source=first.target, target=tmp_path / 'second.txt')
        await Copies(second).run()
        assert read_record(second.job_directory).inputs[0].produced_by is None

    @pytest.mark.asyncio
    async def test_steps(self, tmp_path, source):
        directory = tmp_path / 'stepped'
        assert (await TwoCopies(TwoCopiesConfig(job_directory=directory, source=source)).run()).success
        parent = read_record(directory)
        first, second = read_record(directory / '1_first'), read_record(directory / '2_second')
        assert (first.kind, first.parent_id, first.slug) == ('step', parent.run_id, 'Plain')
        assert (second.kind, second.parent_id) == ('step', parent.run_id)
        assert parent.kind == 'run' and parent.parent_id is None
        # The first step's copy isn't one of its declared outputs, so the second can't name its producer
        assert second.inputs[0].produced_by is None
        assert (directory / 'two.txt').exists()

    @pytest.mark.asyncio
    async def test_producer_is_the_run_that_wrote_it(self, tmp_path, source):
        directory = tmp_path / 'stepped'
        await TwoCopiesDeclared(TwoCopiesConfig(job_directory=directory, source=source)).run()
        parent, step = read_record(directory), read_record(directory / '2_second')
        assert parent.outputs[0].produced_by == step.run_id
        reader = CopyConfig(job_directory=tmp_path / 'reader', source=directory / 'two.txt', target=tmp_path / 'r.txt')
        await Copies(reader).run()
        assert read_record(reader.job_directory).inputs[0].produced_by == step.run_id

    @pytest.mark.asyncio
    async def test_steps_keep_their_directories(self, tmp_path, source):
        directory = tmp_path / 'stepped'
        await TwoCopies(TwoCopiesConfig(job_directory=directory, source=source)).run()
        assert (directory / '1_first').is_dir() and (directory / '2_second').is_dir()

    @pytest.mark.asyncio
    async def test_job_in_a_child_pool(self, tmp_path, source):
        config = copy_config(tmp_path, source, 'outer')
        assert (await RunsInAPool(config).run()).data
        outer = read_record(config.job_directory)
        inner = read_record(config.job_directory / 'child')
        assert (inner.kind, inner.parent_id) == ('run', outer.run_id)


class CopySummary(JobSummary):
    """Reads the copy, whose text is also the outcome, if it's one."""

    text: str = Option(..., desc='Text of the copy')

    @classmethod
    def from_run(cls, run):
        assert run.record.status == 'running'
        return cls(text=run.config.target.read_text(encoding='utf-8'))

    def get_outcome(self):
        return Outcome(self.text, 'see the copy') if self.text in ('partial', 'failed') else Outcome()

    def get_metrics(self):
        return {'length': len(self.text), 'bytes': -1}

    def get_versions(self):
        return {'reader': '2.0', 'copier': 'unknown'}

    def get_files(self):
        return {'text.copy': Path('other.txt'), 'missing': Path('missing.txt')}


class Summarized(HasVersions):
    _summary = CopySummary


class SummarizedFails(Summarized, FailsAfterCopying):
    def _provenance_metrics(self, result) -> dict:
        return {}


class SummarizedCancelled(Summarized, CancelledAfterCopying):
    pass


class SummarizedTemporary(Summarized):
    _directory_mode = DirectoryMode.NONE


class SlowSummary(CopySummary):
    started: ClassVar[threading.Event] = threading.Event()

    @classmethod
    def from_run(cls, run):
        cls.started.set()
        time.sleep(0.2)
        return super().from_run(run)


class SummarizedSlowly(Summarized):
    _summary = SlowSummary


class UnsavedSummary(CopySummary):
    def to_json(self, *args, **kwargs):
        raise OSError('disk full')


class SummarizedUnsaved(Summarized):
    _summary = UnsavedSummary


class StepsSummary(JobSummary):
    steps: list[str] = Option(..., desc='The steps that ran')

    @classmethod
    def from_run(cls, run):
        return cls(steps=[f'{name}: {step.record.status}' for name, step in run.steps.items()])


class SummarizedSteps(TwoCopies):
    _summary = StepsSummary


class TestSummaries:
    @staticmethod
    def config(tmp_path, text: str = 'some text', name: str = 'job', **kwargs) -> CopyConfig:
        source = tmp_path / 'source.txt'
        source.write_text(text, encoding='utf-8')
        return copy_config(tmp_path, source, name, **kwargs)

    @pytest.mark.asyncio
    async def test_complete(self, tmp_path):
        config = self.config(tmp_path)
        result = await Summarized(config).run()
        assert result.success
        assert result.summary == CopySummary(text='some text')
        run = JobRun.open(config.job_directory)
        assert run.summary == result.summary
        # What the job's own methods give has priority
        assert run.record.metrics == {'length': 9, 'bytes': 9, 'outcome': 'complete'}
        assert run.record.env['dependencies'] == {'reader': '2.0', 'copier': '1.2'}
        assert [(ref.role, ref.path.name) for ref in run.record.outputs] == [
            ('text.copy', 'job.txt'),
            ('results', SUMMARY_NAME),
        ]

    @pytest.mark.asyncio
    async def test_job_without_one(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        assert (await Copies(config).run()).summary is None
        assert not (config.job_directory / SUMMARY_NAME).exists()
        assert 'outcome' not in read_record(config.job_directory).metrics

    @pytest.mark.asyncio
    async def test_partial(self, tmp_path):
        config = self.config(tmp_path, 'partial')
        job = Summarized(config, job_id='partial')
        records = recorded(job)
        assert (await job.run()).success
        assert records.messages(logging.WARNING) == ['The results of the job are partial: see the copy']
        record = read_record(config.job_directory)
        assert (record.status, record.metrics['outcome']) == ('succeeded', 'partial')

    @pytest.mark.asyncio
    async def test_failed(self, tmp_path):
        config = self.config(tmp_path, 'failed')
        job = Summarized(config, job_id='failed')
        records = recorded(job)
        result = await job.run()
        assert isinstance(result.error, JobFailedError) and str(result.error) == 'see the copy'
        assert result.summary.text == 'failed'
        assert records.messages(logging.ERROR) == ['Job failed: see the copy']
        assert 'Job completed successfully' not in records.messages(logging.DEBUG)
        run = JobRun.open(config.job_directory)
        assert (run.record.status, run.record.metrics['outcome']) == ('failed', 'failed')
        assert run.record.error.type == 'xtl.jobs.exceptions.JobFailedError'
        assert run.summary == result.summary

    @pytest.mark.asyncio
    async def test_job_raised(self, tmp_path):
        config = self.config(tmp_path)
        result = await SummarizedFails(config).run()
        assert str(result.error) == 'too late'
        assert result.summary.text == 'some text'
        run = JobRun.open(config.job_directory)
        assert run.record.error.message == 'too late'
        assert run.record.metrics['length'] == 9
        assert run.summary == result.summary

    @pytest.mark.asyncio
    async def test_job_raised_in_a_directory_that_existed(self, tmp_path):
        # The output could be that of an earlier run
        config = self.config(tmp_path)
        config.job_directory.mkdir()
        result = await SummarizedFails(config).run()
        assert str(result.error) == 'too late'
        assert result.summary is None
        assert not (config.job_directory / SUMMARY_NAME).exists()

    @pytest.mark.asyncio
    async def test_earlier_summary_is_deleted(self, tmp_path):
        config = self.config(tmp_path)
        await Summarized(config).run()
        assert (config.job_directory / SUMMARY_NAME).exists()
        with pytest.raises(asyncio.CancelledError):
            await SummarizedCancelled(config).run()
        assert not (config.job_directory / SUMMARY_NAME).exists()
        # A run that succeeds is summarized there as well
        assert (await Summarized(config).run()).summary is not None
        assert (config.job_directory / SUMMARY_NAME).exists()

    @pytest.mark.asyncio
    async def test_earlier_summary_that_cannot_be_deleted(self, tmp_path):
        config = self.config(tmp_path)
        (config.job_directory / SUMMARY_NAME).mkdir(parents=True)
        job = Summarized(config, job_id='undeletable')
        records = recorded(job)
        assert (await job.run()).success
        assert any('Could not delete the summary' in message for message in records.messages(logging.WARNING))

    @pytest.mark.asyncio
    async def test_cancelled_while_it_is_read(self, tmp_path):
        config = self.config(tmp_path)
        SlowSummary.started.clear()
        running = asyncio.create_task(SummarizedSlowly(config).run())
        await until(SlowSummary.started.is_set)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert read_record(config.job_directory).status == 'cancelled'
        assert not (config.job_directory / SUMMARY_NAME).exists()

    @pytest.mark.parametrize('job_cls, level', [(Summarized, logging.WARNING), (SummarizedFails, logging.DEBUG)])
    @pytest.mark.asyncio
    async def test_cannot_be_read(self, tmp_path, monkeypatch, job_cls, level):
        def fails(run):
            raise ValueError('no such line')

        monkeypatch.setattr(CopySummary, 'from_run', fails)
        config = self.config(tmp_path)
        job = job_cls(config, job_id='unreadable')
        records = recorded(job)
        result = await job.run()
        assert result.success is (job_cls is Summarized)
        assert result.summary is None
        assert 'Could not summarize the results of the job: no such line' in records.messages(level)
        assert 'outcome' not in read_record(config.job_directory).metrics

    @pytest.mark.asyncio
    async def test_cannot_be_saved(self, tmp_path):
        config = self.config(tmp_path)
        job = SummarizedUnsaved(config, job_id='unsaved')
        records = recorded(job)
        result = await job.run()
        assert result.success and result.summary is not None
        assert records.messages(logging.WARNING) == ['Could not save the summary of the job: disk full']
        record = read_record(config.job_directory)
        assert record.metrics['outcome'] == 'complete'
        assert [ref.role for ref in record.outputs] == ['text.copy']

    @pytest.mark.asyncio
    async def test_directory_that_is_not_kept(self, tmp_path):
        config = self.config(tmp_path)
        result = await SummarizedTemporary(config).run()
        assert result.job_directory is None
        assert result.summary.text == 'some text'

    @pytest.mark.asyncio
    async def test_stepped_job(self, tmp_path, source):
        config = TwoCopiesConfig(job_directory=tmp_path / 'job', source=source)
        result = await SummarizedSteps(config).run()
        assert result.success
        assert result.summary.steps == ['first: succeeded', 'second: succeeded']

    @pytest.mark.asyncio
    async def test_failed_step(self, tmp_path, source):
        config = TwoCopiesConfig(job_directory=tmp_path / 'job', source=source, steps={'second': {'should_fail': True}})
        result = await SummarizedSteps(config).run()
        # The error of the step stays
        assert str(result.error) == 'boom'
        assert result.summary.steps == ['first: succeeded', 'second: failed']

    @pytest.mark.asyncio
    async def test_process_pool(self, tmp_path):
        configs = [self.config(tmp_path, 'failed', name) for name in ('a', 'b')]
        async with MultiprocessPool(max_jobs=2) as pool:
            pool.submit(Summarized, configs=configs)
            results = await pool.launch()
        assert [result.summary for result in results] == [CopySummary(text='failed')] * 2
        assert all(isinstance(result.error, JobFailedError) for result in results)


class TestBatchJobs:
    @pytest.mark.asyncio
    async def test_batch_file_and_logs(self, tmp_path):
        config = BatchJobConfig(job_directory=tmp_path / 'job', templates={Shell(DefaultShell().name): 'echo hello'})
        assert (await RecordedBatch(config).run()).success
        record = read_record(config.job_directory)
        assert [ref.role for ref in record.outputs] == ['batch', 'stdout', 'stderr']
        assert record.outputs[0].path.parent == config.job_directory.resolve()
        assert all(ref.sha256 for ref in record.outputs)

    @pytest.mark.asyncio
    async def test_failed_batch(self, tmp_path):
        config = BatchJobConfig(job_directory=tmp_path / 'job', templates={Shell(DefaultShell().name): 'exit 3'})
        assert not (await RecordedBatch(config).run()).success
        record = read_record(config.job_directory)
        assert record.status == 'failed'
        assert [ref.role for ref in record.outputs] == ['batch', 'stdout', 'stderr']

    @pytest.mark.asyncio
    async def test_batch_file_not_written(self, tmp_path, monkeypatch):
        def fails(*args, **kwargs):
            raise OSError('disk full')

        monkeypatch.setattr('xtl.jobs.batchfiles.BatchFile.save', fails)
        config = BatchJobConfig(job_directory=tmp_path / 'job', templates={Shell(DefaultShell().name): 'echo hello'})
        assert not (await RecordedBatch(config).run()).success
        record = read_record(config.job_directory)
        assert record.error.message == 'disk full' and record.outputs == []
