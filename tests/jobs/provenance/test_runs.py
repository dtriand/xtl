"""
Tests for opening and finding recorded runs, and for the summaries of their results.
"""

import json
from pathlib import Path
import sys

import pytest

from tests.jobs.provenance.helpers import Copies, TwoCopies, TwoCopiesConfig, copy_config
from xtl.jobs.config import JobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.jobs import Job
from xtl.jobs.provenance import RECORD_NAME, JobRun, JobSummary, Outcome, RunRecord
from xtl.jobs.provenance.records import new_run_id, now, write_record
from xtl.jobs.provenance.runs import SUMMARY_NAME
from xtl_core.options import Option


class Size(JobSummary):
    size: float = Option(..., desc='Size of the copy')


class Summarized(Copies):
    _summary = Size


class NoConfig(Job[JobConfig]):
    async def _execute(self): ...


def write_run(where: Path, **kwargs) -> RunRecord:
    """Write a record as a run would, without running a job."""
    where.mkdir(parents=True, exist_ok=True)
    values = {'run_id': new_run_id(), 'slug': 'Job', 'status': 'succeeded', 'started': now()}
    record = RunRecord(**values | kwargs)
    write_record(record, where)
    return record


def job_data(job_cls: str, config: dict | None = None) -> dict:
    return {'job_cls': job_cls, 'job_id': 'a', 'config': config}


class TestOpen:
    @pytest.mark.asyncio
    async def test_run(self, tmp_path, source):
        config = copy_config(tmp_path, source)
        await Copies(config).run()
        run = JobRun.open(config.job_directory)
        assert run.directory == config.job_directory
        assert run.record.status == 'succeeded'
        assert run.record.directory == config.job_directory.resolve()
        assert run.job_cls is Copies
        assert run.config == config
        assert run.summary is None
        assert run.steps == {}
        assert run.record.run_id in repr(run)

    def test_relative_directory(self, tmp_path, monkeypatch):
        write_run(tmp_path / 'a')
        monkeypatch.chdir(tmp_path)
        assert JobRun.open('a').directory == tmp_path / 'a'

    def test_no_record(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            JobRun.open(tmp_path)

    @pytest.mark.parametrize('text', ['', '{"run_id": ', '[]', '{"run_id": "a"}'])
    def test_broken_record(self, tmp_path, text):
        (tmp_path / RECORD_NAME).write_text(text, encoding='utf-8')
        with pytest.raises(ValueError, match='Could not read the record') as error:
            JobRun.open(tmp_path)
        assert str(tmp_path / RECORD_NAME) in str(error.value)

    def test_unfinished(self, tmp_path):
        write_run(tmp_path, status='running')
        assert JobRun.open(tmp_path).record.finished is None


class TestFind:
    def test_runs(self, tmp_path):
        for name in ('b', 'a/1', 'a/1/1_step', 'a/1/other/run'):
            write_run(tmp_path / name)
        (tmp_path / 'c').mkdir()
        # Not what is inside of a run
        assert JobRun.find(tmp_path) == [tmp_path / 'a/1', tmp_path / 'b']

    def test_several_directories(self, tmp_path):
        for name in ('a', 'b'):
            write_run(tmp_path / name)
        # In their order, a run itself too, and each run once
        assert JobRun.find(tmp_path / 'b', tmp_path) == [tmp_path / 'b', tmp_path / 'a']

    def test_broken_record(self, tmp_path):
        # Found all the same; opening it tells
        (tmp_path / RECORD_NAME).write_text('{', encoding='utf-8')
        assert JobRun.find(tmp_path) == [tmp_path]

    def test_nothing(self, tmp_path):
        assert JobRun.find(tmp_path) == []
        with pytest.raises(NotADirectoryError, match='missing'):
            JobRun.find(tmp_path / 'missing')


class TestJobClass:
    def test_class_of_xtl(self, tmp_path):
        write_run(tmp_path, job=job_data('xtl.jobs.jobs.batch.BatchJob'))
        assert JobRun.open(tmp_path).job_cls.__name__ == 'BatchJob'

    def test_others_are_not_imported(self, tmp_path, monkeypatch):
        (tmp_path / 'not_imported.py').write_text('raise RuntimeError', encoding='utf-8')
        monkeypatch.syspath_prepend(tmp_path)
        write_run(tmp_path, job=job_data('not_imported.Job', {}))
        run = JobRun.open(tmp_path)
        assert (run.job_cls, run.config, run.summary) == (None, None, None)
        assert 'not_imported' not in sys.modules

    @pytest.mark.parametrize(
        'job',
        [
            None,
            job_data(''),
            job_data('xtl.jobs.jobs.Renamed'),
            job_data('xtl.no_such_module.Job'),
            # Not jobs
            job_data('xtl.jobs.config.JobConfig'),
            job_data('xtl.jobs.provenance.records.RECORD_NAME'),
            job_data('xtlother.Job'),
        ],
    )
    def test_not_available(self, tmp_path, job):
        write_run(tmp_path, job=job)
        assert JobRun.open(tmp_path).job_cls is None


class TestConfig:
    def test_job_without_one(self, tmp_path):
        write_run(tmp_path, job=job_data(f'{__name__}.NoConfig'))
        run = JobRun.open(tmp_path)
        assert run.job_cls is NoConfig
        assert run.config is None

    def test_invalid(self, tmp_path):
        write_run(tmp_path, job=job_data(f'{Copies.__module__}.Copies', {'source': 'a.txt'}))
        with pytest.raises(ValueError, match='Could not read the configuration'):
            JobRun.open(tmp_path).config


class TestMovedRun:
    @pytest.mark.asyncio
    async def test_moved(self, tmp_path, source):
        config = TwoCopiesConfig(job_directory=tmp_path / 'job', source=source)
        await TwoCopies(config).run()
        moved = (tmp_path / 'job').rename(tmp_path / 'moved')
        run = JobRun.open(moved)
        assert run.config.job_directory == moved
        assert run.config.source == source
        (output,) = run.steps['second'].record.outputs
        assert run.locate(output.path) == moved / 'two.txt'
        assert run.locate(output.path).is_file()
        # Not in the job directory
        assert run.locate(source) == source

    def test_recorded_through_a_link(self, tmp_path):
        # The configuration has the path as it was given, the outputs the one without links
        config = {'job_directory': '/link/job'}
        write_run(tmp_path, directory='/real/job', job=job_data('a.B', config))
        run = JobRun.open(tmp_path)
        assert run.locate('/real/job/a.txt') == run.locate('/link/job/a.txt') == tmp_path / 'a.txt'
        assert run.locate('/real/job2/a.txt') == Path('/real/job2/a.txt')

    def test_record_without_directory(self, tmp_path):
        write_run(tmp_path, job=job_data('a.B', {'job_directory': '/old/job'}))
        assert JobRun.open(tmp_path).locate('/old/job/a.txt') == tmp_path / 'a.txt'
        write_run(tmp_path)
        assert JobRun.open(tmp_path).locate('/old/job/a.txt') == Path('/old/job/a.txt')


class TestSteps:
    @pytest.mark.asyncio
    async def test_by_name(self, tmp_path, source):
        config = TwoCopiesConfig(job_directory=tmp_path / 'job', source=source)
        await TwoCopies(config).run()
        steps = JobRun.open(config.job_directory).steps
        assert list(steps) == ['first', 'second']
        assert steps['second'].directory == config.job_directory / '2_second'
        assert steps['second'].config.target == config.job_directory / 'two.txt'

    def test_only_of_this_run(self, tmp_path):
        run = write_run(tmp_path)
        write_run(tmp_path / '10_last', kind='step', parent_id=run.run_id)
        write_run(tmp_path / '2_with_underscore', kind='step', parent_id=run.run_id)
        # Left by an earlier run, started by this one but not a step, and not a run at all
        write_run(tmp_path / '3_earlier', kind='step', parent_id='other')
        write_run(tmp_path / '4_run', parent_id=run.run_id)
        (tmp_path / '5_directory').mkdir()
        (tmp_path / '6_file').touch()
        assert list(JobRun.open(tmp_path).steps) == ['with_underscore', 'last']


class TestJobSummary:
    def test_defaults(self, tmp_path):
        summary = Size(size=1)
        assert summary.get_outcome() == Outcome('complete', '')
        assert summary.get_metrics() == summary.get_versions() == summary.get_files() == {}
        with pytest.raises(NotImplementedError, match='Size must define from_run'):
            Size.from_run(JobRun(tmp_path, write_run(tmp_path)))

    def test_saved(self, tmp_path):
        write_run(tmp_path, job=job_data(f'{__name__}.Summarized'))
        assert JobRun.open(tmp_path).summary is None
        Size(size=9).to_json(tmp_path / SUMMARY_NAME)
        assert JobRun.open(tmp_path).summary == Size(size=9)

    @pytest.mark.parametrize('text', ['{', json.dumps({'size': 'large'}), '[]'])
    def test_broken(self, tmp_path, text):
        write_run(tmp_path, job=job_data(f'{__name__}.Summarized'))
        (tmp_path / SUMMARY_NAME).write_text(text, encoding='utf-8')
        with pytest.raises(ValueError, match='Could not read the summary'):
            JobRun.open(tmp_path).summary

    def test_job_must_record_its_runs(self):
        with pytest.raises(ValueError, match='Unrecorded has a _summary, so it must record its runs'):

            class Unrecorded(Job[JobConfig]):
                _summary = Size
                _directory_mode = DirectoryMode.PERMANENT

    def test_must_be_a_summary(self):
        with pytest.raises(TypeError, match='_summary must be a subclass of JobSummary'):

            class Wrong(Copies):
                _summary = dict
