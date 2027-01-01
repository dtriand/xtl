"""
Tests for the references to files, and for the runs that wrote them, also those of earlier records.
"""

import hashlib
from pathlib import Path

import pytest

from tests.jobs.provenance.helpers import Copies, CopyConfig, TwoCopiesConfig, TwoCopiesDeclared, copy_config
from xtl.jobs.provenance import RunRecord, artifact, artifacts, load_producers, read_record
from xtl.jobs.provenance.records import now


class TestArtifact:
    def test_file(self, source):
        ref = artifact(source, 'text', meta={'kind': 'note'})
        assert ref.path == source.resolve()
        assert ref.size == 9
        assert ref.sha256 == hashlib.sha256(b'some text').hexdigest()
        assert ref.mtime is not None
        assert ref.meta == {'kind': 'note'}

    def test_same_contents_same_hash(self, tmp_path, source):
        other = tmp_path / 'other.txt'
        other.write_text('some text', encoding='utf-8')
        assert artifact(other, 'text').sha256 == artifact(source, 'text').sha256

    def test_directory(self, tmp_path):
        ref = artifact(tmp_path, 'directory')
        assert ref.sha256 is None and ref.size is None and ref.mtime is not None

    def test_missing(self, tmp_path):
        ref = artifact(tmp_path / 'missing.txt', 'text')
        assert ref.path == (tmp_path / 'missing.txt').resolve()
        assert ref.sha256 is None and ref.mtime is None

    def test_large_file_not_hashed(self, source, monkeypatch):
        monkeypatch.setattr(artifacts, 'HASH_LIMIT', 4)
        ref = artifact(source, 'text')
        assert ref.sha256 is None and ref.size == 9


@pytest.fixture
def new_command(monkeypatch):
    """No runs known yet, as in a new process: a later command, or a worker of a process pool."""
    monkeypatch.setattr(artifacts, '_producers', {})


def reader_config(tmp_path: Path, source: Path) -> CopyConfig:
    return CopyConfig(job_directory=tmp_path / 'reader', source=source, target=tmp_path / 'read.txt')


class TestEarlierRecords:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures('new_command')
    async def test_unknown_without_their_records(self, tmp_path, source):
        first = copy_config(tmp_path, source, 'first')
        await Copies(first).run()
        artifacts._producers.clear()
        await Copies(reader_config(tmp_path, first.target)).run()
        assert read_record(tmp_path / 'reader').inputs[0].produced_by is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures('new_command')
    async def test_from_their_records(self, tmp_path, source):
        first = copy_config(tmp_path, source, 'first')
        await Copies(first).run()
        artifacts._producers.clear()
        assert load_producers([read_record(first.job_directory)]) == 1
        await Copies(reader_config(tmp_path, first.target)).run()
        assert read_record(tmp_path / 'reader').inputs[0].produced_by == read_record(first.job_directory).run_id

    @pytest.mark.asyncio
    @pytest.mark.usefixtures('new_command')
    async def test_from_a_worker_process(self, tmp_path, source):
        from xtl.jobs.pools import MultiprocessPool

        first = copy_config(tmp_path, source, 'first')
        async with MultiprocessPool(max_jobs=1) as pool:
            pool.submit(Copies, configs=[first])
            (result,) = await pool.launch()
        assert result.success
        load_producers([read_record(first.job_directory)])
        await Copies(reader_config(tmp_path, first.target)).run()
        assert read_record(tmp_path / 'reader').inputs[0].produced_by == read_record(first.job_directory).run_id

    @pytest.mark.asyncio
    @pytest.mark.usefixtures('new_command')
    async def test_the_run_that_wrote_it(self, tmp_path, source):
        # The stepped job's record is enough: its output names the step that wrote it
        directory = tmp_path / 'stepped'
        await TwoCopiesDeclared(TwoCopiesConfig(job_directory=directory, source=source)).run()
        artifacts._producers.clear()
        load_producers([read_record(directory)])
        await Copies(reader_config(tmp_path, directory / 'two.txt')).run()
        assert read_record(tmp_path / 'reader').inputs[0].produced_by == read_record(directory / '2_second').run_id

    @pytest.mark.asyncio
    @pytest.mark.usefixtures('new_command')
    async def test_changed_file_has_no_producer(self, tmp_path, source):
        first = copy_config(tmp_path, source, 'first')
        await Copies(first).run()
        artifacts._producers.clear()
        first.target.write_text('changed since', encoding='utf-8')
        load_producers([read_record(first.job_directory)])
        await Copies(reader_config(tmp_path, first.target)).run()
        assert read_record(tmp_path / 'reader').inputs[0].produced_by is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures('new_command')
    async def test_known_producers_stay(self, tmp_path, source):
        first = copy_config(tmp_path, source, 'first')
        await Copies(first).run()
        record = read_record(first.job_directory)
        assert load_producers([record.model_copy(update={'run_id': 'another'})]) == 0
        await Copies(reader_config(tmp_path, first.target)).run()
        assert read_record(tmp_path / 'reader').inputs[0].produced_by == record.run_id

    @pytest.mark.usefixtures('new_command')
    def test_outputs_without_hash_are_skipped(self, tmp_path):
        record = RunRecord(
            run_id='run',
            slug='Job',
            status='succeeded',
            started=now(),
            outputs=[artifact(tmp_path, 'directory'), artifact(tmp_path / 'missing.txt', 'text')],
        )
        assert load_producers([record]) == 0
        assert artifacts._producers == {}
