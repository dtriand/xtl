"""
Tests for the references to files, and for the runs that wrote them, also those of earlier records.
"""

import hashlib
import os
from pathlib import Path

import pytest

from tests.jobs.provenance.helpers import Copies, CopyConfig, TwoCopiesConfig, TwoCopiesDeclared, copy_config
from xtl.jobs.provenance import ArtifactRef, RunRecord, artifact, artifacts, load_producers, read_record
from xtl.jobs.provenance.fingerprints import SampledSHA256
from xtl.jobs.provenance.records import now, write_record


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

    def test_large_file_has_a_fingerprint(self, source, monkeypatch):
        assert artifact(source, 'text').fingerprint is None
        monkeypatch.setattr(artifacts, 'HASH_LIMIT', 4)
        ref = artifact(source, 'text')
        assert ref.sha256 is None and ref.size == 9
        assert ref.fingerprint == SampledSHA256().fingerprint(source)

    def test_asked_for_a_fingerprint(self, source):
        method = SampledSHA256(blocks=2, block_size=1)
        ref = artifact(source, 'text', fingerprint=method)
        assert ref.sha256 is not None
        assert ref.fingerprint.params == {'blocks': 2, 'block_size': 1}
        assert ref.fingerprint.matches(source)


class TestProducer:
    """The run that wrote a file, as long as it hasn't changed."""

    @pytest.fixture(autouse=True)
    def no_producers(self, monkeypatch):
        monkeypatch.setattr(artifacts, '_producers', {})

    @staticmethod
    def write(path: Path, text: str, mtime: int = 1_000_000_000) -> None:
        path.write_text(text, encoding='utf-8')
        os.utime(path, (mtime, mtime))

    @staticmethod
    def record(*outputs: ArtifactRef) -> RunRecord:
        return RunRecord(run_id='run', slug='Job', status='succeeded', started=now(), outputs=list(outputs))

    @pytest.mark.parametrize('earlier', [False, True], ids=['same process', 'earlier record'])
    @pytest.mark.parametrize(
        'text, mtime, producer',
        [
            ('a large text', 1_000_000_000, 'run'),
            ('A large text', 1_000_000_000, None),
            # A change that the fingerprint misses
            ('a lArge text', 1_000_000_001, None),
            ('a large text', 1_000_000_001, None),
        ],
    )
    def test_large_file(self, tmp_path, source, monkeypatch, earlier, text, mtime, producer):
        monkeypatch.setattr(artifacts, 'HASH_LIMIT', 4)
        method = SampledSHA256(blocks=2, block_size=1)
        self.write(source, 'a large text')
        record = self.record(artifact(source, 'text', fingerprint=method))
        if earlier:
            write_record(record, tmp_path)
            assert load_producers([read_record(tmp_path)]) == 1
        else:
            artifacts.register_outputs(record)
        self.write(source, text, mtime)
        assert artifact(source, 'text', fingerprint=method).produced_by == producer

    def test_other_params(self, source, monkeypatch):
        # Can't be compared
        monkeypatch.setattr(artifacts, 'HASH_LIMIT', 4)
        artifacts.register_outputs(self.record(artifact(source, 'text')))
        assert artifact(source, 'text').produced_by == 'run'
        assert artifact(source, 'text', fingerprint=SampledSHA256(blocks=2)).produced_by is None

    def test_small_file_with_another_time(self, source):
        # The SHA-256 decides
        self.write(source, 'text')
        artifacts.register_outputs(self.record(artifact(source, 'text')))
        self.write(source, 'text', 1_000_000_001)
        assert artifact(source, 'text').produced_by == 'run'

    def test_file_that_became_large(self, source, monkeypatch):
        artifacts.register_outputs(self.record(artifact(source, 'text')))
        monkeypatch.setattr(artifacts, 'HASH_LIMIT', 4)
        assert artifact(source, 'text').produced_by is None

    def test_large_file_of_an_older_record(self, source, monkeypatch):
        monkeypatch.setattr(artifacts, 'HASH_LIMIT', 4)
        ref = artifact(source, 'text')
        ref.fingerprint = None
        assert load_producers([self.record(ref)]) == 0

    def test_directory(self, tmp_path):
        artifacts.register_outputs(self.record(artifact(tmp_path, 'directory')))
        assert artifact(tmp_path, 'directory').produced_by == 'run'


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
