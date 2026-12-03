from pathlib import Path

from xtl.scattering.jobs.atsas import (
    DatcmpBatchJob,
    DatcmpBatchJobConfig,
    DataverBatchJob,
    DataverBatchJobConfig,
    DatopBatchJob,
    DatopBatchJobConfig,
)
from xtl.scattering.jobs.atsas_utils import DataverOptions, DatopOptions


class TestDataverBatchJob:
    def test_context(self, tmp_path):
        frames = [tmp_path / 'frame_001.dat', tmp_path / 'frame 002.dat']
        config = DataverBatchJobConfig(
            job_directory=tmp_path, input=frames, options=DataverOptions(output=tmp_path / 'average.dat')
        )
        context = config.get_context()
        assert context['ATSAS_EXEC'] == 'dataver'
        assert context['INPUT_FILES'] == frames
        assert context['ATSAS_KWARGS'] == ['--output', tmp_path / 'average.dat']

    def test_context_to_stdout(self, tmp_path):
        config = DataverBatchJobConfig(job_directory=tmp_path, input=[Path('a.dat')])
        context = config.get_context()
        assert config.options.output is None
        assert context['ATSAS_KWARGS'] == ''

    def test_dependencies(self):
        assert DataverBatchJob.dependencies() == frozenset({'atsas'})

    def test_provenance(self, tmp_path):
        frames = [tmp_path / 'frame_001.dat', tmp_path / 'frame_002.dat']
        for frame in frames:
            frame.write_text('0.1 1.0 0.1\n')
        average = tmp_path / 'average.dat'
        average.write_text('0.1 1.0 0.07\n')
        config = DataverBatchJobConfig(job_directory=tmp_path, input=frames, options=DataverOptions(output=average))
        job = DataverBatchJob(config)
        assert [(ref.role, ref.path) for ref in job._provenance_inputs()] == [
            ('profile', frame.resolve()) for frame in frames
        ]
        outputs = job._provenance_outputs(None)
        assert [(ref.role, ref.path.name) for ref in outputs] == [
            ('profile.averaged', 'average.dat'),
            ('stdout', 'dataver.stdout.log'),
            ('stderr', 'dataver.stderr.log'),
        ]
        assert outputs[0].sha256 is not None


class TestDatcmpBatchJob:
    def test_provenance(self, tmp_path):
        frames = [tmp_path / 'frame_001.dat', tmp_path / 'frame_002.dat']
        job = DatcmpBatchJob(DatcmpBatchJobConfig(job_directory=tmp_path, input=frames))
        assert [ref.role for ref in job._provenance_inputs()] == ['profile', 'profile']


class TestDatopBatchJob:
    def test_provenance(self, tmp_path):
        options = DatopOptions(operator='SUB', dataset=tmp_path / 'buffer.dat', output=tmp_path / 'subtracted.dat')
        job = DatopBatchJob(DatopBatchJobConfig(job_directory=tmp_path, input=tmp_path / 'sample.dat', options=options))
        assert [(ref.role, ref.path.name) for ref in job._provenance_inputs()] == [
            ('profile', 'sample.dat'),
            ('profile.operand', 'buffer.dat'),
        ]
        assert job._provenance_outputs(None)[0].role == 'profile.result'
