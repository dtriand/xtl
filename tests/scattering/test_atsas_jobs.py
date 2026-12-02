from pathlib import Path

from xtl.scattering.jobs.atsas import DataverBatchJob, DataverBatchJobConfig
from xtl.scattering.jobs.atsas_utils import DataverOptions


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
