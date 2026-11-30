from datetime import datetime

import numpy as np
import pytest

from tests.conftest import DATA_DIR
from xtl.scattering.files import AtsasDatScatteringFile, read_scattering_profile
from xtl.scattering.profiles import ScatteringProfile

ATSAS_DIR = DATA_DIR / 'scattering' / 'atsas'
SAMPLE = ATSAS_DIR / 'BSA_HEPES_0007_sample.dat'
BUFFER = ATSAS_DIR / 'BSA_HEPES_0007_buffer.dat'


@pytest.fixture(scope='module')
def sample() -> ScatteringProfile:
    return AtsasDatScatteringFile(SAMPLE).read()


@pytest.fixture(scope='module')
def buffer() -> ScatteringProfile:
    return AtsasDatScatteringFile(BUFFER).read()


class TestAtsasDatScatteringFile:
    class TestSniff:
        @pytest.mark.parametrize('file', [SAMPLE, BUFFER], ids=['sample', 'buffer'])
        def test_dat_files(self, file):
            assert AtsasDatScatteringFile.sniff(file) is True

        def test_text_file(self, tmp_path):
            file = tmp_path / 'notes.dat'
            file.write_text('Code: BSA\nnot data\n', encoding='utf-8')
            assert AtsasDatScatteringFile.sniff(file) is False

        def test_bytes_that_are_not_utf8(self, tmp_path):
            file = tmp_path / 'binary.dat'
            file.write_bytes(b'\x81\x8d\x8f\x90\x9d\xff\xfe' * 100)
            assert AtsasDatScatteringFile.sniff(file) is False

    class TestRead:
        def test_data(self, sample):
            assert sample.no_datapoints == 2598
            assert sample.no_columns == 3
            q = sample.get_radial_array()
            assert q[0] == pytest.approx(2.251997e-02)
            assert q[-1] == pytest.approx(7.276257)
            assert np.all(np.diff(q) > 0)
            assert sample.intensity.astype(np.float64).iloc[0] == pytest.approx(7.256759)
            assert sample.sigma.astype(np.float64).iloc[0] == pytest.approx(2.506930e-02)

        def test_wavelength(self, sample):
            # The file has nm, the profile Angstroms
            assert sample.metadata.wavelength == pytest.approx(0.123979)
            assert sample.wavelength == pytest.approx(1.23979)

        def test_metadata(self, sample):
            metadata = sample.metadata
            assert metadata.name == 'BSA_HEPES_0007_sample'
            assert metadata.filepath == SAMPLE
            assert metadata.description is None
            assert metadata.energy == pytest.approx(10000.4)
            assert metadata.concentration == pytest.approx(1.82)
            assert metadata.sample_code == 'BSA_HEPES'
            assert metadata.buffer == 'HEPES'
            assert metadata.run_no == 7
            assert metadata.detector == 'pilatus6m'
            assert metadata.detector_distance == pytest.approx(3.0)
            assert metadata.transmission == pytest.approx(0.18737)
            assert metadata.angular_unit == 'nanometer'
            assert metadata.time_end == datetime(2025, 4, 8, 10, 41, 23, 127000)
            assert metadata.time_start < metadata.time_end
            assert metadata.creator == 'dataver'
            assert metadata.creator_version == 'v0.4 (r3899c89)'

        def test_parents(self, sample):
            parents = sample.metadata.parents
            assert len(parents) == 34
            assert parents[0] == 'datacollection/data/absolute/img_0007_00001.dat'
            assert parents[-1] == 'datacollection/data/absolute/img_0007_00035.dat'
            assert 'datacollection/data/absolute/img_0007_00005.dat' not in parents

        def test_extra(self, sample):
            extra = sample.metadata.extra
            assert ('Sample', 'BSA') in extra
            assert ('databsolute-water', '../h2o_0015_00001.dat') in extra
            assert ('SC Target Temperature', '20.0') in extra
            keys = {key for key, _ in extra}
            assert 'parent' not in keys
            assert 'Parent(s)' not in keys
            assert not any(value.startswith('c=') for key, value in extra if key == 'Sample')

        def test_average_of_runs(self, buffer):
            metadata = buffer.metadata
            assert buffer.no_datapoints == 2598
            assert metadata.run_no == pytest.approx(6.97297)
            assert metadata.concentration == 0.0
            assert metadata.sample_code == 'HEPES'
            assert len(metadata.parents) == 74


class TestReadScatteringProfile:
    def test_reads_dat_file(self):
        profile = read_scattering_profile(SAMPLE)
        assert isinstance(profile, ScatteringProfile)
        assert profile.metadata.sample_code == 'BSA_HEPES'
