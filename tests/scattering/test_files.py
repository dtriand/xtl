from datetime import datetime
import os

import numpy as np
import pytest

from tests.conftest import DATA_DIR
from xtl.datasets.scattering import AngleQInverseAngstromDtype, IntensityArbitraryDtype
from xtl.scattering.files import AtsasDatScatteringFile, read_scattering_profile, write_scattering_profile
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
            # The file has nm, the metadata and the profile Angstroms
            assert sample.metadata.wavelength == pytest.approx(1.23979)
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

        def test_two_columns(self, tmp_path):
            file = tmp_path / 'no_sigma.dat'
            rows = ''.join(f'  {q:e}   {1 / q:e}\n' for q in np.linspace(0.1, 1.0, 12))
            file.write_text(f'Sample description: \n{rows}angular-unit: nanometer\n', encoding='utf-8')
            profile = AtsasDatScatteringFile(file).read()
            assert profile.no_columns == 2
            assert profile.sigma is None

        def test_columns_with_and_without_sigma(self, tmp_path):
            file = tmp_path / 'mixed.dat'
            rows = ''.join(f'  {q:e}   {1 / q:e}   0.1\n' for q in np.linspace(0.1, 1.0, 12))
            file.write_text(f'Sample description: \n{rows}  2.0   0.5\n', encoding='utf-8')
            with pytest.raises(ValueError, match='sigma'):
                AtsasDatScatteringFile(file).read()

    class TestWrite:
        @pytest.mark.parametrize('file', [SAMPLE, BUFFER], ids=['sample', 'buffer'])
        def test_round_trip(self, file, tmp_path):
            profile = AtsasDatScatteringFile(file).read()
            written = AtsasDatScatteringFile.write(profile, tmp_path / file.name)
            assert isinstance(written, AtsasDatScatteringFile)
            assert AtsasDatScatteringFile.sniff(written.file)
            result = written.read()

            for column in ('radial', 'intensity', 'sigma'):
                assert np.array_equal(
                    getattr(result, column).astype(np.float64), getattr(profile, column).astype(np.float64)
                )
            assert result.wavelength == profile.wavelength
            exclude = {'name', 'filepath'}
            assert result.metadata.model_dump(exclude=exclude) == profile.metadata.model_dump(exclude=exclude)

        def test_data_lines_as_atsas_writes_them(self, sample, tmp_path):
            written = AtsasDatScatteringFile.write(sample, tmp_path / 'out.dat')
            lines = written.file.read_bytes().splitlines()
            assert lines[3] == b'  2.251997e-02   7.256759e+00   2.506930e-02'

        def test_line_endings_of_the_os(self, sample, tmp_path):
            written = AtsasDatScatteringFile.write(sample, tmp_path / 'out.dat')
            content = written.file.read_bytes()
            linesep = os.linesep.encode()
            assert content.count(linesep) == len(content.splitlines())
            assert content.endswith(linesep)

        def test_header(self, sample, tmp_path):
            written = AtsasDatScatteringFile.write(sample, tmp_path / 'out.dat')
            lines = written.file.read_text(encoding='utf-8').splitlines()
            assert lines[:2] == ['Sample description: ', 'Sample:   c= 1.8200 mg/ml  Code: BSA_HEPES']
            assert lines[2].startswith('Parent(s): datacollection/data/absolute/img_0007_00001.dat ')
            assert 'Wavelength [nm]: 0.123979' in lines
            assert 'Bragg Angle [°]: 10.9434' in lines
            assert lines.count('parent: datacollection/data/absolute/img_0007_00035.dat') == 1
            assert lines[-2:] == ['creator: dataver', 'creator-version: v0.4 (r3899c89)']

        def test_parents_with_spaces(self, sample, tmp_path):
            parents = ['/my data/a.dat', '/my data/b.dat']
            written = AtsasDatScatteringFile.write(sample, tmp_path / 'out.dat', metadata={'parents': parents})
            assert written.read().metadata.parents == parents

        def test_metadata_on_top(self, sample, tmp_path):
            written = AtsasDatScatteringFile.write(
                sample, tmp_path / 'out.dat', metadata={'creator': 'crystallix', 'Code': 'BSA_2'}
            )
            metadata = written.read().metadata
            assert metadata.creator == 'crystallix'
            assert metadata.sample_code == 'BSA_2'
            assert metadata.creator_version == 'v0.4 (r3899c89)'
            assert metadata.energy == pytest.approx(10000.4)

        def test_profile_wins(self, sample, tmp_path, caplog):
            written = AtsasDatScatteringFile.write(sample, tmp_path / 'out.dat', metadata={'wavelength': 1.0})
            assert written.read().metadata.wavelength == pytest.approx(1.23979)
            assert 'wavelength' in caplog.text

        def test_q_in_inverse_angstroms(self, tmp_path):
            q = np.linspace(0.01, 0.5, 20)
            profile = ScatteringProfile(
                {'q': q, 'I': np.ones_like(q)},
                dtypes={'q': AngleQInverseAngstromDtype(), 'I': IntensityArbitraryDtype()},
                radial_col='q',
            )
            result = AtsasDatScatteringFile.write(profile, tmp_path / 'out.dat').read()
            assert result.get_radial_array() == pytest.approx(q * 10)
            assert result.sigma is None
            assert result.metadata.angular_unit == 'nanometer'
            assert result.metadata.wavelength is None

        def test_existing_file(self, sample):
            with pytest.raises(FileExistsError):
                AtsasDatScatteringFile.write(sample, SAMPLE)


class TestWriteScatteringProfile:
    def test_writes_dat_file(self, sample, tmp_path):
        written = write_scattering_profile(sample, tmp_path / 'out.dat')
        assert isinstance(written, AtsasDatScatteringFile)
        assert read_scattering_profile(written.file).metadata.sample_code == 'BSA_HEPES'


class TestReadScatteringProfile:
    def test_reads_dat_file(self):
        profile = read_scattering_profile(SAMPLE)
        assert isinstance(profile, ScatteringProfile)
        assert profile.metadata.sample_code == 'BSA_HEPES'
