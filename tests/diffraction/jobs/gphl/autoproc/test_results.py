from datetime import datetime
import json
from pathlib import Path, PurePosixPath

import gemmi
import pytest

from xtl.diffraction.jobs.gphl.autoproc.results import RESULTS_NAME, AutoPROCResults

from ..test_autoproc_results_reference import AXES, CELL, CORRECT_LP, LIMITS, Run


def read(run: Run) -> AutoPROCResults:
    return AutoPROCResults.from_directory(run.autoproc, run.ids)


class TestContents:
    def test_merged_data(self, tmp_path):
        results = read(Run(tmp_path, ['test']))
        assert results.outcome == 'complete'
        assert results.problems == []
        for data in (results.isotropic, results.anisotropic):
            assert data.space_group == gemmi.SpaceGroup('P 1 21 1')
            assert data.unit_cell == gemmi.UnitCell(*CELL)
            assert data.wavelength == 1.25
            assert data.processed == datetime(2020, 1, 3, 4, 5, 6)
        assert [axis.direction for axis in results.anisotropic.ellipsoid] == AXES
        assert [axis.d_min for axis in results.anisotropic.ellipsoid] == LIMITS

    def test_statistics(self, tmp_path):
        # Each has a value of its own in the file
        results = read(Run(tmp_path, ['test']))
        assert results.isotropic.overall.to_dict() == {
            'd_max': 50.0,
            'd_min': 2.0,
            'n_observations': 1000,
            'n_unique': 100,
            'completeness': 99.0,
            'multiplicity': 10.0,
            'i_over_sigma': 15.0,
            'cc_half': 0.999,
            'r_merge': 0.1,
            'r_meas': 0.3,
            'r_pim': 0.5,
            'r_meas_anomalous': 0.2,
            'r_pim_anomalous': 0.4,
            'completeness_anomalous': 98.0,
            'multiplicity_anomalous': 5.0,
            'cc_anomalous': -0.1,
            'dano_over_sigma': 0.8,
        }
        assert [results.isotropic.inner.d_min, results.isotropic.outer.d_min] == [3.0, 4.0]

    def test_sweep(self, tmp_path):
        (sweep,) = read(Run(tmp_path, ['test'])).sweeps
        assert sweep.to_dict() == {
            'sweep_id': 'test',
            'collected': datetime(2020, 1, 2, 3, 4, 5, 500000),
            'exposure_time': 0.5,
            'first_image': 1,
            'last_image': 5,
            'oscillation_angle': 0.5,
            # The same units, though the files differ
            'header': {'distance': 250.0, 'beam_center_x': 100.5, 'beam_center_y': 200.5},
            'refined': {'distance': 250.5, 'beam_center_x': 501.5, 'beam_center_y': 551.5},
            'unit_cell': [50.01, 60.01, 70.01, 90.0, 100.01, 90.0],
            'mosaicity': 0.25,
            'spot_deviation': 1.1,
            'spindle_deviation': 0.12,
            'isa': 30.5,
        }

    def test_disk_space(self, tmp_path):
        run = Run(tmp_path, ['tests01', 'tests02'])
        before = read(run).disk_space
        (run.autoproc / 'tests01' / 'more').write_bytes(b'12345')
        assert before > 0 and read(run).disk_space == before + 5

    def test_processed_images(self, tmp_path):
        # Those that XDS processed; without its file, those of the headers
        run = Run(tmp_path, ['test'])
        file = run.autoproc / 'CORRECT.LP'
        file.write_text(CORRECT_LP.replace('DATA_RANGE=       1       5', 'DATA_RANGE=       2       4'))
        (sweep,) = read(run).sweeps
        assert (sweep.first_image, sweep.last_image) == (2, 4)
        file.unlink()
        (sweep,) = read(run).sweeps
        assert (sweep.first_image, sweep.last_image, sweep.oscillation_angle) == (1, 5, 0.5)

    def test_files(self, tmp_path):
        run = Run(tmp_path, ['tests01', 'tests02'])
        (run.autoproc / 'report.pdf').unlink()
        results = read(run)
        assert results.files == {
            role: PurePosixPath(file)
            for role, file in {
                'mtz.iso': 'truncate-unique.mtz',
                'mtz.aniso': 'staraniso_alldata-unique.mtz',
                'statistics.iso': 'truncate-unique.xml',
                'statistics.aniso': 'staraniso_alldata-unique.xml',
                'report.aniso': 'report_staraniso.pdf',
                'summary': 'summary.html',
                'dat.tests01': 'tests01.dat',
                'imginfo.tests01': 'tests01/imginfo.xml',
                'correct.tests01': 'tests01/CORRECT.LP',
                'dat.tests02': 'tests02.dat',
                'imginfo.tests02': 'tests02/imginfo.xml',
                'correct.tests02': 'tests02/CORRECT.LP',
            }.items()
        }
        assert results.path('correct.tests01') == run.autoproc / 'tests01' / 'CORRECT.LP'
        with pytest.raises(KeyError):
            results.path('report.iso')

    def test_versions(self, tmp_path):
        run = Run(tmp_path, ['test'])
        assert read(run).versions == {'xds': '20200103'}
        program = 'AutoProcProgram><processingPrograms>autoPROC 1.2.3 (</processingPrograms></AutoProcProgram'
        file = run.autoproc / 'truncate-unique.xml'
        file.write_text(
            file.read_text().replace(
                '<AutoProcContainer>',
                f'<AutoProcContainer><AutoProcProgramContainer><{program}></AutoProcProgramContainer>',
            )
        )
        assert read(run).versions == {'autoproc': '1.2.3', 'xds': '20200103'}


class TestMissing:
    def test_isotropic_only(self, tmp_path):
        run = Run(tmp_path, ['test'])
        for file in run.autoproc.glob('staraniso*'):
            file.unlink()
        results = read(run)
        assert results.outcome == 'isotropic_only'
        assert results.anisotropic is None
        assert results.isotropic.overall.d_min == 2.0

    def test_failed_run(self, tmp_path):
        results = AutoPROCResults.from_directory(tmp_path, ['test'])
        assert results.outcome == 'failed'
        assert results.isotropic is None and results.anisotropic is None
        assert results.sweeps[0].unit_cell is None
        assert results.files == {} and results.versions == {}
        assert [(problem.file.name, problem.message) for problem in results.problems] == [
            (name, 'The file is missing')
            for name in ('imginfo.xml', 'truncate-unique.xml', 'staraniso_alldata-unique.xml', 'CORRECT.LP')
        ]
        assert results.metrics() == {'outcome': 'failed'}

    def test_unreadable_values(self, tmp_path):
        run = Run(tmp_path, ['tests01', 'tests02'])
        file = run.autoproc / 'staraniso_alldata-unique.xml'
        text = file.read_text().replace('<refinedCell_b>60.0<', '<refinedCell_b>?<')
        file.write_text(text.replace('<resolutionEllipsoidValue2>2.2<', '<resolutionEllipsoidValue2>?<'))
        (run.autoproc / 'tests02' / 'CORRECT.LP').write_text(CORRECT_LP.replace('30.50', '*****'))
        results = read(run)
        # A cell or ellipsoid is known as a whole or not at all
        assert results.anisotropic.unit_cell is None and results.anisotropic.ellipsoid is None
        assert results.anisotropic.overall.d_min == 2.0
        assert [sweep.isa for sweep in results.sweeps] == [30.5, None]
        assert [str(problem.file) for problem in results.problems] == [
            'staraniso_alldata-unique.xml',
            'staraniso_alldata-unique.xml',
            'tests02/CORRECT.LP',
        ]


class TestMetrics:
    def test_one_sweep(self, tmp_path):
        metrics = read(Run(tmp_path, ['test'])).metrics()
        assert metrics['outcome'] == 'complete'
        assert metrics['space_group.iso'] == 'P 1 21 1'
        assert metrics['d_min.aniso'] == 2.0
        assert metrics['cc_half.outer.aniso'] == 2.999
        assert metrics['completeness.overall.iso'] == 99.0
        assert (metrics['isa'], metrics['mosaicity']) == (30.5, 0.25)
        assert all(isinstance(value, (float, int, str)) for value in metrics.values())

    def test_two_sweeps(self, tmp_path):
        metrics = read(Run(tmp_path, ['tests01', 'tests02'])).metrics()
        assert 'isa' not in metrics
        assert (metrics['isa.tests01'], metrics['isa.tests02']) == (30.5, 30.5)


class TestJson:
    def test_file(self, tmp_path):
        run = Run(tmp_path, ['tests01', 'tests02'])
        results = read(run)
        file = results.to_json(run.directory / '2_summary' / RESULTS_NAME)
        assert file == run.directory / '2_summary' / RESULTS_NAME
        assert results.directory == run.autoproc  # still absolute
        assert AutoPROCResults.from_json(file) == AutoPROCResults.from_json(str(file)) == results
        data = json.loads(file.read_text(encoding='utf-8'))
        assert data['layout_version'] == '1.0.0'
        assert data['directory'] == '../autoproc'
        assert (data['isotropic']['space_group'], data['isotropic']['unit_cell']) == ('P 1 21 1', CELL)
        assert data['files']['correct.tests01'] == 'tests01/CORRECT.LP'

    def test_string(self, tmp_path):
        run = Run(tmp_path, ['test'])
        results = read(run)
        assert json.loads(results.to_json())['directory'] == run.autoproc.as_posix()
        assert AutoPROCResults.from_json(results.to_json()) == results

    def test_moved_file(self, tmp_path):
        run = Run(tmp_path, ['test'])
        read(run).to_json(run.directory / RESULTS_NAME)
        moved = run.directory.rename(tmp_path / 'elsewhere')
        results = AutoPROCResults.from_json(moved / RESULTS_NAME)
        assert results.directory == moved / 'autoproc'
        assert results.path('mtz.aniso').read_text() == 'staraniso_alldata-unique.mtz'

    def test_relative_file_name(self, tmp_path, monkeypatch):
        run = Run(tmp_path, ['test'])
        results = read(run)
        monkeypatch.chdir(run.directory)
        assert results.to_json(RESULTS_NAME) == Path(RESULTS_NAME)
        assert AutoPROCResults.from_json(RESULTS_NAME) == results
