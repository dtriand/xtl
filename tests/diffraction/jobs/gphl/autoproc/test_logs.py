from pathlib import Path

import pytest

from xtl.diffraction.jobs.gphl.autoproc.logs import (
    AutoPROCLogs,
    ImgInfoData,
    StaranisoXmlData,
    TruncateXmlData,
    read_version,
)

from ..test_autoproc_results_reference import IMGINFO, reflections_xml

VERSION = (
    '<AutoProcProgramContainer><AutoProcProgram><processingPrograms>autoPROC 1.2.3 ( - see: http://localhost/)'
    '</processingPrograms></AutoProcProgram></AutoProcProgramContainer>'
)


@pytest.fixture
def file(tmp_path) -> Path:
    return tmp_path / 'file.xml'


class TestImgInfo:
    def read(self, file: Path, old: str, new: str) -> ImgInfoData:
        assert old in IMGINFO
        file.write_text(IMGINFO.replace(old, new))
        return ImgInfoData.from_file(file)

    def test_units(self, file):
        data = self.read(file, '<unit>A</unit><value>1.25', '<unit>nm</unit><value>0.125')
        assert data.wavelength == 1.25
        for unit, value in (('mm', '250.0'), ('cm', '25'), ('m', '0.25')):
            data = self.read(file, '<unit>mm</unit><value>250.000', f'<unit>{unit}</unit><value>{value}')
            assert data.detector_distance == 250

    @pytest.mark.parametrize(
        'old, new, name, problem',
        [
            ('<unit>mm</unit>', '<unit>in</unit>', 'detector_distance', 'distance: expected a unit from mm, cm, m'),
            ('<unit>seconds</unit>', '', 'exposure_time', 'exposure time: expected a unit'),
            ('2 Jan 2020', '01/02/2020', 'collection_time', 'date: unknown date format'),
            ('10.0 10.5', '10.0', 'omega_angle_end', 'Omega-angle (start, end): expected 2 numbers'),
            ('5 (1 - 5)', '5', 'image_last', 'Number of images in sweep: expected a number and a range'),
        ],
    )
    def test_problems(self, file, old, new, name, problem):
        data = self.read(file, old, new)
        assert getattr(data, name) is None
        assert len(data.problems) == 1 and data.problems[0].startswith(problem)
        assert data.two_theta_angle == 3.0

    def test_absent_item(self, file):
        # The images may not have it, which is not a problem
        data = self.read(file, '<id>Kappa-angle</id>', '<id>Other angle</id>')
        assert data.kappa_angle is None
        assert data.status == 'complete'

    def test_no_items(self, file):
        file.write_text('<?xml version="1.0"?><imginfo></imginfo>')
        with pytest.raises(ValueError, match='it has no items'):
            ImgInfoData.from_file(file)


class TestReflectionsXml:
    def test_version(self, file):
        file.write_text(reflections_xml())
        assert TruncateXmlData.from_file(file).autoproc_version is None
        file.write_text(reflections_xml().replace('<AutoProcContainer>', f'<AutoProcContainer>{VERSION}'))
        data = TruncateXmlData.from_file(file)
        assert data.autoproc_version == '1.2.3'
        assert data.status == 'complete'

    def test_missing_statistic(self, file):
        # It must not be taken from the next shell
        file.write_text(reflections_xml().replace('<rMerge>1.1</rMerge>', ''))
        data = TruncateXmlData.from_file(file)
        assert [data.statistics.inner.r_merge, data.statistics.outer.r_merge] == [None, 2.1]
        assert data.problems == ['innerShell/rMerge: not found']

    def test_nan(self, file):
        file.write_text(reflections_xml().replace('<ccAnomalous>-0.1<', '<ccAnomalous>NaN<'))
        data = TruncateXmlData.from_file(file)
        assert data.statistics.overall.anomalous_cc is None
        assert data.problems == ["overall/ccAnomalous: expected 1 number, not 'NaN'"]

    @pytest.mark.parametrize(
        'old, new, name, problem',
        [
            ('P 1 21 1', 'P 99', 'space_group', "spaceGroup: There is no space group 'P 99'"),
            ('P 1 21 1', '', 'space_group', "spaceGroup: There is no space group ''"),
            ('_b>60.0<', '_b>?<', 'unit_cell', "refinedCell_b: expected 1 number, not '?'"),
            ('_b>60.0<', '_b>0.0<', 'unit_cell', 'refinedCell: There is no unit cell with these parameters'),
        ],
    )
    def test_unknown_crystal(self, file, old, new, name, problem):
        assert old in reflections_xml()
        file.write_text(reflections_xml().replace(old, new))
        data = TruncateXmlData.from_file(file)
        assert getattr(data, name) is None
        assert len(data.problems) == 1 and data.problems[0].startswith(problem)

    def test_missing_blocks(self, file):
        file.write_text('<AutoProcContainer/>')
        data = StaranisoXmlData.from_file(file)
        assert data.resolution_ellipsoid_axes == [[None] * 3] * 3
        assert len(data.problems) == 5  # the cell, the scaling and three shells


class TestVersion:
    @pytest.mark.parametrize(
        'text, version',
        [
            ('\n  autoPROC\n      Version:  1.2.3   \n Version: 4.5\n', '1.2.3'),
            ('      Version:  unknown\n', None),
            ('\n' * 100 + 'Version: 4.5\n', None),  # of another program
            ('', None),
        ],
    )
    def test_stdout(self, tmp_path, text, version):
        file = tmp_path / 'stdout.log'
        file.write_text(text)
        assert read_version(file) == version

    def test_missing_stdout(self, tmp_path):
        assert read_version(tmp_path / 'stdout.log') is None

    def test_log_files_first(self, tmp_path):
        stdout = tmp_path / 'stdout.log'
        stdout.write_text('Version: 4.5\n')
        assert AutoPROCLogs.from_directory(tmp_path, ['test']).autoproc_version is None
        assert AutoPROCLogs.from_directory(tmp_path, ['test'], stdout).autoproc_version == '4.5'
        text = reflections_xml(staraniso=True).replace('<AutoProcContainer>', f'<AutoProcContainer>{VERSION}')
        (tmp_path / 'staraniso_alldata-unique.xml').write_text(text)
        assert AutoPROCLogs.from_directory(tmp_path, ['test'], stdout).autoproc_version == '1.2.3'


@pytest.mark.parametrize('ids', [[], ['test', 'test']])
def test_sweep_ids(tmp_path, ids):
    with pytest.raises(ValueError, match='ID of its own'):
        AutoPROCLogs.from_directory(tmp_path, ids)
