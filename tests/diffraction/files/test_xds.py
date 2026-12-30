"""A complete ``CORRECT.LP`` is read in ``jobs/gphl/autoproc/test_legacy.py``."""

from datetime import date

import gemmi
import pytest

from xtl.diffraction.files.xds import CorrectLpData

HEADER = ' ***** CORRECT ***** (VERSION Jan  2, 2020  BUILT=20200103)\n'

INPUT = """
 INPUT PARAMETER VALUES
 ----------------------
 SPACE_GROUP_NUMBER=    4 as used in the INTEGRATE step
 UNIT_CELL_CONSTANTS=    50.000    60.000    70.000  90.000 100.000  90.000
 FRIEDEL'S_LAW=FALSE
 ROTATION_AXIS=  0.999999-0.000100 -0.000200
 OSCILLATION_RANGE=  ********
 NX=  1000  NY=  1100    QX=  0.075000  QY=  0.080000

"""


@pytest.fixture
def read(tmp_path):
    def read(text: str) -> CorrectLpData:
        file = tmp_path / 'CORRECT.LP'
        file.write_text(text)
        return CorrectLpData.from_file(file)

    return read


def test_partial(read):
    data = read(HEADER + INPUT)
    assert data.status == 'partial'
    assert data.xds.build == '20200103'
    assert data.input_params.space_group == gemmi.SpaceGroup('P 1 21 1')
    assert data.input_params.unit_cell == gemmi.UnitCell(50, 60, 70, 90, 100, 90)
    assert data.input_params.friedels_law is False
    assert data.input_params.rotation_axis == [0.999999, -0.0001, -0.0002]
    assert (data.input_params.no_pixels_y, data.input_params.pixel_size_x) == (1100, 0.075)
    # What can't be read is blank, with the usual number of items
    assert data.input_params.oscillation_angle is None
    assert data.input_params.data_range == [None, None]
    assert data.refined_params.unit_cell is None
    assert data.refined_params.unit_cell_esd == [None] * 6
    assert data.isa.params == [None, None]
    assert "OSCILLATION_RANGE: expected 1 number, not '********'" in data.problems
    assert 'DATA_RANGE: not found' in data.problems
    assert data.problems[-2:] == ['The refined parameters are missing', 'The error model (ISa) is missing']


def test_unknown_crystal(read):
    # XDS writes zeros for what it isn't given
    text = INPUT.replace('NUMBER=    4', 'NUMBER=    0').replace(
        '50.000    60.000    70.000', '0.000     0.000     0.000'
    )
    data = read(HEADER + text)
    assert data.input_params.space_group is None and data.input_params.unit_cell is None
    assert 'SPACE_GROUP_NUMBER: There is no space group 0' in data.problems
    assert any(problem.startswith('UNIT_CELL_CONSTANTS: There is no unit cell') for problem in data.problems)


@pytest.mark.parametrize(
    'text, release',
    [
        ('Jan  2, 2020', None),
        ('Jan  2, 2020 v2020.1', '2020.1'),
        ('Jan 2, 2020  v2020.01.1', '2020.01.1'),
        ('v2020.1 Jan 2, 2020', '2020.1'),
    ],
)
def test_version(read, text, release):
    xds = read(HEADER.replace('Jan  2, 2020', text)).xds
    assert (xds.version, xds.release, xds.build) == (date(2020, 1, 2), release, '20200103')


@pytest.mark.parametrize(
    'text, expected, problem',
    [
        ('VERSION unknown v2020.1  BUILT=20200103', (None, '2020.1', '20200103'), 'version: unknown date format: '),
        ('VERSION v2020.1  BUILT=20200103', (None, '2020.1', '20200103'), 'version: unknown date format: '),
        ('VERSION Jan  2, 2020 v2020.1', (date(2020, 1, 2), '2020.1', None), 'build: not found in '),
        ('unknown', (None, None, None), 'version: not found in '),
    ],
)
def test_unknown_version(read, text, expected, problem):
    """The other parts are still read."""
    data = read(HEADER.replace('VERSION Jan  2, 2020  BUILT=20200103', text))
    assert (data.xds.version, data.xds.release, data.xds.build) == expected
    assert data.problems[0].startswith(problem)


def test_round_trip(read):
    data = read(HEADER + INPUT)
    assert CorrectLpData.from_json(data.to_json()) == data


def test_other_file(read, tmp_path):
    with pytest.raises(ValueError, match=r'CORRECT\.LP: it has no output of the CORRECT step'):
        read('')
    with pytest.raises(FileNotFoundError):
        CorrectLpData.from_file(tmp_path / 'missing' / 'CORRECT.LP')
