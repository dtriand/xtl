import pickle

import gemmi
import pytest

from xtl.diffraction.crystals import SpaceGroupField, UnitCellField, compact_sg, to_space_group, to_unit_cell
from xtl_core.options import Option, Options
from xtl_core.options.exceptions import OptionsValidationError

CELL = [50.01, 60, 70, 90, 100.01, 90]


class Crystal(Options):
    unit_cell: UnitCellField | None = Option(default=None)
    space_group: SpaceGroupField | None = Option(default=None)


class TestUnitCell:
    @pytest.mark.parametrize(
        'value',
        [CELL, tuple(CELL), '50.01 60 70 90 100.01 90', ' 50.01, 60,70 , 90, 100.01, 90', gemmi.UnitCell(*CELL)],
    )
    def test_values(self, value):
        assert to_unit_cell(value) == gemmi.UnitCell(*CELL)

    @pytest.mark.parametrize(
        ('value', 'message'),
        [
            ([50, 60, 70], 'six parameters of a unit cell, not 3'),
            ('', 'six parameters'),
            ([50, 60, None, 90, 90, 90], 'must be numbers'),
            ('50 60 x 90 90 90', 'must be numbers'),
            ([0, 60, 70, 90, 90, 90], 'no unit cell with these'),  # a cell of 1 Angstrom in gemmi
            ([-50, 60, 70, 90, 90, 90], 'no unit cell with these'),
            ([50, 60, 70, 10, 100, 170], 'no unit cell with these'),
            ([50, 60, float('nan'), 90, 90, 90], 'no unit cell with these'),
            (gemmi.UnitCell(), 'not set'),
            (50, 'Expected a unit cell'),
        ],
    )
    def test_bad_values(self, value, message):
        with pytest.raises(ValueError, match=message):
            to_unit_cell(value)


class TestSpaceGroup:
    @pytest.mark.parametrize('value', ['P 1 21 1', 'P1211', 'P21', ' P 21 ', '4', 4, gemmi.SpaceGroup('P 1 21 1')])
    def test_values(self, value):
        assert to_space_group(value).xhm() == 'P 1 21 1'

    @pytest.mark.parametrize('value', ['', 'P 99', 0, '0', -1, 231, True, 4.0])
    def test_bad_values(self, value):
        with pytest.raises(ValueError, match='space group'):
            to_space_group(value)

    @pytest.mark.parametrize(
        ('value', 'symbol'),
        [('P 21', 'P1211'), ('R 3', 'H3'), ('H32', 'H32'), ('R 3:R', 'R3'), ('I 41 3 2', 'I4132')],
    )
    def test_compact_sg(self, value, symbol):
        assert compact_sg(to_space_group(value)) == symbol


class TestFields:
    def test_plain_data(self):
        crystal = Crystal(unit_cell=CELL, space_group='R 3:R')
        assert isinstance(crystal.unit_cell, gemmi.UnitCell) and isinstance(crystal.space_group, gemmi.SpaceGroup)
        assert crystal.to_dict() == {'unit_cell': CELL, 'space_group': 'R 3:R'}
        assert Crystal().to_dict() == {'unit_cell': None, 'space_group': None}

    def test_round_trips(self):
        # Every setting is told apart
        for group in gemmi.spacegroup_table():
            crystal = Crystal(unit_cell=CELL, space_group=group)
            assert Crystal.from_json(crystal.to_json()) == crystal
        assert pickle.loads(pickle.dumps(crystal)) == crystal
        assert crystal.model_copy(deep=True) == crystal

    def test_errors(self):
        with pytest.raises(OptionsValidationError, match="There is no space group 'P 99'"):
            Crystal(space_group='P 99')
        crystal = Crystal()
        with pytest.raises(OptionsValidationError, match='six parameters'):
            crystal.unit_cell = [50, 60, 70]
