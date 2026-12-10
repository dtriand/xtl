import pytest
from pint.errors import DimensionalityError

from xtl.units import Q_, smart_units


class TestSmartUnits:
    def test_string_value_to_pint(self):
        assert smart_units('100 cm', 'm') == Q_(1, 'm')

    def test_number_value_to_pint(self):
        assert smart_units(1, 'm') == Q_(1, 'm')
        assert smart_units(1.5, 'm') == Q_(1.5, 'm')

    def test_pint_value_to_pint(self):
        assert smart_units(Q_(100, 'cm'), 'm') == Q_(1, 'm')

    def test_invalid_units(self):
        with pytest.raises(TypeError, match='Must be pint.Quantity, str, int or float.'):
            smart_units([1, 'm'], 'cm')

    @pytest.mark.parametrize(
        'value, expected',
        [('1500 m', '1.5 kilometer'), ('0.002 m', '2.0 millimeter'), ('2 m', '2 meter'), ('-3000 m', '-3.0 kilometer')],
        ids=['kilo', 'milli', 'none', 'negative'],
    )
    def test_pretty(self, value, expected):
        assert str(smart_units(value, 'm', pretty=True)) == expected

    def test_invalid_dimensions(self):
        with pytest.raises(DimensionalityError, match=r"Cannot convert from 'meter' \(\[length\]\) to 'liter'"):
            smart_units('1 m', 'L')
