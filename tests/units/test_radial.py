import pytest

from xtl.units.scattering.radial import RadialPhysicalUnits, RadialUnits


@pytest.mark.parametrize('unit', [*RadialPhysicalUnits, *RadialUnits], ids=lambda unit: unit.repr)
def test_pretty(unit):
    """The same as the plain form, with characters that most fonts of terminals have: not U+212B or a raised minus."""
    plain = unit.pretty
    for character, replacement in {'\u00c5': 'A', '\u00b2': '^2', '\u2074': '^4', '\u03b8': 'theta'}.items():
        plain = plain.replace(character, replacement)
    assert plain.replace('\u00b0', 'deg') == unit.repr
    assert 'A' not in unit.pretty
