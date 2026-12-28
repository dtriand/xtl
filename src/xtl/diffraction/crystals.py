"""
Unit cells and space groups as fields of |Options|. The values are gemmi's own objects; in
``to_dict()`` and JSON they are a list of six numbers and a symbol, which are read back.

.. |Options| replace:: :class:`Options <xtl_core.options.base.Options>`
"""

from collections.abc import Sequence
import re
from typing import Annotated, Any

from pydantic import BeforeValidator, PlainSerializer

from xtl.shared.dependencies import requires_extra

with requires_extra('extra'):
    import gemmi


def to_unit_cell(value: Any) -> gemmi.UnitCell:
    """
    A unit cell from its six parameters, in Angstroms and degrees: a sequence, or text with
    spaces or commas between them.

    :raises ValueError: If they are not those of a cell. gemmi itself takes any numbers, and
        turns a length of zero into a cell of 1 Angstrom, which it uses for "no cell".
    """
    if isinstance(value, gemmi.UnitCell):
        parameters = value.parameters
        if not value.is_crystal():
            raise ValueError('The unit cell is not set')
    elif isinstance(value, str):
        parameters = re.split(r'\s*,\s*|\s+', value.strip())
    elif isinstance(value, Sequence):
        parameters = value
    else:
        raise ValueError(f'Expected a unit cell or its six parameters, not {value!r}')

    if len(parameters) != 6:
        raise ValueError(f'Expected the six parameters of a unit cell, not {len(parameters)}: {value!r}')
    try:
        parameters = [float(parameter) for parameter in parameters]
    except (TypeError, ValueError):
        raise ValueError(f'The parameters of a unit cell must be numbers: {value!r}') from None
    # NB: The volume is NaN for angles that no cell has, so that it isn't above 0 either
    if not min(parameters) > 0 or not max(parameters[3:]) < 180 or not gemmi.UnitCell(*parameters).volume > 0:
        raise ValueError(f'There is no unit cell with these parameters: {value!r}')
    return value if isinstance(value, gemmi.UnitCell) else gemmi.UnitCell(*parameters)


def to_space_group(value: Any) -> gemmi.SpaceGroup:
    """
    A space group from its symbol, with or without spaces, or its number. `R 3` and `R 3 2`
    are taken as their hexagonal settings, as gemmi does; `R 3:R` is the rhombohedral one.

    :raises ValueError: If there is no such space group.
    """
    if isinstance(value, gemmi.SpaceGroup):
        return value
    if isinstance(value, str):
        value = value.strip()
        if value.isdecimal():
            value = int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        # NB: gemmi turns 0, which is "unknown" in XDS, into P 1
        group = gemmi.find_spacegroup_by_number(value) if 1 <= value <= 230 else None
    elif isinstance(value, str):
        group = gemmi.find_spacegroup_by_name(value) if value else None
    else:
        raise ValueError(f'Expected a space group, its symbol or its number, not {value!r}')
    if group is None:
        raise ValueError(f'There is no space group {value!r}')
    return group


def compact_sg(space_group: gemmi.SpaceGroup) -> str:
    """
    The full symbol of a space group without spaces, as programs take it: ``P1211``. As in
    CCP4, the hexagonal settings of R groups start with H: ``H3``, while ``R3`` is the
    rhombohedral one.
    """
    symbol = space_group.hm.replace(' ', '')
    return f'H{symbol[1:]}' if space_group.ext == 'H' else symbol


def expand_sg(symbol: Any) -> Any:
    """
    A symbol from :func:`compact_sg`, or of a program with the same convention, as
    :func:`to_space_group` takes it: ``R3`` is the rhombohedral setting there, so it becomes
    ``R3:R``. All others are left as they are.
    """
    if isinstance(symbol, str) and re.fullmatch(r'\s*R[^:]*', symbol, flags=re.IGNORECASE):
        return f'{symbol.strip()}:R'
    return symbol


def _parameters(cell: gemmi.UnitCell) -> list[float]:
    return list(cell.parameters)


def _symbol(space_group: gemmi.SpaceGroup) -> str:
    return space_group.xhm()  # with the setting, unlike `hm`


UnitCellField = Annotated[
    gemmi.UnitCell, BeforeValidator(to_unit_cell), PlainSerializer(_parameters, return_type=list[float])
]
"""A field with a :class:`gemmi.UnitCell`, which can be given as in :func:`to_unit_cell`."""

SpaceGroupField = Annotated[
    gemmi.SpaceGroup, BeforeValidator(to_space_group), PlainSerializer(_symbol, return_type=str)
]
"""A field with a :class:`gemmi.SpaceGroup`, which can be given as in :func:`to_space_group`."""
