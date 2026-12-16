r"""
Unit cells of powder histograms under a macroscopic strain.

Some profile functions shift every reflection of a histogram by a quadratic form of its indices, e.g. GSAS's CW
profile function 5,

.. math:: \Delta T = (\delta_{11}h^2 + \delta_{22}k^2 + \delta_{33}l^2 + \delta_{12}hk + \delta_{13}hl
          + \delta_{23}kl)\,d^2\tan\theta

with :math:`T` the position in centidegrees of :math:`2\theta`. Refined for all histograms but one, the
:math:`\delta_{ij}` describe how the lattice of each histogram differs from the phase's, e.g. by thermal expansion.
Since a change of the reciprocal metric moves a reflection by :math:`\Delta(2\theta) = d^2\tan\theta\,\Delta(1/d^2)`
radians, the :math:`\delta_{ij}` add to the reciprocal metric,

.. math:: \frac{1}{d^2} = A_{11}h^2 + A_{22}k^2 + A_{33}l^2 + A_{12}hk + A_{13}hl + A_{23}kl, \qquad
          A'_{ij} = A_{ij} + \frac{\pi}{18000}\,\delta_{ij}

and each histogram has the unit cell of its own metric :math:`A'`. A positive :math:`\delta_{ij}` moves reflections
to higher angles, so it shrinks the cell.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields

import gemmi

__all__ = ['CENTIDEGREES', 'Dij', 'independent_terms', 'strained_cell']

CENTIDEGREES = math.pi / 18000
"""Radians per centidegree, the unit of the :math:`\\delta_{ij}`"""

_TERMS = ('D11', 'D22', 'D33', 'D12', 'D13', 'D23')

# The cross term of a monoclinic cell, by its unique axis
_MONOCLINIC_CROSS_TERM = {'a': 'D23', 'b': 'D13', 'c': 'D12'}


@dataclass(frozen=True)
class Dij:
    """
    The coefficients :math:`\\delta_{ij}` of the peak shift of a strained lattice, in centidegrees, as the triclinic
    form :math:`\\delta_{11}h^2 + \\delta_{22}k^2 + \\delta_{33}l^2 + \\delta_{12}hk + \\delta_{13}hl + \\delta_{23}kl`.
    Coefficients that symmetry ties together hold the same value: :meth:`from_terms` fills them in.
    """

    D11: float = 0.0
    """Coefficient of :math:`h^2`"""
    D22: float = 0.0
    """Coefficient of :math:`k^2`"""
    D33: float = 0.0
    """Coefficient of :math:`l^2`"""
    D12: float = 0.0
    """Coefficient of :math:`hk`"""
    D13: float = 0.0
    """Coefficient of :math:`hl`"""
    D23: float = 0.0
    """Coefficient of :math:`kl`"""

    @classmethod
    def from_terms(cls, spacegroup: gemmi.SpaceGroup, terms: Mapping[str, float]) -> 'Dij':
        """
        The coefficients from the independent terms of the space group's Laue class, e.g. ``{'D11': 0.1}`` for a cubic
        group, which gives :math:`\\delta_{11}(h^2 + k^2 + l^2)`.

        :param spacegroup: The space group
        :param terms: The independent terms, by name (see :func:`independent_terms`)
        :raises ValueError: If the terms aren't the independent ones of the Laue class
        """
        expected = independent_terms(spacegroup)
        if set(terms) != set(expected):
            raise ValueError(
                f'Laue class {spacegroup.laue_str()} ({spacegroup.hm}) has the strain terms {", ".join(expected)}, '
                f'not {", ".join(terms) or "none"}'
            )
        d = dict(terms)
        laue = spacegroup.laue_str()
        if laue in ('m-3', 'm-3m'):
            d['D22'] = d['D33'] = d['D11']
        elif laue in ('-3', '-3m') and spacegroup.ext == 'R':
            d['D22'] = d['D33'] = d['D11']
            d['D13'] = d['D23'] = d['D12']
        elif laue in ('6/m', '6/mmm', '-3', '-3m'):
            d['D22'] = d['D12'] = d['D11']
        elif laue in ('4/m', '4/mmm'):
            d['D22'] = d['D11']
        return cls(**d)

    def as_dict(self) -> dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @property
    def is_zero(self) -> bool:
        return not any(self.as_dict().values())


def independent_terms(spacegroup: gemmi.SpaceGroup) -> tuple[str, ...]:
    """
    The independent strain terms of the space group's Laue class, in the order of the triclinic form: ``D11`` for
    cubic; ``D11, D33`` for hexagonal, trigonal (hexagonal axes) and tetragonal; ``D11, D12`` for trigonal on
    rhombohedral axes; ``D11, D22, D33`` for orthorhombic; ``D11, D22, D33`` and the cross term of the unique axis for
    monoclinic (``D13`` for b); all six for triclinic.

    :param spacegroup: The space group
    """
    laue = spacegroup.laue_str()
    if laue in ('m-3', 'm-3m'):
        return ('D11',)
    if laue in ('-3', '-3m') and spacegroup.ext == 'R':
        return 'D11', 'D12'
    if laue in ('6/m', '6/mmm', '-3', '-3m', '4/m', '4/mmm'):
        return 'D11', 'D33'
    if laue == 'mmm':
        return 'D11', 'D22', 'D33'
    if laue == '2/m':
        axis = spacegroup.qualifier.lstrip('-')[:1]
        cross = _MONOCLINIC_CROSS_TERM[axis]
        return tuple(t for t in _TERMS if t in ('D11', 'D22', 'D33', cross))
    return _TERMS


def strained_cell(cell: gemmi.UnitCell, dij: Dij) -> gemmi.UnitCell:
    """
    The unit cell of a histogram whose reflections are shifted by ``dij`` from those of ``cell``.

    :param cell: The phase's unit cell
    :param dij: The coefficients of the shift, e.g. from :meth:`Dij.from_terms`
    :raises ValueError: If the shift is too large for a cell (a metric that isn't positive definite)
    """
    if dij.is_zero:
        return gemmi.UnitCell(*cell.parameters)
    r = cell.reciprocal()
    cos_alpha, cos_beta, cos_gamma = (math.cos(math.radians(x)) for x in (r.alpha, r.beta, r.gamma))
    a11 = r.a**2 + CENTIDEGREES * dij.D11
    a22 = r.b**2 + CENTIDEGREES * dij.D22
    a33 = r.c**2 + CENTIDEGREES * dij.D33
    a12 = 2 * r.a * r.b * cos_gamma + CENTIDEGREES * dij.D12
    a13 = 2 * r.a * r.c * cos_beta + CENTIDEGREES * dij.D13
    a23 = 2 * r.b * r.c * cos_alpha + CENTIDEGREES * dij.D23
    if min(a11, a22, a33) <= 0:
        raise ValueError(f'Strain {dij} leaves no unit cell for {cell}')
    a, b, c = math.sqrt(a11), math.sqrt(a22), math.sqrt(a33)
    cosines = (a23 / (2 * b * c), a13 / (2 * a * c), a12 / (2 * a * b))
    if any(abs(x) >= 1 for x in cosines):
        raise ValueError(f'Strain {dij} leaves no unit cell for {cell}')
    angles = (math.degrees(math.acos(x)) for x in cosines)
    return gemmi.UnitCell(a, b, c, *angles).reciprocal()
