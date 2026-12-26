r"""
Unit cells of powder histograms under a macroscopic strain.

Some profile functions shift every reflection of a histogram by a quadratic form of its indices, e.g. GSAS's CW
profile function 5,

.. math:: \Delta T = (\delta_{11}h^2 + \delta_{22}k^2 + \delta_{33}l^2 + \delta_{12}hk + \delta_{13}hl
          + \delta_{23}kl)\,d^2\tan\theta

with :math:`T` the position in centidegrees of :math:`2\theta`. Refined for all histograms but one, the
:math:`\delta_{ij}` describe how the lattice of each histogram differs from the phase's, e.g. by thermal expansion.
GSAS moves each reflection by :math:`-\Delta T`: a positive :math:`\delta_{ij}` moves reflections to lower angles, and
so enlarges the cell. Since a change of the reciprocal metric moves a reflection by
:math:`\Delta(2\theta) = d^2\tan\theta\,\Delta(1/d^2)` radians, the :math:`\delta_{ij}` come off the reciprocal metric,

.. math:: \frac{1}{d^2} = A_{11}h^2 + A_{22}k^2 + A_{33}l^2 + A_{12}hk + A_{13}hl + A_{23}kl, \qquad
          A'_{ij} = A_{ij} - \frac{\pi}{18000}\,\delta_{ij}

and each histogram has the unit cell of its own metric :math:`A'`.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import cast

from xtl.shared.dependencies import requires_extra

with requires_extra('extra'):
    import gemmi

__all__ = [
    'CENTIDEGREES',
    'Dij',
    'cell_parameters',
    'cell_volume_su',
    'independent_terms',
    'strained_cell',
    'strained_cell_su',
]

CENTIDEGREES = math.pi / 18000
"""Radians per centidegree, the unit of the :math:`\\delta_{ij}`"""

_TERMS = ('D11', 'D22', 'D33', 'D12', 'D13', 'D23')

# The cross term of a monoclinic cell, by its unique axis
_MONOCLINIC_CROSS_TERM = {'a': 'D23', 'b': 'D13', 'c': 'D12'}

# The angle of a monoclinic cell that isn't 90°, by its unique axis, as an index into (a, b, c, α, β, γ)
_MONOCLINIC_ANGLE = {'a': 3, 'b': 4, 'c': 5}

# A step of a numerical derivative, as a fraction of the s.u. of what is varied
_STEP = 1e-3

SU = float | None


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
    a11 = r.a**2 - CENTIDEGREES * dij.D11
    a22 = r.b**2 - CENTIDEGREES * dij.D22
    a33 = r.c**2 - CENTIDEGREES * dij.D33
    a12 = 2 * r.a * r.b * cos_gamma - CENTIDEGREES * dij.D12
    a13 = 2 * r.a * r.c * cos_beta - CENTIDEGREES * dij.D13
    a23 = 2 * r.b * r.c * cos_alpha - CENTIDEGREES * dij.D23
    if min(a11, a22, a33) <= 0:
        raise ValueError(f'Strain {dij} leaves no unit cell for {cell}')
    a, b, c = math.sqrt(a11), math.sqrt(a22), math.sqrt(a33)
    cosines = (a23 / (2 * b * c), a13 / (2 * a * c), a12 / (2 * a * b))
    if any(abs(x) >= 1 for x in cosines):
        raise ValueError(f'Strain {dij} leaves no unit cell for {cell}')
    angles = (math.degrees(math.acos(x)) for x in cosines)
    return gemmi.UnitCell(a, b, c, *angles).reciprocal()


def cell_parameters(spacegroup: gemmi.SpaceGroup) -> tuple[tuple[int, ...], ...]:
    """
    The independent parameters of the space group's cell, each as the indices into ``(a, b, c, α, β, γ)`` of the
    parameters that symmetry makes equal to it, e.g. ``((0, 1, 2),)`` for a cubic cell; parameters fixed by symmetry
    (90° and 120° angles) are in none.

    :param spacegroup: The space group
    """
    laue = spacegroup.laue_str()
    if laue in ('m-3', 'm-3m'):
        return ((0, 1, 2),)
    if laue in ('-3', '-3m') and spacegroup.ext == 'R':
        return (0, 1, 2), (3, 4, 5)
    if laue in ('6/m', '6/mmm', '-3', '-3m', '4/m', '4/mmm'):
        return (0, 1), (2,)
    if laue == 'mmm':
        return (0,), (1,), (2,)
    if laue == '2/m':
        axis = spacegroup.qualifier.lstrip('-')[:1]
        return (0,), (1,), (2,), (_MONOCLINIC_ANGLE[axis],)
    return tuple((i,) for i in range(6))


def strained_cell_su(
    cell: gemmi.UnitCell,
    cell_su: tuple[SU, SU, SU, SU, SU, SU],
    spacegroup: gemmi.SpaceGroup,
    terms: Mapping[str, float],
    terms_su: Mapping[str, SU],
) -> tuple[SU, SU, SU, SU, SU, SU]:
    r"""
    The s.u.s of the strained cell of :func:`strained_cell`, propagated to first order from the s.u.s of the phase's
    cell and of the strain terms, without their covariances, which the refinement programs don't list:

    .. math:: \sigma^2(p'_k) = \sum_j \left(\frac{\partial p'_k}{\partial u_j}\right)^2 \sigma^2(u_j)
              + \sum_m \left(\frac{\partial p'_k}{\partial \delta_m}\right)^2 \sigma^2(\delta_m)

    over the independent cell parameters :math:`u_j` (see :func:`cell_parameters`) and the independent strain terms
    :math:`\delta_m`, with numerical derivatives. As the phase's cell and the strain terms are refined together, and
    are correlated, this is an estimate.

    :param cell: The phase's unit cell
    :param cell_su: s.u.s of the phase's a, b, c, α, β, γ; ``None`` for one fixed or not refined
    :param spacegroup: The space group
    :param terms: The independent strain terms, by name, as :meth:`Dij.from_terms` takes them
    :param terms_su: Their s.u.s, by name; ``None`` (or missing) for one not refined
    :return: s.u.s of the strained a, b, c, α, β, γ; ``None`` for a parameter fixed by symmetry, or with no s.u. to
        propagate
    """
    sus = _propagate(lambda c: c.parameters, cell, cell_su, spacegroup, terms, terms_su)
    free = {i for indices in cell_parameters(spacegroup) for i in indices}
    return cast(tuple[SU, SU, SU, SU, SU, SU], tuple(su if k in free else None for k, su in enumerate(sus)))


def cell_volume_su(
    cell: gemmi.UnitCell,
    cell_su: tuple[SU, SU, SU, SU, SU, SU],
    spacegroup: gemmi.SpaceGroup,
    terms: Mapping[str, float] | None = None,
    terms_su: Mapping[str, SU] | None = None,
) -> SU:
    """
    The s.u. of the volume of a cell, or of its strained cell (see :func:`strained_cell`), propagated as in
    :func:`strained_cell_su`: from the independent parameters of the cell, so that those symmetry ties together count
    once (:math:`\\sigma(V) = 3a^2\\sigma(a)` for a cubic cell), and from the strain terms.

    :param cell: The (phase's) unit cell
    :param cell_su: s.u.s of its a, b, c, α, β, γ; ``None`` for one fixed or not refined
    :param spacegroup: The space group
    :param terms: The independent strain terms of a strained cell, by name; none for the cell itself
    :param terms_su: Their s.u.s, by name; ``None`` (or missing) for one not refined
    :return: ``None`` if there is no s.u. to propagate
    """
    return _propagate(lambda c: (c.volume,), cell, cell_su, spacegroup, terms or {}, terms_su or {})[0]


def _propagate(
    quantities: Callable[[gemmi.UnitCell], tuple[float, ...]],
    cell: gemmi.UnitCell,
    cell_su: tuple[SU, SU, SU, SU, SU, SU],
    spacegroup: gemmi.SpaceGroup,
    terms: Mapping[str, float],
    terms_su: Mapping[str, SU],
) -> list[SU]:
    """
    The s.u.s of quantities of the (strained) cell, propagated to first order without covariances, with numerical
    derivatives; ``None`` for a quantity with nothing to propagate.
    """

    def evaluate(params: Sequence[float], strain: Mapping[str, float]) -> tuple[float, ...]:
        base = gemmi.UnitCell(*params)
        return quantities(strained_cell(base, Dij.from_terms(spacegroup, strain)) if strain else base)

    n = len(evaluate(cell.parameters, terms))
    variances, known = [0.0] * n, [False] * n

    def add(su: float, up: tuple[float, ...], down: tuple[float, ...], step: float) -> None:
        for k, (p, m) in enumerate(zip(up, down, strict=True)):
            variances[k] += ((p - m) / (2 * step) * su) ** 2
            known[k] = True

    for indices in cell_parameters(spacegroup):
        su = cell_su[indices[0]]
        if not su:
            continue
        step = su * _STEP
        up, down = list(cell.parameters), list(cell.parameters)
        for i in indices:
            up[i] += step
            down[i] -= step
        add(su, evaluate(up, terms), evaluate(down, terms), step)
    for name in terms:
        su = terms_su.get(name)
        if not su:
            continue
        step = su * _STEP
        add(
            su,
            evaluate(cell.parameters, {**terms, name: terms[name] + step}),
            evaluate(cell.parameters, {**terms, name: terms[name] - step}),
            step,
        )
    return [math.sqrt(v) if k else None for v, k in zip(variances, known, strict=True)]
