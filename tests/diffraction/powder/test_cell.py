import math

import gemmi
import numpy as np
import pytest

from xtl.diffraction.powder.cell import CENTIDEGREES, Dij, independent_terms, strained_cell

HKLS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (2, -1, 3), (-3, 2, 1)]


def inverse_d2(cell: gemmi.UnitCell) -> np.ndarray:
    return np.array([1 / cell.calculate_d(list(hkl)) ** 2 for hkl in HKLS])


def shift(dij: Dij) -> np.ndarray:
    """κ (δ11 h² + δ22 k² + δ33 l² + δ12 hk + δ13 hl + δ23 kl) of each reflection."""
    return np.array(
        [
            CENTIDEGREES
            * (
                dij.D11 * h * h
                + dij.D22 * k * k
                + dij.D33 * l * l
                + dij.D12 * h * k
                + dij.D13 * h * l
                + dij.D23 * k * l
            )
            for h, k, l in HKLS  # noqa: E741
        ]
    )


class TestIndependentTerms:
    @pytest.mark.parametrize(
        'hm, terms',
        [
            ('I 21 3', ('D11',)),
            ('F m -3 m', ('D11',)),
            ('P 61 2 2', ('D11', 'D33')),
            ('P 31 2 1', ('D11', 'D33')),
            ('R 3 :H', ('D11', 'D33')),
            ('R 3 :R', ('D11', 'D12')),
            ('P 43 21 2', ('D11', 'D33')),
            ('P 21 21 21', ('D11', 'D22', 'D33')),
            ('P 1 21 1', ('D11', 'D22', 'D33', 'D13')),
            ('C 1 2 1', ('D11', 'D22', 'D33', 'D13')),
            ('P 1 1 21', ('D11', 'D22', 'D33', 'D12')),
            ('P 21 1 1', ('D11', 'D22', 'D33', 'D23')),
            ('P 1', ('D11', 'D22', 'D33', 'D12', 'D13', 'D23')),
        ],
        ids=[
            'cubic',
            'cubic-m3m',
            'hexagonal',
            'trigonal',
            'rhombohedral-hexagonal-axes',
            'rhombohedral-axes',
            'tetragonal',
            'orthorhombic',
            'monoclinic-b',
            'monoclinic-b-centred',
            'monoclinic-c',
            'monoclinic-a',
            'triclinic',
        ],
    )
    def test_terms(self, hm, terms):
        assert independent_terms(gemmi.SpaceGroup(hm)) == terms


class TestDij:
    @pytest.mark.parametrize(
        'hm, terms, expected',
        [
            ('I 21 3', {'D11': 1.0}, Dij(1.0, 1.0, 1.0)),
            ('P 61 2 2', {'D11': 1.0, 'D33': 2.0}, Dij(1.0, 1.0, 2.0, D12=1.0)),
            ('R 3 :R', {'D11': 1.0, 'D12': 2.0}, Dij(1.0, 1.0, 1.0, 2.0, 2.0, 2.0)),
            ('P 43 21 2', {'D11': 1.0, 'D33': 2.0}, Dij(1.0, 1.0, 2.0)),
            ('P 1 21 1', {'D11': 1.0, 'D22': 2.0, 'D33': 3.0, 'D13': 4.0}, Dij(1.0, 2.0, 3.0, D13=4.0)),
        ],
        ids=['cubic', 'hexagonal', 'rhombohedral', 'tetragonal', 'monoclinic'],
    )
    def test_from_terms(self, hm, terms, expected):
        assert Dij.from_terms(gemmi.SpaceGroup(hm), terms) == expected

    @pytest.mark.parametrize(
        'terms', [{'D11': 1.0, 'D22': 1.0}, {}, {'D22': 1.0}], ids=['too-many', 'none', 'other-term']
    )
    def test_wrong_terms(self, terms):
        with pytest.raises(ValueError, match=r'Laue class m-3 \(I 21 3\) has the strain terms D11, not'):
            Dij.from_terms(gemmi.SpaceGroup('I 21 3'), terms)

    def test_zero(self):
        assert Dij().is_zero and not Dij(D23=1e-6).is_zero


class TestStrainedCell:
    def test_cubic(self):
        cell, d11 = gemmi.UnitCell(78.86, 78.86, 78.86, 90, 90, 90), -2.5e-3
        strained = strained_cell(cell, Dij(d11, d11, d11))
        expected = 78.86 / math.sqrt(1 + CENTIDEGREES * d11 * 78.86**2)
        assert strained.parameters == pytest.approx((expected,) * 3 + (90.0,) * 3)

    def test_positive_shrinks(self):
        cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
        assert strained_cell(cell, Dij(1e-3, 1e-3, 1e-3)).a < 50 < strained_cell(cell, Dij(-1e-3, -1e-3, -1e-3)).a

    @pytest.mark.parametrize(
        'cell, dij',
        [
            ((40, 50, 60, 80, 95, 110), Dij(1e-3, -2e-3, 3e-3, 4e-4, -5e-4, 6e-4)),
            ((40, 50, 60, 90, 105, 90), Dij(1e-3, -2e-3, 3e-3, D13=-5e-4)),
            ((60, 60, 90, 90, 90, 120), Dij(1e-3, 1e-3, -2e-3, D12=1e-3)),
        ],
        ids=['triclinic', 'monoclinic', 'hexagonal'],
    )
    def test_metric_shift(self, cell, dij):
        # Every reflection moves by the shift's change of 1/d²
        cell = gemmi.UnitCell(*cell)
        np.testing.assert_allclose(inverse_d2(strained_cell(cell, dij)) - inverse_d2(cell), shift(dij), atol=1e-12)

    def test_keeps_symmetry(self):
        strained = strained_cell(gemmi.UnitCell(60, 60, 90, 90, 90, 120), Dij(1e-3, 1e-3, -2e-3, D12=1e-3))
        assert (strained.a, strained.alpha, strained.beta, strained.gamma) == pytest.approx(
            (strained.b, 90.0, 90.0, 120.0)
        )

    def test_zero(self):
        cell = gemmi.UnitCell(40, 50, 60, 80, 95, 110)
        assert strained_cell(cell, Dij()).parameters == cell.parameters

    def test_too_large(self):
        with pytest.raises(ValueError, match='leaves no unit cell'):
            strained_cell(gemmi.UnitCell(50, 50, 50, 90, 90, 90), Dij(-10.0, -10.0, -10.0))
