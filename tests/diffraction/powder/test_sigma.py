import numpy as np
import pytest

from xtl.diffraction.powder.peak_shapes import gaussian
from xtl.diffraction.powder.sigma import peak_groups, reflection_groups, sigma_profile, sigma_sqrt

# A synthetic pattern: an isolated strong reflection at 12°, two overlapped ones at 15.00° and 15.05°, and a weak one
# at 18° whose observed counts are pure background
REFL_TTHETA = np.array([12.0, 15.0, 15.05, 18.0])
F2 = np.array([100.0, 30.0, 20.0, 1.0])
BKG = 50.0


def pattern(f2_scale: float = 1.0, **kwargs) -> dict:
    ttheta = np.linspace(10, 20, 2001)
    bragg = sum(f2 * gaussian(ttheta, x0, 1.0, 0.1) for x0, f2 in zip(REFL_TTHETA, F2))
    y_calc = BKG + bragg
    y_obs = y_calc - F2[3] * gaussian(ttheta, REFL_TTHETA[3], 1.0, 0.1)
    values = dict(
        ttheta=ttheta,
        y_obs=y_obs,
        y_sigma=np.sqrt(y_obs),
        y_bkg=np.full_like(ttheta, BKG),
        y_calc=y_calc,
        refl_ttheta=REFL_TTHETA,
        f2_meas=F2 * f2_scale,
        f2_calc=F2 * f2_scale,
    )
    return values | kwargs


class TestSigmaSqrt:
    def test_values(self):
        assert sigma_sqrt(np.array([4.0, 9.0])).tolist() == [2.0, 3.0]

    def test_zero_takes_smallest(self):
        assert sigma_sqrt(np.array([0.0, 4.0, 9.0])).tolist() == [2.0, 2.0, 3.0]

    def test_negative_as_zero(self):
        assert sigma_sqrt(np.array([-1.0, 16.0])).tolist() == [4.0, 4.0]

    def test_all_zero(self):
        assert sigma_sqrt(np.zeros(3)).tolist() == [0.0, 0.0, 0.0]

    def test_list(self):
        assert sigma_sqrt([1, 4]).tolist() == [1.0, 2.0]


class TestPeakGroups:
    def test_split_at_minima(self):
        y = np.array([0, 1, 5, 1, 0.5, 2, 6, 2, 0, 0])
        assert peak_groups(y).tolist() == [-1, 0, 0, 0, 1, 1, 1, 1, -1, -1]

    def test_shallow_valley_splits(self):
        # No valley merge: even a 1% dip splits
        y = np.array([1, 5, 4.95, 5, 1])
        assert peak_groups(y).tolist() == [0, 0, 1, 1, 1]

    def test_flat_valley(self):
        y = np.array([3, 1, 1, 3])
        assert peak_groups(y).tolist() == [0, 0, 1, 1]

    def test_excluded_points_split(self):
        y = np.array([1, 2, 3, 2, 1])
        valid = np.array([True, True, False, True, True])
        assert peak_groups(y, valid).tolist() == [0, 0, -1, 1, 1]

    def test_starts_at_first_point(self):
        assert peak_groups(np.array([2, 1, 0])).tolist() == [0, 0, -1]

    def test_no_bragg_intensity(self):
        assert peak_groups(np.zeros(4)).tolist() == [-1, -1, -1, -1]


class TestReflectionGroups:
    groups = np.array([-1, 0, 0, 1, 1, -1, 2, 2, -1])
    ttheta = np.arange(9.0)

    def test_nearest(self):
        assert reflection_groups(self.groups, self.ttheta, [1.2, 3.9, 7.0]).tolist() == [0, 1, 2]

    def test_in_gap(self):
        # 5.0 is a gap between point 4 (group 1) and point 6 (group 2); ties go to the left
        assert reflection_groups(self.groups, self.ttheta, [5.0, 4.6, 5.4]).tolist() == [1, 1, 2]

    def test_outside(self):
        assert reflection_groups(self.groups, self.ttheta, [-5.0, 20.0]).tolist() == [0, 2]

    def test_single_grouped_point(self):
        groups = np.array([-1, 0, -1])
        assert reflection_groups(groups, np.arange(3.0), [0.0, 2.0]).tolist() == [0, 0]

    def test_no_groups(self):
        with pytest.raises(ValueError, match='No points with calculated Bragg intensity'):
            reflection_groups(np.full(3, -1), np.arange(3.0), [1.0])


class TestSigmaProfile:
    def test_groups(self):
        result = sigma_profile(**pattern())
        assert result.n_groups == 3
        assert result.group[1] == result.group[2]

    def test_scales_with_f2(self):
        a = sigma_profile(**pattern())
        b = sigma_profile(**pattern(f2_scale=1000.0))
        np.testing.assert_allclose(b.sigma, 1000.0 * a.sigma)

    def test_gof(self):
        a = sigma_profile(**pattern())
        b = sigma_profile(**pattern(gof=1.5))
        np.testing.assert_allclose(b.sigma, 1.5 * a.sigma)

    def test_overlapped_share_relative_error(self):
        rel = sigma_profile(**pattern()).sigma / F2
        assert rel[1] == pytest.approx(rel[2])

    def test_isolated_strong_better(self):
        rel = sigma_profile(**pattern()).sigma / F2
        assert rel[0] < rel[1]

    def test_weak_group_from_model(self):
        result = sigma_profile(**pattern())
        assert result.n_model_scaled == 1
        assert result.sigma[3] > 0

    def test_zero_f2_from_model(self):
        f2 = F2.copy()
        f2[0] = 0.0
        result = sigma_profile(**pattern(f2_meas=f2))
        assert result.n_model_scaled == 2
        np.testing.assert_allclose(result.sigma[0], sigma_profile(**pattern()).sigma[0], rtol=1e-3)

    def test_excluded_points(self):
        p = pattern()
        weights = np.where(p['ttheta'] > 17, 0.0, 1.0)
        result = sigma_profile(**pattern(weights=weights))
        assert (result.n_groups, result.n_outside) == (2, 1)
        assert result.group[3] == result.group[1]

    def test_outside(self):
        result = sigma_profile(**pattern(refl_ttheta=np.array([12.0, 15.0, 15.05, 25.0])))
        assert result.n_outside == 1

    def test_nan_points_left_out(self):
        p = pattern()
        y_obs = p['y_obs'].copy()
        y_obs[:10] = np.nan
        result = sigma_profile(**pattern(y_obs=y_obs))
        assert np.isfinite(result.sigma).all()

    def test_no_bragg_intensity(self):
        p = pattern()
        with pytest.raises(ValueError, match='No points with calculated Bragg intensity'):
            sigma_profile(**pattern(y_calc=p['y_bkg']))
