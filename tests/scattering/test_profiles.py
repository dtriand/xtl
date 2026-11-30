import numpy as np
import pytest

from xtl.datasets.scattering import (
    AngleQInverseNanometerDtype,
    IntensityArbitraryDtype,
    IntensitySigmaArbitraryDtype,
)
from tests.conftest import DATA_DIR
from xtl.scattering.files import AtsasDatScatteringFile
from xtl.scattering.profiles import ScatteringProfile
from xtl.units.scattering.radial import RadialUnits

SAMPLE = DATA_DIR / 'scattering' / 'atsas' / 'BSA_HEPES_0007_sample.dat'

Q = np.array([0.1, 0.2, 0.5, 1.0])
I = np.array([4.0, 2.0, -1.0, 0.5])  # noqa: E741
SIGMA = np.array([0.4, 0.1, 0.2, 0.05])


def make_profile(sigma: bool = True) -> ScatteringProfile:
    columns = ('q', 'I', 'sigma') if sigma else ('q', 'I')
    dtypes = {'q': AngleQInverseNanometerDtype(), 'I': IntensityArbitraryDtype()}
    if sigma:
        dtypes['sigma'] = IntensitySigmaArbitraryDtype()
    rows = list(zip(Q, I, SIGMA)) if sigma else list(zip(Q, I))
    return ScatteringProfile(rows, columns=columns, dtypes=dtypes, radial_col='q')


class TestScatteringProfile:
    def test_columns(self):
        profile = make_profile()
        assert profile.no_datapoints == 4
        assert profile.no_columns == 3
        assert profile.sigma is not None
        assert make_profile(sigma=False).sigma is None

    class TestGetRadialArray:
        def test_default_units(self):
            np.testing.assert_allclose(make_profile().get_radial_array(), Q)

        @pytest.mark.parametrize(
            'units, expected',
            [(RadialUnits.Q_NM, Q), (RadialUnits.Q_A, Q / 10), (RadialUnits.D_NM, 2 * np.pi / Q)],
            ids=['q_nm', 'q_A', 'd_nm'],
        )
        def test_units(self, units, expected):
            np.testing.assert_allclose(make_profile().get_radial_array(units), expected)

    class TestGetGuinierArray:
        def test_values(self):
            x, y, e = make_profile().get_guinier_array()
            positive = I > 0
            np.testing.assert_allclose(x, Q**2)
            np.testing.assert_allclose(y[positive], np.log(I[positive]))
            np.testing.assert_allclose(e[positive], SIGMA[positive] / I[positive])

        def test_non_positive_intensity_is_nan(self):
            _, y, e = make_profile().get_guinier_array()
            assert np.isnan(y[2])
            assert np.isnan(e[2])

        def test_without_sigma(self):
            _, _, e = make_profile(sigma=False).get_guinier_array()
            assert np.all(np.isnan(e))

        def test_units(self):
            x, _, _ = make_profile().get_guinier_array(RadialUnits.Q_A)
            np.testing.assert_allclose(x, (Q / 10) ** 2)

    class TestGetKratkyArray:
        def test_values(self):
            x, y, e = make_profile().get_kratky_array()
            np.testing.assert_allclose(x, Q**2)
            np.testing.assert_allclose(y, Q**2 * I)
            np.testing.assert_allclose(e, Q**2 * SIGMA)

        def test_without_sigma(self):
            _, _, e = make_profile(sigma=False).get_kratky_array()
            assert np.all(np.isnan(e))

    class TestGetPorodArray:
        def test_values(self):
            x, y, e = make_profile().get_porod_array()
            np.testing.assert_allclose(x, Q**4)
            np.testing.assert_allclose(y, Q**4 * I)
            np.testing.assert_allclose(e, Q**4 * SIGMA)

        def test_without_sigma(self):
            _, _, e = make_profile(sigma=False).get_porod_array()
            assert np.all(np.isnan(e))

    class TestFiles:
        def test_from_file(self):
            profile = ScatteringProfile.from_file(SAMPLE)
            assert isinstance(profile, ScatteringProfile)
            assert profile.metadata.sample_code == 'BSA_HEPES'

        def test_round_trip(self, tmp_path):
            profile = ScatteringProfile.from_file(SAMPLE)
            written = profile.to_file(tmp_path / 'out.dat', metadata={'creator': 'crystallix'})
            assert isinstance(written, AtsasDatScatteringFile)
            result = ScatteringProfile.from_file(written.file)
            np.testing.assert_array_equal(result.get_radial_array(), profile.get_radial_array())
            assert result.metadata.creator == 'crystallix'

        def test_to_file_with_file_type(self, tmp_path):
            written = make_profile().to_file(tmp_path / 'out.txt', file_type='atsas_dat')
            assert isinstance(written, AtsasDatScatteringFile)
            assert written.file.suffix == '.txt'

        def test_to_file_existing_file(self):
            with pytest.raises(FileExistsError):
                make_profile().to_file(SAMPLE)
