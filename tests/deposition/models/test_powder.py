from typing import Any

import gemmi
import numpy as np
import pytest

from xtl.deposition.models.diffraction import DiffractionSet, Probe, RadiationSource, Reflections, Wavelength
from xtl.deposition.models.powder import PowderDiffractionSet, PowderProfile
from xtl_core.options import OptionsValidationError

N = 5


def profile(**fields: Any) -> PowderProfile:
    data: dict[str, Any] = {
        'two_theta': np.linspace(2.0, 6.0, N),
        'intensity_meas': [100.0, 150.0, 400.0, 150.0, 100.0],
        'intensity_meas_su': [10.0, 12.2, 20.0, 12.2, 10.0],
        'intensity_calc': [101.0, 149.0, 398.0, 152.0, 99.0],
        'intensity_bkg': [100.0] * N,
        'weight': [0.01, 0.0067, 0.0025, 0.0067, 0.0],
    }
    return PowderProfile.from_dict(data | fields)


def reflections(**fields: Any) -> Reflections:
    data: dict[str, Any] = {
        'hkls': [[1, 0, 0], [0, 2, 0]],
        'wavelength_id': ['1', '1'],
        'columns': {
            'F_squared_meas': [300.0, 120.0],
            'F_squared_sigma': [30.0, 15.0],
            'F_squared_calc': [298.0, 125.0],
            'phase_calc': [0.0, 180.0],
        },
        'unit_cell': gemmi.UnitCell(10, 20, 30, 90, 90, 90),
        'space_group': gemmi.SpaceGroup('P 21 21 21'),
        'sigma_method': 'profile',
    }
    return Reflections.from_dict(data | fields)


SOURCE = RadiationSource(probe=Probe.XRAY, wavelengths=(Wavelength(id='1', value=0.354),))


def dataset(**fields: Any) -> PowderDiffractionSet:
    data: dict[str, Any] = {'id': '1', 'source': SOURCE, 'reflections': reflections(), 'profile': profile()}
    return PowderDiffractionSet.from_dict(data | fields)


class TestPowderProfile:
    def test_profile(self):
        p = profile()
        assert p.no_points == N
        assert p.two_theta.dtype == np.float64
        assert not p.is_counts

    def test_read_only(self):
        with pytest.raises(ValueError):
            profile().intensity_meas[0] = 0.0

    def test_length_mismatch(self):
        with pytest.raises(OptionsValidationError, match=r'one value per point \(5\): weight \(4\)'):
            profile(weight=[1.0] * 4)

    def test_empty(self):
        empty = {k: [] for k in ('two_theta', 'intensity_meas', 'intensity_meas_su', 'intensity_calc')}
        with pytest.raises(OptionsValidationError, match='at least one point'):
            profile(**empty, intensity_bkg=[], weight=[])

    def test_not_increasing(self):
        with pytest.raises(OptionsValidationError, match='increase'):
            profile(two_theta=[2.0, 3.0, 3.0, 4.0, 5.0])

    def test_time_of_flight(self):
        # A TOF histogram's x values are microseconds
        with pytest.raises(OptionsValidationError, match='only constant-wavelength data'):
            profile(two_theta=np.linspace(1000.0, 20000.0, N))

    def test_negative_weight(self):
        with pytest.raises(OptionsValidationError, match='weights'):
            profile(weight=[0.01, -0.01, 0.01, 0.01, 0.01])

    def test_negative_su(self):
        with pytest.raises(OptionsValidationError, match='s.u.s'):
            profile(intensity_meas_su=[10.0, -1.0, 20.0, 12.2, 10.0])

    def test_measured_grid(self):
        p = profile(two_theta_meas=np.linspace(1.999, 5.999, N))
        assert p.two_theta_meas is not None and not p.two_theta_meas.flags.writeable
        assert profile().two_theta_meas is None

    def test_measured_grid_length(self):
        with pytest.raises(OptionsValidationError, match=r'two_theta_meas \(4\)'):
            profile(two_theta_meas=[2.0, 3.0, 4.0, 5.0])

    def test_shape(self):
        with pytest.raises(OptionsValidationError, match='one-dimensional'):
            profile(weight=np.ones((N, 1)))


class TestPowderDiffractionSet:
    def test_dataset(self):
        ds = dataset()
        assert ds.kind == 'powder'
        assert ds.profile.no_points == N
        assert ds.reflections.columns['phase_calc'].tolist() == [0.0, 180.0]

    def test_protocol(self):
        assert isinstance(dataset(), DiffractionSet)

    def test_missing_columns(self):
        columns = {'F_squared_meas': [300.0, 120.0]}
        with pytest.raises(OptionsValidationError, match='need column.*F_squared_sigma, F_squared_calc'):
            dataset(reflections=reflections(columns=columns))

    def test_sigma_method(self):
        with pytest.raises(OptionsValidationError, match='sigma_method'):
            dataset(reflections=reflections(sigma_method=None))

    def test_unknown_wavelength(self):
        # Checked by the base, as for every kind
        with pytest.raises(OptionsValidationError, match='wavelength'):
            dataset(reflections=reflections(wavelength_id=['1', '2']))
