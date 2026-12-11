from typing import Any, ClassVar

import gemmi
import numpy as np
import pytest

from xtl.deposition.models.diffraction import (
    DiffractionSet,
    DiffractionSetBase,
    Probe,
    RadiationSource,
    Reflections,
    SourceClass,
    Wavelength,
)
from xtl_core.options import OptionsValidationError

CELL = gemmi.UnitCell(10, 20, 30, 90, 90, 90)
GROUP = gemmi.SpaceGroup('P 21 21 21')

# A Cu Kα doublet, as a lab powder diffractometer gives it
KA1 = Wavelength(id='1', value=1.5406, weight=1.0, label='Cu Kα1')
KA2 = Wavelength(id='2', value=1.5444, weight=0.5, label='Cu Kα2')


def lab(**fields: Any) -> RadiationSource:
    return RadiationSource.from_dict({'probe': Probe.XRAY, 'wavelengths': (KA1, KA2), 'target': 'Cu'} | fields)


def reflections(**fields: Any) -> Reflections:
    data: dict[str, Any] = {
        'hkls': [[1, 0, 0], [0, 2, 0], [1, 0, 0]],
        'wavelength_id': ['1', '1', '2'],
        'columns': {'F_squared_meas': [10.0, 20.0, 5.0], 'F_squared_sigma': [1.0, 2.0, 0.5]},
        'unit_cell': CELL,
        'space_group': GROUP,
    }
    return Reflections.from_dict(data | fields)


class Dataset(DiffractionSetBase):
    """A kind of dataset for the tests, with nothing of its own."""

    kind: ClassVar[str] = 'test'


class TestSourceClass:
    def test_values_as_mmcif(self):
        assert str(SourceClass.ROTATING_ANODE) == 'ROTATING ANODE'
        assert len(SourceClass) == 9

    @pytest.mark.parametrize(
        'source, probe',
        [
            (SourceClass.SYNCHROTRON, Probe.XRAY),
            (SourceClass.SEALED_TUBE, Probe.XRAY),
            (SourceClass.SPALLATION_SOURCE, Probe.NEUTRON),
            (SourceClass.ELECTRON_DIFFRACTOMETER, Probe.ELECTRON),
        ],
    )
    def test_probe(self, source, probe):
        assert source.probe is probe


class TestWavelength:
    def test_defaults(self):
        w = Wavelength(id='1', value=0.9792)
        assert (w.weight, w.label) == (1.0, None)

    @pytest.mark.parametrize('field', [{'value': 0.0}, {'weight': 0.0}, {'id': ''}])
    def test_invalid(self, field):
        with pytest.raises(OptionsValidationError):
            Wavelength.from_dict({'id': '1', 'value': 1.0} | field)


class TestRadiationSource:
    def test_lab(self):
        source = lab()
        assert source.primary is KA1
        assert source.source_class is None

    def test_synchrotron(self):
        source = RadiationSource(
            source_class=SourceClass.SYNCHROTRON,
            synchrotron_site='ESRF',
            synchrotron_beamline='ID31',
            probe=Probe.XRAY,
            wavelengths=(Wavelength(id='1', value=0.354),),
            polarisation=0.95,
        )
        assert source.source_class is SourceClass.SYNCHROTRON
        assert source.primary.value == 0.354

    def test_from_strings(self):
        # As a TOML or a reader gives them
        source = RadiationSource(source_class='SEALED TUBE', probe='x-ray', wavelengths=(KA1,))  # pyright: ignore[reportArgumentType]
        assert (source.source_class, source.probe) == (SourceClass.SEALED_TUBE, Probe.XRAY)

    def test_probe_must_match(self):
        with pytest.raises(OptionsValidationError, match='NUCLEAR REACTOR source gives neutron radiation, not x-ray'):
            lab(source_class=SourceClass.NUCLEAR_REACTOR)

    def test_no_wavelengths(self):
        with pytest.raises(OptionsValidationError):
            lab(wavelengths=())

    def test_duplicate_ids(self):
        with pytest.raises(OptionsValidationError, match='unique'):
            lab(wavelengths=(KA1, KA1))

    def test_wavelength(self):
        assert lab().wavelength('2') is KA2
        with pytest.raises(KeyError, match="no wavelength '3'; the ids are: 1, 2"):
            lab().wavelength('3')

    def test_unknown_field(self):
        with pytest.raises(OptionsValidationError):
            lab(power=1.2)


class TestReflections:
    def test_arrays(self):
        r = reflections()
        assert r.hkls.shape == (3, 3) and r.hkls.dtype == np.int32
        assert r.wavelength_id.tolist() == ['1', '1', '2']
        assert r.columns['F_squared_meas'].tolist() == [10.0, 20.0, 5.0]
        assert r.no_reflections == 3

    def test_read_only(self):
        r = reflections()
        with pytest.raises(ValueError):
            r.hkls[0, 0] = 9
        with pytest.raises(ValueError):
            r.columns['F_squared_meas'][0] = 0.0

    def test_copied(self):
        hkls = np.array([[1, 0, 0], [0, 2, 0], [1, 0, 0]], dtype=np.int32)
        r = reflections(hkls=hkls)
        hkls[0, 0] = 9
        assert r.hkls[0, 0] == 1

    def test_resolution(self):
        r = reflections()
        assert r.get_array_d().tolist() == pytest.approx([10.0, 10.0, 10.0])
        assert (r.resolution_low, r.resolution_high) == pytest.approx((10.0, 10.0))
        r = reflections(hkls=[[1, 0, 0], [0, 4, 0], [0, 0, 6]])
        assert (r.resolution_low, r.resolution_high) == pytest.approx((10.0, 5.0))

    def test_d_triclinic(self):
        # As gemmi's calculate_d gives it, one reflection at a time
        cell = gemmi.UnitCell(52.3, 61.1, 70.9, 81.2, 95.4, 108.7)
        hkls = [[3, -2, 5], [-7, 1, 2], [0, 4, 0]]
        r = reflections(hkls=hkls, unit_cell=cell, space_group=gemmi.SpaceGroup('P 1'))
        assert r.get_array_d().tolist() == pytest.approx([cell.calculate_d(h) for h in hkls])

    def test_doublet_rows(self):
        # The same hkl at two wavelengths is two reflections
        assert reflections().no_reflections == 3

    def test_duplicate(self):
        with pytest.raises(OptionsValidationError, match=r"\(1, 0, 0\) at '1' twice"):
            reflections(wavelength_id=['1', '1', '1'])

    def test_length_mismatch(self):
        with pytest.raises(OptionsValidationError, match=r'one value per reflection \(3\): F_squared_sigma \(2\)'):
            reflections(columns={'F_squared_meas': [1.0, 2.0, 3.0], 'F_squared_sigma': [1.0, 2.0]})

    def test_wavelength_id_length(self):
        with pytest.raises(OptionsValidationError, match=r'wavelength_id \(2\)'):
            reflections(wavelength_id=['1', '1'])

    def test_hkls_shape(self):
        with pytest.raises(OptionsValidationError, match=r'shape \(n, 3\)'):
            reflections(hkls=[[1, 0], [0, 2], [1, 1]])

    def test_index_as_column(self):
        with pytest.raises(OptionsValidationError, match='given as hkls'):
            reflections(columns={'index_h': [1, 0, 1]})

    def test_column_shape(self):
        with pytest.raises(OptionsValidationError, match='one-dimensional'):
            reflections(columns={'F_squared_meas': [[1.0], [2.0], [3.0]]})

    def test_empty(self):
        r = reflections(hkls=np.zeros((0, 3)), wavelength_id=[], columns={})
        assert r.no_reflections == 0


class TestDiffractionSetBase:
    def test_dataset(self):
        ds = Dataset(id='3', ambient_temp=295.0, source=lab(), reflections=reflections())
        assert (ds.kind, ds.id, ds.ambient_temp) == ('test', '3', 295.0)

    def test_protocol(self):
        assert isinstance(Dataset(id='3', source=lab(), reflections=reflections()), DiffractionSet)

    def test_unknown_wavelength(self):
        single = lab(wavelengths=(KA1,))
        with pytest.raises(OptionsValidationError, match=r'wavelength\(s\) 2, which the source has not \(it has 1\)'):
            Dataset(id='3', source=single, reflections=reflections())

    def test_temperature(self):
        with pytest.raises(OptionsValidationError):
            Dataset(id='3', ambient_temp=0.0, source=lab(), reflections=reflections())

    def test_frozen(self):
        ds = Dataset(id='3', source=lab(), reflections=reflections())
        with pytest.raises(ValueError):
            ds.ambient_temp = 100.0  # pyright: ignore[reportAttributeAccessIssue]
