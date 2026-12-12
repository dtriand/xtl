import pytest

from xtl.deposition.models.diffraction import Probe, RadiationSource, SourceClass, Wavelength
from xtl.deposition.models.fields import ARCHIVES, ModelOption, category, field_items, item_values
from xtl.deposition.models.powder import PowderFit
from xtl.deposition.models.refinement import LeastSquares
from xtl_core.options import Options, OptionsValidationError


class Model(Options):
    required: float = ModelOption(gt=0, desc='Needs a value', mmcif='_cat.required')
    optional: str | None = ModelOption(None, desc='May stay empty', mmcif='_cat.optional')
    plain: int = ModelOption(3, desc='Written to no item')


class TestModelOption:
    def test_required_by_default(self):
        with pytest.raises(OptionsValidationError):
            Model()  # pyright: ignore[reportCallIssue]

    def test_option_arguments(self):
        with pytest.raises(OptionsValidationError):
            Model(required=-1.0)

    def test_defaults(self):
        m = Model(required=1.0)
        assert (m.optional, m.plain) == (None, 3)

    def test_annotation(self):
        assert Model.model_fields['required'].json_schema_extra == {'archive_items': {'mmcif': '_cat.required'}}
        assert Model.model_fields['plain'].json_schema_extra == {}

    def test_description(self):
        assert Model.model_fields['optional'].description == 'May stay empty'

    def test_extra(self):
        class Extra(Options):
            x: int = ModelOption(1, mmcif='_cat.x', extra={'unit': 'K'})

        assert Extra.model_fields['x'].json_schema_extra == {'unit': 'K', 'archive_items': {'mmcif': '_cat.x'}}

    @pytest.mark.parametrize('item', ['diffrn_source.type', '_diffrn_source', '_diffrn source.type', ''])
    def test_malformed_item(self, item):
        with pytest.raises(ValueError, match='_category.item'):
            ModelOption(None, mmcif=item)

    def test_unknown_argument(self):
        with pytest.raises(TypeError):
            ModelOption(None, sasbdb='x')  # pyright: ignore[reportCallIssue]


class TestFieldItems:
    def test_items(self):
        assert field_items(Model, 'mmcif') == {'required': '_cat.required', 'optional': '_cat.optional'}

    def test_unknown_archive(self):
        with pytest.raises(ValueError, match="no archive format 'cxidb'; the formats are: mmcif"):
            field_items(Model, 'cxidb')

    def test_archives(self):
        assert ARCHIVES == ('mmcif',)

    def test_models(self):
        # Some of the domain models, as a writer would see them
        assert field_items(Wavelength, 'mmcif') == {
            'id': '_diffrn_radiation_wavelength.id',
            'value': '_diffrn_radiation_wavelength.wavelength',
            'weight': '_diffrn_radiation_wavelength.wt',
        }
        assert field_items(PowderFit, 'mmcif') == {
            'R_profile': '_refine.pdbx_pd_proc_ls_prof_R_factor',
            'wR_profile': '_refine.pdbx_pd_proc_ls_prof_wR_factor',
            'R_F_squared': '_refine.ls_R_Fsqd_factor_obs',
            'n_points': '_refine.pdbx_pd_number_of_points',
            'n_points_measured': '_refine.pdbx_pd_meas_number_of_points',
            'n_reflections': '_refine.ls_number_reflns_obs',
            'd_res_high': '_refine.ls_d_res_high',
            'd_res_low': '_refine.ls_d_res_low',
        }
        assert set(map(category, field_items(LeastSquares, 'mmcif').values())) == {'_refine'}


class TestItemValues:
    def test_values(self):
        assert item_values(Model(required=2.0), 'mmcif') == {'_cat.required': 2.0}

    def test_enum_values(self):
        source = RadiationSource(
            source_class=SourceClass.SYNCHROTRON,
            synchrotron_beamline='ID31',
            probe=Probe.XRAY,
            wavelengths=(Wavelength(id='1', value=0.354),),
        )
        assert item_values(source, 'mmcif') == {
            '_diffrn_source.source': 'SYNCHROTRON',
            '_diffrn_source.pdbx_synchrotron_beamline': 'ID31',
            '_diffrn_radiation.probe': 'x-ray',
        }


class TestCategory:
    def test_category(self):
        assert category('_diffrn_source.pdbx_synchrotron_site') == '_diffrn_source'
