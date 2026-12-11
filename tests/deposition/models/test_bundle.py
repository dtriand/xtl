from typing import ClassVar

import gemmi
import pytest

from tests.deposition.models.test_powder import dataset
from xtl.deposition.models.bundle import check_bundle
from xtl.deposition.models.powder import PowderFit
from xtl.deposition.models.refinement import Refinement
from xtl.deposition.models.structure import Structure

ALL = frozenset({'structure', 'datasets', 'refinement'})


class OtherFit(PowderFit):
    """A fit to another kind of data, for the tests."""

    kind: ClassVar[str] = 'single_crystal'


@pytest.fixture
def structure() -> Structure:
    st = gemmi.read_pdb_string('ATOM      1  N   GLY A   1       1.000   2.000   3.000  1.00 10.00           N\n')
    return Structure(atoms=st)


@pytest.fixture
def bundle(structure):
    return {
        'structure': structure,
        'datasets': {'1': dataset(id='1'), '3': dataset(id='3')},
        'refinement': Refinement(datasets={'1': PowderFit(R_profile=0.03), '3': PowderFit()}),
    }


class TestCheckBundle:
    def test_valid(self, bundle):
        assert check_bundle(bundle, ALL) == []

    def test_missing(self, bundle):
        del bundle['refinement']
        assert check_bundle(bundle, ALL) == ["'refinement' is missing"]

    def test_not_provided(self, bundle):
        assert check_bundle(bundle, {'structure', 'datasets'}) == ["'refinement' isn't among the models it provides"]

    def test_unknown_model_unchecked(self, bundle):
        # A model a plugin adds, which this package has no type for
        bundle['map'] = 'a map'
        assert check_bundle(bundle, ALL | {'map'}) == []

    def test_wrong_structure(self, bundle):
        bundle['structure'] = 'data_model'
        assert check_bundle(bundle, ALL) == ["'structure' must be a Structure, not str"]

    def test_datasets_not_a_dict(self, bundle):
        bundle['datasets'] = [dataset(id='1')]
        assert check_bundle(bundle, ALL) == ["'datasets' must be a dict of DiffractionSet by id, not list"]

    def test_not_a_dataset(self, bundle):
        bundle['datasets']['3'] = {'id': '3'}
        assert check_bundle(bundle, ALL) == ["dataset '3' must be a DiffractionSet, not dict"]

    def test_id_mismatch(self, bundle):
        bundle['datasets']['3'] = dataset(id='4')
        assert check_bundle(bundle, ALL) == ["dataset '3' has id '4'"]

    def test_wrong_refinement(self, bundle):
        bundle['refinement'] = {}
        assert check_bundle(bundle, ALL) == ["'refinement' must be a Refinement, not dict"]

    def test_fit_to_unknown_dataset(self, bundle):
        bundle['refinement'] = Refinement(datasets={'1': PowderFit(), '7': PowderFit()})
        assert check_bundle(bundle, ALL) == ["the refinement has a fit to dataset '7', which the bundle has not"]

    def test_fit_of_other_kind(self, bundle):
        bundle['refinement'] = Refinement(datasets={'1': OtherFit()})
        assert check_bundle(bundle, ALL) == ["the fit to dataset '1' is for single_crystal data, but it's powder"]

    def test_refinement_without_datasets(self, bundle):
        # Nothing to check the fits against
        del bundle['datasets']
        assert check_bundle(bundle, {'structure', 'refinement'}) == []
