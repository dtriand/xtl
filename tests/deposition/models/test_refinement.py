import pytest

from xtl.deposition.models.powder import PowderFit
from xtl.deposition.models.refinement import (
    FitStatistics,
    LeastSquares,
    Refinement,
    RestraintStatistics,
    Software,
)
from xtl_core.options import OptionsValidationError


def refinement() -> Refinement:
    """A GSAS refinement against two histograms."""
    return Refinement(
        software=(Software(name='GSAS', version='2023-01', classification='refinement'),),
        overall=LeastSquares(n_parameters=424, n_restraints=1208, n_observations=31000, goodness_of_fit=1.9),
        datasets={
            '1': PowderFit(R_profile=0.031, wR_profile=0.042, R_F_squared=0.08, n_points=15000, n_reflections=4100),
            '3': PowderFit(R_profile=0.045, wR_profile=0.058, goodness_of_fit=2.1),
        },
        restraints={
            'INTERATOMIC DISTANCES': RestraintStatistics(number=506, rms=0.014, unit='A', chi2=480.2),
            'BOND ANGLES': RestraintStatistics(number=702, rms=1.07, unit='DEG'),
        },
    )


class TestSoftware:
    def test_name_required(self):
        with pytest.raises(OptionsValidationError):
            Software(name='')

    def test_optional(self):
        assert (Software(name='GSAS').version, Software(name='GSAS').classification) == (None, None)


class TestLeastSquares:
    def test_all_optional(self):
        assert LeastSquares() == LeastSquares(n_parameters=None, goodness_of_fit=None, shift_over_su_max=None)

    @pytest.mark.parametrize('field', ['n_parameters', 'n_restraints', 'goodness_of_fit', 'shift_over_su_mean'])
    def test_not_negative(self, field):
        with pytest.raises(OptionsValidationError):
            LeastSquares.from_dict({field: -1})


class TestRestraintStatistics:
    def test_from_ent(self):
        # The ENT gives an RMS, the LST a χ²; either may be missing
        r = RestraintStatistics(number=702, rms=1.07, unit='DEG')
        assert r.chi2 is None

    def test_number_required(self):
        with pytest.raises(OptionsValidationError):
            RestraintStatistics.from_dict({'rms': 0.01})


class TestPowderFit:
    def test_kind(self):
        assert PowderFit.kind == 'powder'

    def test_protocol(self):
        assert isinstance(PowderFit(), FitStatistics)

    def test_negative(self):
        with pytest.raises(OptionsValidationError):
            PowderFit(R_profile=-0.1)


class TestRefinement:
    def test_refinement(self):
        r = refinement()
        assert r.software[0].name == 'GSAS'
        assert r.overall.n_parameters == 424
        assert list(r.datasets) == ['1', '3']
        assert r.restraints['BOND ANGLES'].rms == 1.07

    def test_fit_kept(self):
        # Validated against the protocol, not converted
        fit = PowderFit(R_profile=0.03)
        assert Refinement(datasets={'1': fit}).datasets['1'] is fit

    def test_empty(self):
        r = Refinement()
        assert (r.software, r.datasets, r.restraints) == ((), {}, {})
        assert r.overall == LeastSquares()

    def test_not_fit_statistics(self):
        with pytest.raises(OptionsValidationError):
            Refinement(datasets={'1': {'R_profile': 0.03}})  # pyright: ignore[reportArgumentType]

    def test_frozen(self):
        with pytest.raises(ValueError):
            refinement().software = ()  # pyright: ignore[reportAttributeAccessIssue]
