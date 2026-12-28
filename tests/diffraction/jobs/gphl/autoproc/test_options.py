from pathlib import Path

import gemmi
from pydantic import AfterValidator
import pytest

from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions, ResolutionCutoff, XDSOptions
from xtl.diffraction.jobs.gphl.options import (
    ALIAS_TAG,
    GROUP_TAG,
    GPhLArgument,
    GPhLOption,
    GPhLOptions,
    read_macro,
)
from xtl_core.options import Option, Options
from xtl_core.options.exceptions import OptionsValidationError

from ..test_autoproc_reference import CASES, read_args
from ..test_autoproc_reference import read_macro as read_assignments

ALL_OPTIONS = {
    **{k: v for k, v in CASES['all options'].options.items() if k not in ('beamline', 'batch_mode')},
    'macros': ['SlsPXIII'],
}


class TestGPhLOption:
    def test_stores_alias_and_group(self):
        class Program(GPhLOptions):
            groups = {'main': 'Main parameters'}

            size: int | None = GPhLOption(default=None, alias='sz', group='main', gt=0, extra={'other': 1})
            flag: bool | None = GPhLOption(default=None, alias=['a', 'b'], group='main')
            names: list[str] = GPhLOption(default_factory=list, alias='names', group='main')

        extra = Program.model_fields['size'].json_schema_extra
        assert (extra[ALIAS_TAG], extra[GROUP_TAG], extra['other']) == (['sz'], 'main', 1)
        options = Program(size=3, flag=True, names=['x', 'y'])
        assert options.to_macro() == '### Main parameters\nsz=3\na=yes\nb=yes\nnames="x y"\n'
        # The keywords have no part in the other formats
        assert options.to_dict() == {'extra_params': {}, 'size': 3, 'flag': True, 'names': ['x', 'y']}
        with pytest.raises(OptionsValidationError, match='greater than 0'):
            Program(size=0)

    def test_validators(self):
        lower = AfterValidator(str.lower)

        class Program(GPhLOptions):
            groups = {'main': 'Main parameters'}

            one: str = GPhLOption(default='A', alias='one', group='main', validator=lower)
            two: str = GPhLOption(default='A', alias='two', group='main', validator=[lower])

        assert Program(one='B').assignments() == {'main': {'one': 'b', 'two': 'a'}}
        with pytest.raises(OptionsValidationError, match=r'Program\.two\n.*cannot contain double quotes'):
            Program(two='"')


class TestGPhLArgument:
    class Program(GPhLOptions):
        class Nested(Options):
            level: int | None = GPhLArgument(default=None, flag='-l')

        groups = {'main': 'Main parameters'}

        names: list[str] = GPhLArgument(default_factory=list, flag='-n', formatter=str.upper, max_length=2)
        size: int = GPhLOption(default=1, alias='sz', group='main')
        file: Path | None = GPhLArgument(default=None, flag='-f', extra={'other': 1})
        nested: Nested = Option(default_factory=Nested)

    def test_only_in_the_arguments(self):
        options = self.Program(names=['x', 'y'], file=Path('a b/c'), nested={'level': 2})
        assert options.args() == ['-n', 'X', '-n', 'Y', '-f', 'a b/c', '-l', '2']
        assert options.assignments() == {'main': {'sz': '1'}}
        args, main = options.to_macro(['-B']).split('\n\n')
        assert args.splitlines()[1] == '__args=\'-B -n X -n Y -f "a b/c" -l 2\''
        assert main == '### Main parameters\nsz=1\n'
        assert self.Program.model_fields['file'].json_schema_extra['other'] == 1

    def test_no_arguments(self):
        assert self.Program().args() == []
        assert '__args' not in self.Program().to_macro()

    def test_validation(self):
        options = self.Program()
        with pytest.raises(OptionsValidationError, match='with `-f`'):
            options.file = Path("it's")
        with pytest.raises(OptionsValidationError, match='with `-l`'):
            options.nested.level = -1  # looks like a flag
        with pytest.raises(OptionsValidationError, match='at most 2 items'):
            self.Program(names=['a', 'b', 'c'])


class TestMacro:
    def test_all_options(self):
        assignments = read_assignments(AutoPROCOptions.from_flat(ALL_OPTIONS).to_macro())
        assert read_args(assignments.pop('__args')) == ['-M', 'SlsPXIII', '-M', 'HighResCutOnCChalf']
        assert assignments == CASES['all options'].assignments

    def test_no_options(self):
        assert AutoPROCOptions().to_macro() == ''

    def test_headings(self):
        macro = AutoPROCOptions(wavelength=1.25, xds=XDSOptions(njobs=8), extra_params={'a': 1}).to_macro()
        assert macro == (
            '### User parameters\nwave=1.25\n\n'
            '### XDS parameters\nautoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_JOBS=8\n\n'
            '### Extra parameters\na=1\n'
        )

    def test_args_of_the_job_come_first(self):
        macro = AutoPROCOptions(resolution_cutoff_criterion='None').to_macro(['-h5', '/raw/my data/x_master.h5'])
        args = read_args(read_assignments(macro)['__args'])
        assert args == ['-h5', '/raw/my data/x_master.h5', '-M', 'NoHighResCut']

    def test_args_with_single_quotes(self):
        with pytest.raises(ValueError, match='single quotes'):
            AutoPROCOptions().to_macro(['-h5', "/raw/it's/x_master.h5"])

    def test_json_round_trip(self):
        options = AutoPROCOptions.from_flat(ALL_OPTIONS)
        assert options.to_dict()['mtz'] == {
            'project_name': 'project',
            'crystal_name': 'crystal',
            'dataset_name': 'dataset',
        }
        assert AutoPROCOptions.model_validate_json(options.model_dump_json()) == options

    def test_macro_round_trip(self, tmp_path):
        options = AutoPROCOptions.from_flat(ALL_OPTIONS)
        file = tmp_path / 'xtl_autoPROC.dat'
        file.write_text(options.to_macro(['-Id', 'test,/raw,x_####.cbf,1,5', '-B']))
        for macro in (file, options.to_macro()):
            read = AutoPROCOptions.from_macro(macro)
            assert read.to_macro() == options.to_macro()
            assert read.unit_cell == options.unit_cell
            assert read.xds == options.xds and read.mtz == options.mtz
            assert read.macros == ['SlsPXIII']
            assert read.resolution_cutoff_criterion == 'CC1/2'

    def test_read_macro(self):
        text = '# comment\n\nwave=0.9 # Angstroms\nsymm="P 21"\npname=\nwave=1.0\n'
        assert read_macro(text) == {'wave': '1.0', 'symm': 'P 21', 'pname': ''}

    @pytest.mark.parametrize('line', ['wave', 'cell=50 60 70', 'symm="P 21', '=3'])
    def test_malformed_line(self, line):
        with pytest.raises(ValueError, match='Line 2 of the macro'):
            read_macro(f'# comment\n{line}\n')


class TestCrystal:
    def test_values(self):
        options = AutoPROCOptions(unit_cell='50, 60.5, 70, 90, 100, 90', space_group=4)
        assert options.unit_cell == gemmi.UnitCell(50, 60.5, 70, 90, 100, 90)
        assert options.space_group == gemmi.SpaceGroup('P 1 21 1')
        assert options.to_dict()['unit_cell'] == [50, 60.5, 70, 90, 100, 90]
        assert options.to_dict()['space_group'] == 'P 1 21 1'

    def test_hexagonal_setting(self):
        for name, symbol in (('H 3', 'H3'), ('R3', 'H3'), ('R 3:R', 'R3')):
            assert read_assignments(AutoPROCOptions(space_group=name).to_macro()) == {'symm': symbol}

    def test_space_group_round_trip(self):
        # Those of chiral molecules, in all settings
        groups = [group for group in gemmi.spacegroup_table() if group.is_sohncke()]
        assert any(group.ext == 'R' for group in groups)
        for group in groups:
            assert AutoPROCOptions.from_macro(AutoPROCOptions(space_group=group).to_macro()).space_group == group

    @pytest.mark.parametrize('symbol, name', [('R3', 'R 3:R'), ('R 3 2', 'R 3 2:R'), ('R3:H', 'R 3:H'), (146, 'R 3:H')])
    def test_space_group_as_a_keyword(self, symbol, name):
        """`R3` is the rhombohedral setting in autoPROC, but not as the value of the option."""
        assert AutoPROCOptions(extra_params={'symm': symbol}).space_group.xhm() == name
        assert AutoPROCOptions(space_group='R3').space_group.xhm() == 'R 3:H'


class TestMacros:
    def test_order(self):
        options = AutoPROCOptions(macros=['B', '/data/my macros/a.macro'], resolution_cutoff_criterion='CC1/2')
        assert options.args() == ['-M', 'B', '-M', '/data/my macros/a.macro', '-M', 'HighResCutOnCChalf']
        assert read_args(read_assignments(options.to_macro())['__args']) == options.args()

    @pytest.mark.parametrize('macro', ['', '-B', "it's.macro", 'a"b'])
    def test_bad_macro(self, macro):
        with pytest.raises(OptionsValidationError, match='Not a value that can be given to the program with `-M`'):
            AutoPROCOptions(macros=[macro])

    def test_cutoff(self):
        assert AutoPROCOptions().args() == []
        assert AutoPROCOptions(resolution_cutoff_criterion='cc1/2').args() == ['-M', 'HighResCutOnCChalf']
        assert AutoPROCOptions(resolution_cutoff_criterion=ResolutionCutoff.NONE).args() == ['-M', 'NoHighResCut']


class TestExtraParams:
    def test_known_keyword_sets_the_option(self):
        options = AutoPROCOptions(
            extra_params={
                'autoPROC_XdsIntegPostrefNumCycle': '5',
                'wave': '0.9876',
                'init_reso': '40 1.5',
                'autoPROC_XdsKeyword_REFINEIDXREF': 'BEAM AXIS',
            }
        )
        assert options.extra_params == {'autoPROC_XdsIntegPostrefNumCycle': '5'}
        assert options.wavelength == 0.9876
        assert (options.resolution_low, options.resolution_high) == (40, 1.5)
        assert options.xds.idxref_refine_params == ['BEAM', 'AXIS']

    def test_known_keyword_is_validated(self):
        with pytest.raises(OptionsValidationError, match='wavelength'):
            AutoPROCOptions(extra_params={'wave': '-1'})

    def test_given_twice(self):
        with pytest.raises(OptionsValidationError, match='`space_group` is given twice: also as `symm`'):
            AutoPROCOptions(space_group='P 1', extra_params={'symm': 'P 2'})

    def test_assignment(self):
        options = AutoPROCOptions(space_group='P 1')
        with pytest.raises(OptionsValidationError, match='given twice'):
            options.extra_params = {'symm': 'P 2'}
        with pytest.raises(OptionsValidationError, match='set that instead: `wavelength`'):
            options.extra_params = {'wave': 1.25}
        assert options.extra_params == {} and options.wavelength is None
        options.extra_params = {'a': 1}
        assert read_assignments(options.to_macro()) == {'symm': 'P1', 'a': '1'}
        options.extra_params['symm'] = 'P 2'  # not validated by pydantic
        with pytest.raises(ValueError, match='set that instead: `space_group`'):
            options.to_macro()

    def test_nested_options(self):
        jobs, processors = (f'autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_{name}' for name in ('JOBS', 'PROCESSORS'))
        xds = XDSOptions(nproc=2)
        for given in ({'xds': xds}, {'xds': {'nproc': 2}}):
            options = AutoPROCOptions(**given, extra_params={jobs: '8'})
            assert options.xds == XDSOptions(njobs=8, nproc=2) and options.extra_params == {}
            with pytest.raises(OptionsValidationError, match='`xds.nproc` is given twice'):
                AutoPROCOptions(**given, extra_params={processors: '4'})
        assert xds.njobs is None  # the caller's

        options = AutoPROCOptions(xds=xds)
        with pytest.raises(OptionsValidationError, match='set that instead: `xds.njobs`'):
            options.extra_params = {jobs: 8}
        assert options.xds == xds and options.extra_params == {}

    def test_option_with_two_keywords(self):
        first, second = 'XdsExcludeIceRingsAutomatically', 'RunIdxrefExcludeIceRingShells'
        both = AutoPROCOptions(extra_params={first: 'yes', second: 'yes'})
        assert both.exclude_ice_rings is True and both.extra_params == {}
        # The option can't do these
        for extra_params in ({first: 'yes'}, {first: 'yes', second: 'no'}):
            options = AutoPROCOptions(extra_params=extra_params)
            assert options.exclude_ice_rings is None and options.extra_params == extra_params

    @pytest.mark.parametrize('extra_params', [{'a b': 1}, {'a=b': 1}, {'': 1}, {'__args': '-B'}, {'a': 'x"y'}])
    def test_cannot_be_written(self, extra_params):
        with pytest.raises(OptionsValidationError):
            AutoPROCOptions(extra_params=extra_params)


class TestValidation:
    @pytest.mark.parametrize(
        ('options', 'message'),
        [
            ({'spacegroup': 'P 1'}, 'spacegroup'),  # a typo
            ({'xds': {'jobs': 8}}, 'xds.jobs'),
            ({'unit_cell': [50, 60, 70]}, 'Expected the six parameters of a unit cell, not 3'),
            ({'space_group': 'P 99'}, "There is no space group 'P 99'"),
            ({'extra_params': {'symm': 'P99'}}, "There is no space group 'P99'"),
            ({'resolution_high': 1.5}, 'must be given together'),
            ({'extra_params': {'init_reso': '40'}}, 'takes 2 values, not 1'),
            ({'xds': {'integrate_refine_params': ['SEGMENT']}}, 'xds.integrate_refine_params'),
            ({'xds': {'polarization_fraction': 1.1}}, 'less than or equal to 1'),
            ({'mtz': {'project_name': 'a"b'}}, 'cannot contain double quotes'),
        ],
    )
    def test_bad_options(self, options, message):
        with pytest.raises(OptionsValidationError, match=message):
            AutoPROCOptions(**options)

    def test_nested_assignment(self):
        options = AutoPROCOptions()
        with pytest.raises(OptionsValidationError, match='greater than or equal to 1'):
            options.xds.njobs = 0
        with pytest.raises(OptionsValidationError, match='cannot contain double quotes'):
            options.mtz.project_name = 'a"b'
        assert options.mtz.project_name is None
        options.xds.njobs = 8
        options.wavelength = 1.25  # the nested options stay what they are
        assert isinstance(options.xds, XDSOptions) and options.xds.njobs == 8
        assert AutoPROCOptions().xds.njobs is None


class TestFlatNames:
    def test_names(self):
        names = AutoPROCOptions.flat_names()
        assert set(ALL_OPTIONS) <= set(names)
        assert (names['wavelength'], names['xds_njobs']) == ('wavelength', 'xds.njobs')
        assert names['mtz_project_name'] == 'mtz.project_name'
        assert 'xds' not in names

    def test_from_flat(self):
        options = AutoPROCOptions.from_flat({'xds_njobs': 8, 'xds_nproc': 2, 'wavelength': 1.25})
        assert options == AutoPROCOptions(xds=XDSOptions(njobs=8, nproc=2), wavelength=1.25)

    def test_unknown_names(self):
        with pytest.raises(ValueError, match='unknown options: xds_jobs, xds'):
            AutoPROCOptions.from_flat({'xds_jobs': 8, 'xds': {}, 'wavelength': 1.25})
        with pytest.raises(OptionsValidationError, match='xds.njobs'):
            AutoPROCOptions.from_flat({'xds_njobs': 0})


class TestQuotes:
    def test_paths_are_quoted(self):
        macro = AutoPROCOptions(rfree_mtz=Path('my refs/rfree.mtz')).to_macro()
        assert read_assignments(macro) == {'free_mtz': '"my refs/rfree.mtz"'}
