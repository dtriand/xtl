from pathlib import Path

import pytest

from xtl.diffraction.images.sweeps import ImageSweep, find_sweep
from xtl.diffraction.jobs.gphl.autoproc.inputs import AutoPROCInput, AutoPROCWorkflowInput
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions
from xtl.diffraction.jobs.gphl.nml import read_workflow_sweeps
from xtl_core.options.exceptions import OptionsValidationError

from ..test_autoproc_reference import CASES, IDN, NML, read_args, read_macro

MACRO = Path('/run/xtl_autoPROC.dat')
OUTPUT = Path('/run/autoproc')


def sweep(directory: str | Path = '/raw', template: str = 'x_####.cbf', **kwargs) -> ImageSweep:
    images = {} if template.endswith('.h5') else {'first_image': 1, 'last_image': 5}
    return ImageSweep(directory=directory, template=template, **{**images, **kwargs})


def from_legacy(options: dict) -> AutoPROCOptions:
    """The options of a reference case, whose names are those of the legacy config."""
    options = {k: v for k, v in options.items() if k != 'batch_mode'}  # always on
    if beamline := options.pop('beamline', None):
        options['macros'] = [beamline]
    return AutoPROCOptions.from_flat(options)


class TestReference:
    """The same macros and commands as before."""

    @pytest.mark.parametrize('case', CASES.values(), ids=CASES.keys())
    def test_process(self, case, tmp_path):
        for name in case.files:
            (tmp_path / name).touch()
        sweeps = [find_sweep(tmp_path / name) for name in case.first_images]
        input_ = AutoPROCInput(sweeps=sweeps, idn=IDN, options=from_legacy(case.options))

        assignments = read_macro(input_.to_macro())
        args = [arg.replace(tmp_path.as_posix(), '{raw}') for arg in read_args(assignments.pop('__args'))]
        expected = list(case.args)
        if '-B' not in expected:  # the CLI always asked for it
            expected.append('-B')
        assert args == expected
        assert assignments == case.assignments
        assert [input_.program, *input_.command_args(MACRO, OUTPUT)] == ['process', '-M', MACRO, '-d', OUTPUT]

    def test_workflow(self, tmp_path):
        nml = tmp_path / 'stratcal_gen.nml'
        nml.write_text(NML.replace('{raw}', '/raw'))
        input_ = AutoPROCWorkflowInput(
            sweeps=[sweep.images for sweep in read_workflow_sweeps(nml)],
            nml_file=nml,
            options=AutoPROCOptions.from_flat({'space_group': 'P 21 21 21', 'xds_njobs': 8}),
        )
        assert read_macro(input_.to_macro()) == {
            'symm': 'P212121',
            'autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_JOBS': '8',
        }
        assert input_.program == 'aP_wf_process'
        assert input_.command_args(MACRO, OUTPUT) == ['-i', nml, '-M', MACRO, '-o', OUTPUT]


class TestMacro:
    def test_text(self):
        sweeps = [sweep(missing_images=[(2, 3)]), sweep(template='y_master.h5')]
        macro = AutoPROCInput(sweeps=sweeps, idn='a', options=AutoPROCOptions(wavelength=1.25)).to_macro()
        first, second, rest = macro.split('\n', maxsplit=2)
        assert first == '# autoPROC macro file for process'
        assert second.startswith('# Written by xtl ')
        assert rest == (
            '\n### Sweeps\n'
            '# as01: /raw/x_####.cbf, images 1-5 (2 missing)\n'
            '# as02: /raw/y_master.h5\n'
            '\n### CLI arguments (including dataset definitions and macros)\n'
            '__args=\'-Id "as01,/raw,x_####.cbf,1,5" -h5 /raw/y_master.h5 -B\'\n'
            '\n### User parameters\nwave=1.25\n'
        )

    def test_workflow_gets_the_macros(self):
        options = AutoPROCOptions(macros=['SlsPXIII'], resolution_cutoff_criterion='CC1/2')
        input_ = AutoPROCWorkflowInput(sweeps=[sweep()], nml_file='/raw/x.nml', options=options)
        # Without the sweeps, which are in the NML file
        assert read_args(read_macro(input_.to_macro())['__args']) == ['-M', 'SlsPXIII', '-M', 'HighResCutOnCChalf']

    def test_spaces_in_a_path(self):
        for template, args in (
            ('x_####.cbf', ['-Id', 'a,/my data,x_####.cbf,1,5', '-B']),
            ('x_master.h5', ['-h5', '/my data/x_master.h5', '-B']),
        ):
            macro = AutoPROCInput(sweeps=[sweep('/my data', template)], idn='a').to_macro()
            assert read_args(read_macro(macro)['__args']) == args


class TestSweepIds:
    def test_process(self):
        assert AutoPROCInput(sweeps=[sweep()], idn='a').sweep_ids == ['a']
        assert AutoPROCInput(sweeps=[sweep()] * 2, idn='a').sweep_ids == ['as01', 'as02']

    def test_workflow(self):
        assert AutoPROCWorkflowInput(sweeps=[sweep()], nml_file='/x.nml').sweep_ids == ['001']
        assert AutoPROCWorkflowInput(sweeps=[sweep()] * 2, nml_file='/x.nml').sweep_ids == ['001', '002']

    def test_default(self):
        input_ = AutoPROCInput(sweeps=[sweep()])
        assert len(input_.idn) == 7 and input_.idn.startswith('xtl') and input_.idn[3:].isdecimal()
        assert input_.sweep_ids == [input_.idn]  # stays the same


class TestPaths:
    def test_relative_paths_become_absolute(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        given = sweep('raw')
        input_ = AutoPROCWorkflowInput(sweeps=[given], nml_file='x.nml')
        assert input_.sweeps[0].directory == tmp_path / 'raw'
        assert input_.nml_file == tmp_path / 'x.nml'
        assert given.directory == Path('raw')  # the caller's

    def test_absolute_paths_of_another_system(self):
        input_ = AutoPROCWorkflowInput(sweeps=[sweep('/raw')], nml_file='/raw/x.nml')
        assert input_.sweeps[0].directory == Path('/raw') and input_.nml_file == Path('/raw/x.nml')

    @pytest.mark.parametrize('directory', ["/it's", '/a"b', '/$HOME', '/a\nb', '/a,b'])
    def test_cannot_be_given(self, directory):
        with pytest.raises(OptionsValidationError, match='autoPROC cannot be given images with'):
            AutoPROCInput(sweeps=[sweep(directory)])
        # It finds them in the NML file
        assert AutoPROCWorkflowInput(sweeps=[sweep(directory)], nml_file='/x.nml')

    def test_comma_in_the_path_of_an_hdf5_file(self):
        macro = AutoPROCInput(sweeps=[sweep('/a,b', 'x_master.h5')]).to_macro()
        assert read_args(read_macro(macro)['__args']) == ['-h5', '/a,b/x_master.h5', '-B']


class TestValidation:
    @pytest.mark.parametrize('idn', ['', 'a b', 'a,b', 'a/b', 'a.b', 'é'])
    def test_bad_idn(self, idn):
        with pytest.raises(OptionsValidationError, match='The ID can only have'):
            AutoPROCInput(sweeps=[sweep()], idn=idn)

    def test_required(self):
        with pytest.raises(OptionsValidationError, match='sweeps'):
            AutoPROCInput(sweeps=[])
        with pytest.raises(OptionsValidationError, match='nml_file'):
            AutoPROCWorkflowInput(sweeps=[sweep()])

    def test_input_of_the_other_program(self):
        with pytest.raises(OptionsValidationError, match='nml_file'):
            AutoPROCInput(sweeps=[sweep()], nml_file='/x.nml')
        with pytest.raises(OptionsValidationError, match='idn'):
            AutoPROCWorkflowInput(sweeps=[sweep()], nml_file='/x.nml', idn='a')

    def test_json_round_trip(self):
        options = AutoPROCOptions(space_group='P 21', unit_cell=[50, 60, 70, 90, 100, 90])
        for input_ in (
            AutoPROCInput(sweeps=[sweep(missing_images=[(2, 3)])], options=options),
            AutoPROCWorkflowInput(sweeps=[sweep()], options=options, nml_file='/x.nml'),
        ):
            read = type(input_).from_json(input_.to_json())
            assert read.to_macro() == input_.to_macro()
            assert read.to_dict() == input_.to_dict()
