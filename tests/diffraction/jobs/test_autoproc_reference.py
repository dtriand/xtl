"""
What autoPROC is given to run: the assignments of the macro file and the command line. The
expected values are written by hand, and everything in them is made up.

Only :func:`render` and :func:`render_workflow` know the classes that write the macro.
"""

from dataclasses import dataclass, field
from pathlib import Path
import shlex

import pytest

from xtl.automate.sites import LocalSite
from xtl.diffraction.automate.autoproc import AutoPROCJob, AutoPROCWorkflowJob
from xtl.diffraction.automate.autoproc_utils import AutoPROCConfig
from xtl.diffraction.images.datasets import DiffractionDataset

IDN = 'test'


@dataclass
class Case:
    """
    The files on disk, the first image of each sweep, the options, and the macro they give.
    ``{raw}`` in an argument stands for the directory with the images.
    """

    files: list[str]
    first_images: list[str]
    options: dict = field(default_factory=dict)
    args: list[str] = field(default_factory=list)
    assignments: dict[str, str] = field(default_factory=dict)


CASES = {
    'one sweep': Case(
        files=[f'xtal_1_{i:05d}.cbf.gz' for i in range(1, 6)],
        first_images=['xtal_1_00001.cbf.gz'],
        options={'batch_mode': True, 'resolution_cutoff_criterion': 'None'},
        args=['-Id', 'test,{raw},xtal_1_#####.cbf.gz,1,5', '-B', '-M', 'NoHighResCut'],
    ),
    'two sweeps': Case(
        files=[f'xtal_{sweep}_{i:04d}.cbf' for sweep in (1, 2) for i in range(1, 6 + sweep)],
        first_images=['xtal_1_0001.cbf', 'xtal_2_0001.cbf'],
        args=['-Id', 'tests01,{raw},xtal_1_####.cbf,1,6', '-Id', 'tests02,{raw},xtal_2_####.cbf,1,7'],
    ),
    'two HDF5 sweeps': Case(
        files=[f'xtal_{sweep}_{name}.h5' for sweep in (1, 2) for name in ('master', 'data_000001')],
        first_images=['xtal_1_master.h5', 'xtal_2_master.h5'],
        args=['-h5', '{raw}/xtal_1_master.h5', '-h5', '{raw}/xtal_2_master.h5'],
    ),
    'all options': Case(
        files=[f'xtal_1_{i:04d}.cbf' for i in range(1, 6)],
        first_images=['xtal_1_0001.cbf'],
        options={
            'unit_cell': [50, 60.5, 70, 90, 100, 90],
            'space_group': 'P 1 21 1',
            'wavelength': 1.25,
            'resolution_low': 40,
            'resolution_high': 1.5,
            'anomalous': False,
            'no_residues': 100,
            'mosaicity': 0.3,
            'rfree_mtz': Path('ref/rfree.mtz'),
            'reference_mtz': Path('ref/reference.mtz'),
            'mtz_project_name': 'project',
            'mtz_crystal_name': 'crystal',
            'mtz_dataset_name': 'dataset',
            'xds_njobs': 8,
            'xds_nproc': 2,
            'xds_lib': Path('lib/plugin.so'),
            'xds_polarization_fraction': 0.5,
            'xds_idxref_refine_params': ['BEAM', 'AXIS'],
            'xds_integrate_refine_params': ['ORIENTATION'],
            'xds_correct_refine_params': ['CELL', 'SEGMENT'],
            'xds_defpix_optimize': True,
            'xds_idxref_optimize': False,
            'xds_n_background_images': 10,
            'exclude_ice_rings': True,
            'extra_params': {'SomeKeyword': 3, 'SomeFlag': True, 'SomeText': 'two words'},
            'beamline': 'SlsPXIII',
            'resolution_cutoff_criterion': 'CC1/2',
            'batch_mode': True,
        },
        args=['-Id', 'test,{raw},xtal_1_####.cbf,1,5', '-B', '-M', 'SlsPXIII', '-M', 'HighResCutOnCChalf'],
        assignments={
            'cell': '"50.0 60.5 70.0 90.0 100.0 90.0"',
            'symm': 'P1211',
            'wave': '1.25',
            'init_reso': '"40.00 1.50"',
            'anom': 'no',
            'nres': '100',
            'mosaic': '0.3',
            'free_mtz': '"ref/rfree.mtz"',
            'ref_mtz': '"ref/reference.mtz"',
            'pname': 'project',
            'xname': 'crystal',
            'dname': 'dataset',
            'autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_JOBS': '8',
            'autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_PROCESSORS': '2',
            'autoPROC_XdsKeyword_LIB': '"lib/plugin.so"',
            'autoPROC_XdsKeyword_FRACTION_OF_POLARIZATION': '0.5',
            'autoPROC_XdsKeyword_REFINEIDXREF': '"BEAM AXIS"',
            'autoPROC_XdsKeyword_REFINEINTEGRATE': 'ORIENTATION',
            'autoPROC_XdsKeyword_REFINECORRECT': '"CELL SEGMENT"',
            'XdsOptimizeDefpix': 'yes',
            'XdsOptimizeIdxref': 'no',
            'XdsNumImagesBackgroundRange': '10',
            'XdsExcludeIceRingsAutomatically': 'yes',
            'RunIdxrefExcludeIceRingShells': 'yes',
            'SomeKeyword': '3',
            'SomeFlag': 'yes',
            'SomeText': '"two words"',
        },
    ),
}

# The groups that the reader needs, laid out as in a real file: the detector and the beam are
# given once, among the groups of the first sweep
NML = """\
&AP_DATA_VERSION
APPLICATION='aP_wf_process'
VERSION=1.0
/
&GONIOSTAT_SETTING_LIST
ID='gonio-1'
KAPPA_DEG=10.0
PHI_DEG=20.0
SCAN_AXIS_NO=3
/
&CENTRED_GONIOSTAT_SETTING_LIST
ID='centred-1'
GONIOSTAT_SETTING_ID='gonio-1'
CALCULATED=0
TRANS_1=0.1
TRANS_2=0.2
TRANS_3=-0.3
/
&DETECTOR_SETTING_LIST
ID='detector-1'
DET_COORD=200.0
/
&SIMCAL_BEAM_SETTING_LIST
ID='beam-1'
LAMBDA=1.25
/
&SIMCAL_SWEEP_LIST
CENTRED_GONIOSTAT_SETTING_ID='centred-1'
BEAM_SETTING_ID='beam-1'
DETECTOR_SETTING_ID='detector-1'
START_DEG=0.0
EXPOSURE=0.5
STEP_DEG=0.5
N_FRAMES=5
IMAGE_NO=1
NAME_TEMPLATE='{raw}/xtal_1_?????.cbf.gz'
/
&GONIOSTAT_SETTING_LIST
ID='gonio-2'
KAPPA_DEG=30.0
PHI_DEG=-40.0
SCAN_AXIS_NO=3
/
&CENTRED_GONIOSTAT_SETTING_LIST
ID='centred-2'
GONIOSTAT_SETTING_ID='gonio-2'
CALCULATED=0
TRANS_1=0.4
TRANS_2=0.5
TRANS_3=-0.6
/
&SIMCAL_SWEEP_LIST
CENTRED_GONIOSTAT_SETTING_ID='centred-2'
BEAM_SETTING_ID='beam-1'
DETECTOR_SETTING_ID='detector-1'
START_DEG=-90.0
EXPOSURE=0.5
STEP_DEG=0.5
N_FRAMES=5
IMAGE_NO=1
NAME_TEMPLATE='{raw}/xtal_2_?????.cbf.gz'
/
&PROCESS_CRYSTAL_LIST
SG_NAME='P212121'
CELL_DIM=50.0, 60.0, 70.0
CELL_ANG_DEG=90.0, 90.0, 90.0
PRIOR_SG_NAME='P212121'
PRIOR_CELL_DIM=50.0, 60.0, 70.0
PRIOR_CELL_ANG_DEG=90.0, 90.0, 90.0
/
"""


def render(first_images: list[Path], processed: Path, options: dict) -> tuple[str, list[str]]:
    """The macro and the command of a run of ``process``."""
    sweeps = [DiffractionDataset.from_image(image, processed_data_dir=processed) for image in first_images]
    job = AutoPROCJob(sweeps, AutoPROCConfig(idn=IDN, **options), compute_site=LocalSite())
    (command,) = job._get_batch_commands()
    return job._get_macro_content(), command.split(' ')


def render_workflow(nml: Path, processed: Path, options: dict) -> tuple[str, list[str]]:
    """The macro and the command of a run of ``aP_wf_process``."""
    config = AutoPROCConfig(idn=IDN, **options)
    job = AutoPROCWorkflowJob(nml, config, compute_site=LocalSite(), processed_data_dir=processed)
    (command,) = job._get_batch_commands()
    return job._get_macro_content(), command.split(' ')


def read_macro(macro: str) -> dict[str, str]:
    """The assignments of a macro, without its comments."""
    lines = [line for line in macro.splitlines() if line and not line.startswith('#')]
    pairs = [line.split('=', maxsplit=1) for line in lines]
    assignments = dict(pairs)
    assert len(assignments) == len(pairs), 'a keyword is assigned twice'
    return assignments


def read_args(value: str) -> list[str]:
    """The arguments within ``__args='...'``."""
    assert value.startswith("'") and value.endswith("'")
    return shlex.split(value[1:-1])


def names(command: list[str]) -> list[str]:
    """The command with the names of its files, whose paths must be absolute."""
    program, *args = command
    assert all(arg.startswith('-') or Path(arg).is_absolute() for arg in args)
    return [program] + [arg if arg.startswith('-') else Path(arg).name for arg in args]


@pytest.fixture
def raw(tmp_path) -> Path:
    path = tmp_path / 'raw' / 'xtal'
    path.mkdir(parents=True)
    return path


class TestProcess:
    @pytest.mark.parametrize('case', CASES.values(), ids=CASES.keys())
    def test_macro_and_command(self, case, raw, tmp_path):
        for name in case.files:
            (raw / name).touch()
        macro, command = render([raw / name for name in case.first_images], tmp_path / 'processed', case.options)

        assignments = read_macro(macro)
        args = [arg.replace(str(raw), '{raw}').replace('\\', '/') for arg in read_args(assignments.pop('__args'))]
        assert args == case.args
        assert assignments == case.assignments
        assert names(command) == ['process', '-M', 'xtl_autoPROC.dat', '-d', 'autoproc']


class TestWorkflow:
    def test_macro_and_command(self, raw, tmp_path):
        for sweep in (1, 2):
            for i in range(1, 6):
                (raw / f'xtal_{sweep}_{i:05d}.cbf.gz').touch()
        nml = tmp_path / 'stratcal_gen.nml'
        nml.write_text(NML.replace('{raw}', raw.as_posix()))
        macro, command = render_workflow(nml, tmp_path / 'processed', {'space_group': 'P 21 21 21', 'xds_njobs': 8})

        # NB: The sweeps come from the NML file, so they aren't in the macro
        assert read_macro(macro) == {'symm': 'P212121', 'autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_JOBS': '8'}
        assert names(command) == ['aP_wf_process', '-i', 'stratcal_gen.nml', '-M', 'xtl_autoPROC.dat', '-o', 'autoproc']
