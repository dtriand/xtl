from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import ConfigDict, model_validator

from xtl.diffraction.crystals import SpaceGroupField, UnitCellField, compact_sg, expand_sg
from xtl.diffraction.jobs.gphl.options import GPhLArgument, GPhLOption, GPhLOptions, format_value
from xtl.shared.cli import CLIFlags
from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import Self, StrEnum

# Headings of the flags in the help of the commands
CLI_MAIN_GROUP = 'Main parameters'
CLI_REFERENCE_GROUP = 'Reference files'
CLI_SCALING_GROUP = 'Scaling'
CLI_EXPERT_GROUP = 'Expert parameters'
CLI_PARALLELIZATION_GROUP = 'Parallelization'

IntegrateParameter = Literal['POSITION', 'BEAM', 'AXIS', 'ORIENTATION', 'CELL']
"""What XDS can refine in INTEGRATE."""

RefinedParameter = Literal['POSITION', 'BEAM', 'AXIS', 'ORIENTATION', 'CELL', 'SEGMENT']
"""What XDS can refine in IDXREF and CORRECT."""


class ResolutionCutoff(StrEnum):
    """How autoPROC chooses the high-resolution limit."""

    CC_HALF = 'CC1/2'
    NONE = 'None'

    @classmethod
    def _missing_(cls, value: object) -> 'ResolutionCutoff | None':
        return next((item for item in cls if item.value.lower() == str(value).lower()), None)

    @property
    def macro(self) -> str:
        """The macro of autoPROC that applies it."""
        return {'CC1/2': 'HighResCutOnCChalf', 'None': 'NoHighResCut'}[self.value]


def _two_decimals(value: float) -> str:
    return f'{value:.2f}'


class MTZOptions(Options):
    """What the MTZ files of autoPROC say about their data."""

    model_config = ConfigDict(extra='forbid')

    project_name: str | None = GPhLOption(
        default=None, alias='pname', group='user_params', desc='Project name for the MTZ file'
    )
    crystal_name: str | None = GPhLOption(
        default=None, alias='xname', group='user_params', desc='Crystal name for the MTZ file'
    )
    dataset_name: str | None = GPhLOption(
        default=None, alias='dname', group='user_params', desc='Dataset name for the MTZ file'
    )


class XDSOptions(Options):
    """Options that autoPROC passes on to XDS, or that are about its steps."""

    model_config = ConfigDict(extra='forbid')

    njobs: Annotated[int | None, CLIFlags('-j', '--xds-jobs', group=CLI_PARALLELIZATION_GROUP)] = GPhLOption(
        default=None,
        alias='autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_JOBS',
        group='xds_params',
        ge=1,
        desc='Maximum number of jobs for XDS',
    )
    nproc: Annotated[int | None, CLIFlags('-p', '--xds-proc', group=CLI_PARALLELIZATION_GROUP)] = GPhLOption(
        default=None,
        alias='autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_PROCESSORS',
        group='xds_params',
        ge=1,
        desc='Maximum number of processors for XDS',
    )
    lib: Path | None = GPhLOption(
        default=None, alias='autoPROC_XdsKeyword_LIB', group='xds_params', desc='Path to external libraries'
    )
    polarization_fraction: float | None = GPhLOption(
        default=None,
        alias='autoPROC_XdsKeyword_FRACTION_OF_POLARIZATION',
        group='xds_params',
        ge=0,
        le=1,
        desc='Polarization fraction',
    )
    idxref_refine_params: list[RefinedParameter] = GPhLOption(
        default_factory=list,
        alias='autoPROC_XdsKeyword_REFINEIDXREF',
        group='xds_params',
        desc='Parameters to refine in IDXREF',
    )
    integrate_refine_params: list[IntegrateParameter] = GPhLOption(
        default_factory=list,
        alias='autoPROC_XdsKeyword_REFINEINTEGRATE',
        group='xds_params',
        desc='Parameters to refine in INTEGRATE',
    )
    correct_refine_params: list[RefinedParameter] = GPhLOption(
        default_factory=list,
        alias='autoPROC_XdsKeyword_REFINECORRECT',
        group='xds_params',
        desc='Parameters to refine in CORRECT',
    )
    defpix_optimize: bool | None = GPhLOption(
        default=None, alias='XdsOptimizeDefpix', group='xds_params', desc='Optimize parameters for DEFPIX'
    )
    idxref_optimize: bool | None = GPhLOption(
        default=None, alias='XdsOptimizeIdxref', group='xds_params', desc='Optimize parameters for IDXREF'
    )
    n_background_images: int | None = GPhLOption(
        default=None,
        alias='XdsNumImagesBackgroundRange',
        group='xds_params',
        desc='Number of images for background estimation',
    )


class AutoPROCOptions(GPhLOptions):
    """
    Options of autoPROC (``process`` and ``aP_wf_process``). What is about a single run
    rather than about processing, such as the sweeps, belongs to the job.
    """

    groups: ClassVar[dict[str, str]] = {
        'user_params': 'User parameters',
        'xds_params': 'XDS parameters',
        'ice_rings_params': 'Ice rings parameters',
    }

    # User parameters
    unit_cell: Annotated[
        UnitCellField | None, CLIFlags('-u', '--unit-cell', group=CLI_MAIN_GROUP, metavar='A,B,C,ALPHA,BETA,GAMMA')
    ] = GPhLOption(
        default=None,
        alias='cell',
        group='user_params',
        formatter=lambda cell: format_value(cell.parameters),
        desc='Target unit cell for the dataset',
    )
    space_group: Annotated[SpaceGroupField | None, CLIFlags('-s', '--space-group', group=CLI_MAIN_GROUP)] = GPhLOption(
        default=None,
        alias='symm',
        group='user_params',
        formatter=compact_sg,
        parser=expand_sg,
        desc='Target space group for the dataset, e.g. P212121',
    )
    wavelength: Annotated[float | None, CLIFlags('--wavelength', group=CLI_EXPERT_GROUP)] = GPhLOption(
        default=None, alias='wave', group='user_params', gt=0, desc='Wavelength of the X-ray beam in Angstroms'
    )
    resolution_low: float | None = GPhLOption(
        default=None,
        alias='init_reso',
        group='user_params',
        formatter=_two_decimals,
        gt=0,
        desc='Low resolution limit for the dataset',
    )
    resolution_high: float | None = GPhLOption(
        default=None,
        alias='init_reso',
        group='user_params',
        formatter=_two_decimals,
        gt=0,
        desc='High resolution limit for the dataset',
    )
    anomalous: Annotated[bool | None, CLIFlags('--anomalous/--no-anomalous', group=CLI_MAIN_GROUP)] = GPhLOption(
        default=None, alias='anom', group='user_params', desc='Keep anomalous signal'
    )
    no_residues: Annotated[int | None, CLIFlags('-N', '--no-residues', group=CLI_SCALING_GROUP)] = GPhLOption(
        default=None, alias='nres', group='user_params', gt=0, desc='Number of residues in the asymmetric unit'
    )
    mosaicity: float | None = GPhLOption(
        default=None, alias='mosaic', group='user_params', gt=0, desc='Starting mosaicity value in degrees'
    )
    rfree_mtz: Annotated[Path | None, CLIFlags('-f', '--mtz-rfree', group=CLI_REFERENCE_GROUP)] = GPhLOption(
        default=None, alias='free_mtz', group='user_params', desc='Path to the MTZ file with R-free flags'
    )
    reference_mtz: Annotated[Path | None, CLIFlags('-R', '--mtz-ref', group=CLI_REFERENCE_GROUP)] = GPhLOption(
        default=None,
        alias='ref_mtz',
        group='user_params',
        desc='Path to the reference MTZ file for unit cell, space group, indexing and R-free flags',
    )

    # Nested options
    mtz: MTZOptions = Option(default_factory=MTZOptions, desc='Names within the MTZ files')
    xds: XDSOptions = Option(default_factory=XDSOptions, desc='Options of XDS')

    # Ice rings
    exclude_ice_rings: Annotated[bool | None, CLIFlags('-e', '--exclude-ice', group=CLI_MAIN_GROUP)] = GPhLOption(
        default=None,
        alias=['XdsExcludeIceRingsAutomatically', 'RunIdxrefExcludeIceRingShells'],
        group='ice_rings_params',
        desc='Exclude ice rings from the data',
    )

    # Macros. The one of the cutoff goes last
    macros: Annotated[list[str], CLIFlags('-M', '--macro', group=CLI_EXPERT_GROUP)] = GPhLArgument(
        default_factory=list, flag='-M', desc='Macros to apply: names of built-in ones, or paths to macro files'
    )
    resolution_cutoff_criterion: Annotated[
        ResolutionCutoff | None, CLIFlags('-c', '--cutoff', group=CLI_MAIN_GROUP)
    ] = GPhLArgument(
        default=None,
        flag='-M',
        formatter=lambda cutoff: ResolutionCutoff(cutoff).macro,
        desc='Resolution cutoff criterion',
    )

    @model_validator(mode='after')
    def _check_resolution(self) -> Self:
        if (self.resolution_low is None) != (self.resolution_high is None):
            raise ValueError('`resolution_low` and `resolution_high` must be given together')
        return self

    @classmethod
    def _read_args(cls, args: list[str]) -> dict[str, Any]:
        macros = [value for flag, value in zip(args, args[1:]) if flag == '-M']
        cutoffs = {cutoff.macro: cutoff for cutoff in ResolutionCutoff}
        if macros and macros[-1] in cutoffs:
            return {'resolution_cutoff_criterion': cutoffs[macros[-1]], 'macros': macros[:-1]}
        return {'macros': macros}
