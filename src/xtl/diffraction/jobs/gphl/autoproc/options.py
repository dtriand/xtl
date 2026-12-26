from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import ConfigDict, field_validator, model_validator

from xtl.diffraction.crystals import SpaceGroupField, UnitCellField, compact_sg
from xtl.diffraction.jobs.gphl.options import GPhLOption, GPhLOptions, format_value, quote
from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import Self, StrEnum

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

    njobs: int | None = GPhLOption(
        default=None,
        alias='autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_JOBS',
        group='xds_params',
        ge=1,
        desc='Maximum number of jobs for XDS',
    )
    nproc: int | None = GPhLOption(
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
    unit_cell: UnitCellField | None = GPhLOption(
        default=None,
        alias='cell',
        group='user_params',
        formatter=lambda cell: format_value(cell.parameters),
        desc='Target unit cell for the dataset',
    )
    space_group: SpaceGroupField | None = GPhLOption(
        default=None,
        alias='symm',
        group='user_params',
        formatter=compact_sg,
        desc='Target space group for the dataset',
    )
    wavelength: float | None = GPhLOption(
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
    anomalous: bool | None = GPhLOption(default=None, alias='anom', group='user_params', desc='Keep anomalous signal')
    no_residues: int | None = GPhLOption(
        default=None, alias='nres', group='user_params', gt=0, desc='Number of residues in the asymmetric unit'
    )
    mosaicity: float | None = GPhLOption(
        default=None, alias='mosaic', group='user_params', gt=0, desc='Starting mosaicity value in degrees'
    )
    rfree_mtz: Path | None = GPhLOption(
        default=None, alias='free_mtz', group='user_params', desc='Path to the MTZ file with R-free flags'
    )
    reference_mtz: Path | None = GPhLOption(
        default=None,
        alias='ref_mtz',
        group='user_params',
        desc='Path to the reference MTZ file for unit cell, space group, indexing and R-free flags',
    )

    # Nested options
    mtz: MTZOptions = Option(default_factory=MTZOptions, desc='Names within the MTZ files')
    xds: XDSOptions = Option(default_factory=XDSOptions, desc='Options of XDS')

    # Ice rings
    exclude_ice_rings: bool | None = GPhLOption(
        default=None,
        alias=['XdsExcludeIceRingsAutomatically', 'RunIdxrefExcludeIceRingShells'],
        group='ice_rings_params',
        desc='Exclude ice rings from the data',
    )

    # Macros, passed on as arguments
    macros: list[str] = Option(
        default_factory=list, desc='Macros to apply: names of built-in ones, or paths to macro files'
    )
    resolution_cutoff_criterion: ResolutionCutoff | None = Option(default=None, desc='Resolution cutoff criterion')

    @field_validator('macros')
    @classmethod
    def _check_macros(cls, macros: list[str]) -> list[str]:
        for macro in macros:
            # NB: They are written within the quotes of `__args='...'`
            if not macro.strip() or macro.startswith('-') or any(char in macro for char in '\'"\n'):
                raise ValueError(f'not the name of a macro or a path that autoPROC can be given: {macro!r}')
        return macros

    @model_validator(mode='after')
    def _check_resolution(self) -> Self:
        if (self.resolution_low is None) != (self.resolution_high is None):
            raise ValueError('`resolution_low` and `resolution_high` must be given together')
        return self

    def args(self) -> list[str]:
        """The arguments of the program that apply the macros."""
        macros = list(self.macros)
        if self.resolution_cutoff_criterion is not None:
            macros.append(ResolutionCutoff(self.resolution_cutoff_criterion).macro)
        return [arg for macro in macros for arg in ('-M', macro)]

    def to_macro(self, args: Iterable[str] = ()) -> str:
        """
        The options as the contents of a macro file.

        :param args: Other arguments for the program, such as its sweeps, that go before
            those of :meth:`args`.
        """
        words = [*args, *self.args()]
        if not words:
            return super().to_macro()
        if any("'" in word for word in words):
            raise ValueError(f'an argument of autoPROC cannot contain single quotes: {words}')
        line = ' '.join(quote(word) for word in words)
        blocks = [
            f"### CLI arguments (including dataset definitions and macros)\n__args='{line}'\n",
            super().to_macro(),
        ]
        return '\n'.join(block for block in blocks if block)

    @classmethod
    def _read_args(cls, args: list[str]) -> dict[str, Any]:
        macros = [value for flag, value in zip(args, args[1:]) if flag == '-M']
        cutoffs = {cutoff.macro: cutoff for cutoff in ResolutionCutoff}
        if macros and macros[-1] in cutoffs:
            return {'resolution_cutoff_criterion': cutoffs[macros[-1]], 'macros': macros[:-1]}
        return {'macros': macros}
