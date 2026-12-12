"""
The ``refinement`` model: how the structure was refined against the datasets.

What every least-squares refinement reports is here; how well the model fits each dataset depends on the kind of
data, so :class:`FitStatistics` is a protocol with a model per kind, next to that kind's dataset (e.g.
:class:`~.powder.PowderFit`). Fields follow the PDBx/mmCIF items they're written to, or the pdCIF ones where mmCIF
has none.
"""

from typing import ClassVar, Protocol, runtime_checkable

from pydantic import ConfigDict

from xtl.deposition.models.fields import ModelOption
from xtl_core.options import Option, Options

__all__ = ['FitStatistics', 'LeastSquares', 'Refinement', 'RestraintStatistics', 'Software']


class Software(Options):
    """A program used for the deposited results, as a row of :mmcif-category:`software`."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    name: str = ModelOption(min_length=1, desc='Name of the program, e.g. "GSAS"', mmcif='_software.name')
    version: str | None = ModelOption(None, desc='Version or build', mmcif='_software.version')
    classification: str | None = ModelOption(
        None, desc='What it was used for, e.g. "refinement"', mmcif='_software.classification'
    )


class LeastSquares(Options):
    """
    What every least-squares refinement reports, whatever the data: the :mmcif-category:`refine` items
    ``ls_number_parameters``, ``ls_goodness_of_fit_all``, ``ls_shift_over_su_max`` and the like. All are optional, as
    not every program reports all of them.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    n_parameters: int | None = ModelOption(None, ge=0, desc='Refined parameters', mmcif='_refine.ls_number_parameters')
    n_restraints: int | None = ModelOption(None, ge=0, desc='Restraints', mmcif='_refine.ls_number_restraints')
    # Not _refine.ls_number_reflns_obs, which counts reflections: these are all observations, e.g. profile points
    #  and restraints
    n_observations: int | None = Option(default=None, ge=0, desc='Observations the refinement used')
    goodness_of_fit: float | None = ModelOption(
        None, ge=0, desc='Goodness of fit, the square root of the reduced χ²', mmcif='_refine.ls_goodness_of_fit_all'
    )
    wR_all: float | None = ModelOption(
        None, ge=0, desc='Weighted R factor over all the data', mmcif='_refine.ls_wR_factor_all'
    )
    shift_over_su_max: float | None = ModelOption(
        None, ge=0, desc='Largest shift over s.u. in the last cycle', mmcif='_refine.ls_shift_over_su_max'
    )
    shift_over_su_mean: float | None = ModelOption(
        None, ge=0, desc='Mean shift over s.u. in the last cycle', mmcif='_refine.ls_shift_over_su_mean'
    )


class RestraintStatistics(Options):
    """How well the model meets one type of restraint, as a row of :mmcif-category:`refine_ls_restr`."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    number: int = ModelOption(ge=0, desc='Number of restraints of this type', mmcif='_refine_ls_restr.number')
    rms: float | None = ModelOption(
        None, ge=0, desc='RMS deviation from the target values', mmcif='_refine_ls_restr.dev_ideal'
    )
    unit: str | None = Option(default=None, desc='Unit of the deviation, e.g. "A" or "DEG"')
    chi2: float | None = Option(default=None, ge=0, desc="The restraints' contribution to χ²")


@runtime_checkable
class FitStatistics(Protocol):
    """
    How well the model fits one dataset; what it holds depends on the kind of data. Its :attr:`kind` is that of the
    :class:`~.diffraction.DiffractionSet` it describes.
    """

    kind: ClassVar[str]
    """The kind of dataset, e.g. ``powder``"""


class Refinement(Options):
    """The refinement: the programs, the least-squares statistics, the fit to each dataset and the restraints."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    software: tuple[Software, ...] = Option(default=(), desc='The programs used')
    overall: LeastSquares = Option(default_factory=LeastSquares, desc='The least-squares statistics')
    datasets: dict[str, FitStatistics] = Option(
        default={}, desc="The fit to each dataset, by the dataset's id in the bundle"
    )
    overall_fit: FitStatistics | None = Option(
        default=None, desc='The fit to all the datasets together, e.g. the overall profile R factors'
    )
    restraints: dict[str, RestraintStatistics] = Option(
        default={}, desc="Restraint statistics by type, as the program names the types, e.g. 'BOND ANGLES'"
    )
    remark: tuple[str, ...] = Option(
        default=(),
        desc="The program's own summary of the refinement, a line each as written, e.g. the text of a PDB file's "
        'REMARK 250 records after the record name',
    )
