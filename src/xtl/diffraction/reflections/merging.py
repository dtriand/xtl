"""
Merged reflections: their crystal and the quality of the data, whichever program merged them.
"""

from datetime import datetime

from xtl.diffraction.crystals import SpaceGroupField, UnitCellField
from xtl_core.options import Option, Options


class MergingStatistics(Options):
    """
    The merging statistics of a resolution shell. Those named `anomalous` keep Friedel pairs
    apart; the others merge them.
    """

    d_max: float | None = Option(default=None, desc='Low resolution limit, in Angstroms')
    d_min: float | None = Option(default=None, desc='High resolution limit, in Angstroms')
    n_observations: int | None = Option(default=None, desc='Number of observations')
    n_unique: int | None = Option(default=None, desc='Number of unique reflections')
    completeness: float | None = Option(default=None, desc='Completeness, in %')
    multiplicity: float | None = Option(default=None, desc='Multiplicity')
    i_over_sigma: float | None = Option(default=None, desc='Mean I/sigma(I)')
    cc_half: float | None = Option(default=None, desc='CC1/2')
    r_merge: float | None = Option(default=None, desc='Rmerge')
    r_meas: float | None = Option(default=None, desc='Rmeas')
    r_pim: float | None = Option(default=None, desc='Rpim')
    r_meas_anomalous: float | None = Option(default=None, desc='Rmeas, within I+ and I-')
    r_pim_anomalous: float | None = Option(default=None, desc='Rpim, within I+ and I-')
    completeness_anomalous: float | None = Option(default=None, desc='Anomalous completeness, in %')
    multiplicity_anomalous: float | None = Option(default=None, desc='Anomalous multiplicity')
    cc_anomalous: float | None = Option(default=None, desc='Correlation of the anomalous differences of half sets')
    dano_over_sigma: float | None = Option(default=None, desc='Mean |DANO|/sigma(DANO)')


class MergedData(Options):
    """Merged reflections. What isn't known is ``None``."""

    space_group: SpaceGroupField | None = Option(default=None, desc='Space group')
    unit_cell: UnitCellField | None = Option(default=None, desc='Unit cell, in Angstroms and degrees')
    wavelength: float | None = Option(default=None, desc='Wavelength in Angstroms')
    processed: datetime | None = Option(default=None, desc='When the data were processed')
    overall: MergingStatistics | None = Option(default=None, desc='Statistics of all reflections')
    inner: MergingStatistics | None = Option(default=None, desc='Statistics of the shell with the lowest resolution')
    outer: MergingStatistics | None = Option(default=None, desc='Statistics of the shell with the highest resolution')


class EllipsoidAxis(Options):
    """A principal axis of the ellipsoid that limits the resolution of anisotropic data."""

    direction: list[float] = Option(desc='Direction of the axis, as a unit vector', length=3)
    d_min: float = Option(desc='High resolution limit along the axis, in Angstroms')


class AnisotropicData(MergedData):
    """Merged reflections with a resolution that depends on the direction."""

    ellipsoid: list[EllipsoidAxis] | None = Option(default=None, desc='The three axes of the ellipsoid', length=3)
