"""
Powder diffraction datasets: a :class:`~.diffraction.DiffractionSet` with the profile it was refined against.

Only constant-wavelength data so far: the profile is on a 2θ grid. Time-of-flight data would need a profile of its
own.
"""

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, field_validator, model_validator

from xtl.deposition.models.diffraction import DiffractionSetBase, _read_only
from xtl.deposition.models.fields import ModelOption
from xtl_core.options import Option, Options

__all__ = ['PowderDiffractionSet', 'PowderFit', 'PowderProfile']


class PowderProfile(Options):
    """
    A powder profile on a 2θ grid: observed, calculated and background intensities, with the least-squares weights.

    The fields follow the pdCIF items they come from; mmCIF has none for profiles. The arrays are copied and made
    read-only, and have one value per point.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    two_theta: NDArray[np.float64] = Option(
        desc='2θ of each point in degrees, increasing, as refined against: corrected for the zero shift and the like '
        '(_pd_proc_2theta_corrected) if it was, else as measured'
    )
    two_theta_meas: NDArray[np.float64] | None = Option(
        default=None,
        desc='2θ of each point in degrees as measured, without corrections (_pd_meas_2theta_scan); only if '
        'two_theta was corrected',
    )
    intensity_meas: NDArray[np.float64] = Option(
        desc='Observed intensity (_pd_meas_intensity_total), or raw counts (_pd_meas_counts_total)'
    )
    intensity_meas_su: NDArray[np.float64] = Option(desc='S.u. of the observed intensity; √counts if none was given')
    intensity_calc: NDArray[np.float64] = Option(
        desc='Calculated intensity, background included (_pd_calc_intensity_total)'
    )
    intensity_bkg: NDArray[np.float64] = Option(desc='Calculated background (_pd_proc_intensity_bkg_calc)')
    weight: NDArray[np.float64] = Option(desc='Least-squares weight; 0 for excluded points (_pd_proc_ls_weight)')
    is_counts: bool = Option(default=False, desc='Whether intensity_meas holds raw counts rather than intensities')

    @field_validator(
        'two_theta', 'intensity_meas', 'intensity_meas_su', 'intensity_calc', 'intensity_bkg', 'weight', mode='before'
    )
    @classmethod
    def _array(cls, value: Any) -> NDArray[np.float64]:
        array = np.array(value, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f'must be one-dimensional, got shape {array.shape}')
        return _read_only(array)

    @field_validator('two_theta_meas', mode='before')
    @classmethod
    def _optional_array(cls, value: Any) -> NDArray[np.float64] | None:
        return None if value is None else cls._array(value)

    @model_validator(mode='after')
    def _consistent(self) -> 'PowderProfile':
        n = len(self.two_theta)
        if n == 0:
            raise ValueError('a profile needs at least one point')
        arrays = {
            **({'two_theta_meas': self.two_theta_meas} if self.two_theta_meas is not None else {}),
            'intensity_meas': self.intensity_meas,
            'intensity_meas_su': self.intensity_meas_su,
            'intensity_calc': self.intensity_calc,
            'intensity_bkg': self.intensity_bkg,
            'weight': self.weight,
        }
        if wrong := {k: len(v) for k, v in arrays.items() if len(v) != n}:
            listed = ', '.join(f'{k} ({m})' for k, m in wrong.items())
            raise ValueError(f'arrays must have one value per point ({n}): {listed}')
        # Also what keeps time-of-flight data (μs) out
        if self.two_theta[0] <= 0 or self.two_theta[-1] >= 180:
            raise ValueError(
                f'2θ must lie between 0 and 180°, got {self.two_theta[0]:g} to {self.two_theta[-1]:g}; only '
                f'constant-wavelength data are supported'
            )
        if np.any(np.diff(self.two_theta) <= 0):
            raise ValueError('2θ must increase from point to point')
        if np.any(self.weight < 0):
            raise ValueError('weights must not be negative')
        if np.any(self.intensity_meas_su < 0):
            raise ValueError('s.u.s must not be negative')
        return self

    @property
    def no_points(self) -> int:
        """The number of points."""
        return len(self.two_theta)


class PowderDiffractionSet(DiffractionSetBase):
    """
    A powder diffraction dataset, e.g. a GSAS histogram: its reflections, with F² partitioned from the profile and
    σ(F²) estimated from it, and the profile itself.
    """

    kind: ClassVar[str] = 'powder'

    REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ('F_squared_meas', 'F_squared_sigma', 'F_squared_calc')
    """The reflection columns a powder dataset must have"""

    profile: PowderProfile = Option(desc='The profile the reflections were partitioned from')

    @model_validator(mode='after')
    def _powder_reflections(self) -> 'PowderDiffractionSet':
        if missing := [c for c in self.REQUIRED_COLUMNS if c not in self.reflections.columns]:
            raise ValueError(f'powder reflections need column(s) {", ".join(missing)}')
        if self.reflections.sigma_method is None:
            raise ValueError("powder reflections need a sigma_method: σ(F²) is estimated, e.g. 'sqrt' or 'profile'")
        return self


class PowderFit(Options):
    """
    How well the model fits powder data: one dataset, or all of them together. The profile R factors, the R factor on
    F², the points and reflections fitted and their resolution, as rows of :mmcif-category:`refine` have them. A
    :class:`~.refinement.FitStatistics` for ``powder``.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    kind: ClassVar[str] = 'powder'

    R_profile: float | None = ModelOption(
        None, ge=0, desc='Profile R factor, Rp', mmcif='_refine.pdbx_pd_proc_ls_prof_R_factor'
    )
    wR_profile: float | None = ModelOption(
        None, ge=0, desc='Weighted profile R factor, wRp', mmcif='_refine.pdbx_pd_proc_ls_prof_wR_factor'
    )
    wR_expected: float | None = Option(
        default=None, ge=0, desc='Expected weighted profile R factor (_pd_proc_ls_prof_wR_expected)'
    )
    R_F_squared: float | None = ModelOption(None, ge=0, desc='R factor on F²', mmcif='_refine.ls_R_Fsqd_factor_obs')
    goodness_of_fit: float | None = Option(
        default=None, ge=0, desc="Goodness of fit to this dataset's profile, √(Σw·Δ² / N)"
    )
    n_points: int | None = ModelOption(
        None, ge=0, desc='Profile points fitted, without excluded ones', mmcif='_refine.pdbx_pd_number_of_points'
    )
    n_points_measured: int | None = ModelOption(
        None, ge=0, desc='Profile points measured', mmcif='_refine.pdbx_pd_meas_number_of_points'
    )
    n_reflections: int | None = ModelOption(
        None, ge=0, desc='Reflections in the profile', mmcif='_refine.ls_number_reflns_obs'
    )
    d_res_high: float | None = ModelOption(
        None, gt=0, desc='Smallest d spacing of the reflections, in Å', mmcif='_refine.ls_d_res_high'
    )
    d_res_low: float | None = ModelOption(
        None, gt=0, desc='Largest d spacing of the reflections, in Å', mmcif='_refine.ls_d_res_low'
    )
