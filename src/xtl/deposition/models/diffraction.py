"""
The ``datasets`` model: diffraction datasets by id, one :class:`DiffractionSet` each.

A dataset's kind (powder, single crystal, serial, …) decides what else it holds, so :class:`DiffractionSet` is a
protocol with a model per kind. What every kind has is here: the radiation source, the data-collection temperature
and the reflections. Field names follow the items of the PDBx/mmCIF dictionary that they're written to.
"""

from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, field_validator, model_validator

from xtl.deposition.models.fields import ModelOption
from xtl.shared.dependencies import requires_extra
from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import StrEnum

with requires_extra('extra'):
    import gemmi

__all__ = [
    'CellSU',
    'DiffractionSet',
    'DiffractionSetBase',
    'Probe',
    'RadiationSource',
    'Reflections',
    'SourceClass',
    'Wavelength',
]


CellSU = tuple[float | None, float | None, float | None, float | None, float | None, float | None]
"""s.u.s of a unit cell's a, b, c, α, β, γ; ``None`` for a parameter fixed by symmetry or not refined"""


class Probe(StrEnum):
    """The radiation, as :mmcif:`_diffrn_radiation.probe`."""

    XRAY = 'x-ray'
    NEUTRON = 'neutron'
    ELECTRON = 'electron'


class SourceClass(StrEnum):
    """The general class of a radiation source, as :mmcif:`_diffrn_source.source` enumerates them."""

    SEALED_TUBE = 'SEALED TUBE'
    ROTATING_ANODE = 'ROTATING ANODE'
    SYNCHROTRON = 'SYNCHROTRON'
    FREE_ELECTRON_LASER = 'FREE ELECTRON LASER'
    LIQUID_ANODE = 'LIQUID ANODE'
    NUCLEAR_REACTOR = 'NUCLEAR REACTOR'
    SPALLATION_SOURCE = 'SPALLATION SOURCE'
    ELECTRON_MICROSCOPE = 'ELECTRON MICROSCOPE'
    ELECTRON_DIFFRACTOMETER = 'ELECTRON DIFFRACTOMETER'

    @property
    def probe(self) -> Probe:
        """The radiation a source of this class gives."""
        if self in (SourceClass.NUCLEAR_REACTOR, SourceClass.SPALLATION_SOURCE):
            return Probe.NEUTRON
        if self in (SourceClass.ELECTRON_MICROSCOPE, SourceClass.ELECTRON_DIFFRACTOMETER):
            return Probe.ELECTRON
        return Probe.XRAY


class Wavelength(Options):
    """
    One wavelength of a source, as a row of :mmcif-category:`diffrn_radiation_wavelength`; a Kα1/Kα2 doublet has
    two.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    id: str = ModelOption(
        min_length=1, desc='Its id, as reflections refer to it', mmcif='_diffrn_radiation_wavelength.id'
    )
    value: float = ModelOption(gt=0, desc='Wavelength in Å', mmcif='_diffrn_radiation_wavelength.wavelength')
    weight: float = ModelOption(1.0, gt=0, desc='Relative weight', mmcif='_diffrn_radiation_wavelength.wt')
    label: str | None = Option(default=None, desc='What it is, e.g. "Cu Kα1"')


class RadiationSource(Options):
    """
    Where the radiation came from and what it was: :mmcif-category:`diffrn_source`, with
    :mmcif-category:`diffrn_radiation` and its wavelengths, which every source has exactly one set of.

    A field holds only what the files give reliably; values a source can only guess, such as a beamline from an
    instrument name, come as hints for the target's metadata instead.
    """

    # Enums as enums, not their values, so that `source_class.probe` works
    model_config = ConfigDict(extra='forbid', frozen=True, use_enum_values=False)

    source_class: SourceClass | None = ModelOption(
        None, desc='General class of the source, e.g. SYNCHROTRON', mmcif='_diffrn_source.source'
    )
    type: str | None = ModelOption(
        None, desc='Make, model or name of the source, e.g. "ESRF BEAMLINE ID31"', mmcif='_diffrn_source.type'
    )
    synchrotron_site: str | None = ModelOption(
        None, desc='Synchrotron site, e.g. "ESRF"', mmcif='_diffrn_source.pdbx_synchrotron_site'
    )
    synchrotron_beamline: str | None = ModelOption(
        None, desc='Synchrotron beamline, e.g. "ID31"', mmcif='_diffrn_source.pdbx_synchrotron_beamline'
    )
    target: str | None = ModelOption(
        None, desc='Anode element of a lab source, e.g. "Cu"', mmcif='_diffrn_source.target'
    )
    probe: Probe = ModelOption(desc='The radiation', mmcif='_diffrn_radiation.probe')
    wavelengths: tuple[Wavelength, ...] = Option(
        min_length=1, desc='The wavelengths, as rows of _diffrn_radiation_wavelength'
    )
    polarisation: float | None = ModelOption(
        None, desc='Polarisation ratio of the beam', mmcif='_diffrn_radiation.polarisn_ratio'
    )

    @model_validator(mode='after')
    def _consistent(self) -> 'RadiationSource':
        ids = [w.id for w in self.wavelengths]
        if len(set(ids)) != len(ids):
            raise ValueError(f'wavelength ids must be unique, got {", ".join(ids)}')
        if self.source_class is not None and self.source_class.probe != self.probe:
            raise ValueError(
                f'a {self.source_class} source gives {self.source_class.probe} radiation, not {self.probe}'
            )
        return self

    @property
    def primary(self) -> Wavelength:
        """The wavelength with the largest weight, e.g. Kα1; the first of equal ones."""
        return max(self.wavelengths, key=lambda w: w.weight)

    def wavelength(self, id: str) -> Wavelength:
        """
        The wavelength with this id.

        :raises KeyError: if there's none
        """
        for w in self.wavelengths:
            if w.id == id:
                return w
        raise KeyError(f'no wavelength {id!r}; the ids are: {", ".join(w.id for w in self.wavelengths)}')


def _read_only(array: NDArray[Any]) -> NDArray[Any]:
    array.setflags(write=False)
    return array


class Reflections(Options):
    """
    Reflections, with their Miller indices, the wavelength each was measured at, and named data columns.

    Columns are named by their :mmcif-category:`refln` item without the category, e.g. ``F_squared_meas`` for
    :mmcif:`_refln.F_squared_meas`, or by their pdCIF item where mmCIF has none. The arrays are copied and made
    read-only.
    """

    # TODO: a ReflectionsCollection (xtl.diffraction.reflections) once the `diffraction` branch is merged; the names
    #  of the properties stay
    model_config = ConfigDict(extra='forbid', frozen=True)

    hkls: NDArray[np.int32] = Option(desc='Miller indices, shape (n, 3)')
    wavelength_id: NDArray[np.str_] = Option(
        desc="The wavelength each reflection was measured at, by id; all '1' for a single wavelength"
    )
    columns: dict[str, NDArray[Any]] = Option(default={}, desc='Data columns by mmCIF item name, each of length n')
    unit_cell: gemmi.UnitCell = Option(desc='The unit cell the indices refer to')
    unit_cell_su: CellSU | None = Option(
        default=None, desc="s.u.s of the unit cell's a, b, c, α, β, γ; None if there are none"
    )
    unit_cell_volume_su: float | None = Option(default=None, ge=0, desc="s.u. of the unit cell's volume, in Å³")
    space_group: gemmi.SpaceGroup = Option(desc='The space group')
    sigma_method: str | None = Option(
        default=None, desc='How the sigma columns were estimated, e.g. "sqrt" or "profile"; None if measured'
    )

    @field_validator('hkls', mode='before')
    @classmethod
    def _hkls(cls, value: Any) -> NDArray[np.int32]:
        hkls = np.array(value, dtype=np.int32)
        if hkls.ndim != 2 or hkls.shape[1] != 3:
            raise ValueError(f'hkls must have shape (n, 3), got {hkls.shape}')
        return _read_only(hkls)

    @field_validator('wavelength_id', mode='before')
    @classmethod
    def _wavelength_id(cls, value: Any) -> NDArray[np.str_]:
        ids = np.array(value, dtype=np.str_)
        if ids.ndim != 1:
            raise ValueError(f'wavelength_id must be one-dimensional, got shape {ids.shape}')
        return _read_only(ids)

    @field_validator('columns', mode='before')
    @classmethod
    def _columns(cls, value: Any) -> dict[str, NDArray[Any]]:
        if not isinstance(value, dict):
            return value  # pydantic reports it
        columns = {}
        for name, column in value.items():
            if name in ('index_h', 'index_k', 'index_l', 'wavelength_id'):
                raise ValueError(f'column {name!r} is given as hkls or wavelength_id, not as a data column')
            array = np.array(column)
            if array.ndim != 1:
                raise ValueError(f'column {name!r} must be one-dimensional, got shape {array.shape}')
            columns[name] = _read_only(array)
        return columns

    @model_validator(mode='after')
    def _consistent(self) -> 'Reflections':
        n = len(self.hkls)
        lengths = {'wavelength_id': len(self.wavelength_id)} | {k: len(v) for k, v in self.columns.items()}
        if wrong := {k: m for k, m in lengths.items() if m != n}:
            listed = ', '.join(f'{k} ({m})' for k, m in wrong.items())
            raise ValueError(f'columns must have one value per reflection ({n}): {listed}')
        seen: set[tuple[int, int, int, str]] = set()
        for hkl, w in zip(self.hkls.tolist(), self.wavelength_id.tolist(), strict=True):
            if (*hkl, w) in seen:
                raise ValueError(f'each hkl may appear once per wavelength; {tuple(hkl)} at {w!r} twice')
            seen.add((*hkl, w))
        return self

    @property
    def no_reflections(self) -> int:
        """The number of reflections."""
        return len(self.hkls)

    def get_array_d(self) -> NDArray[np.float64]:
        """The d-spacing of each reflection in Å, from the unit cell."""
        return self.unit_cell.calculate_d_array(self.hkls)

    @property
    def resolution_high(self) -> float:
        """The high resolution limit in Å, the smallest d-spacing."""
        return float(np.min(self.get_array_d()))

    @property
    def resolution_low(self) -> float:
        """The low resolution limit in Å, the largest d-spacing."""
        return float(np.max(self.get_array_d()))


@runtime_checkable
class DiffractionSet(Protocol):
    """
    One diffraction dataset, e.g. a powder histogram: what a target can rely on whatever the kind. A target that
    needs more checks the concrete class, and says in its checks if it can't write a kind.
    """

    kind: ClassVar[str]
    """The kind, e.g. ``powder``; a constant per class"""

    @property
    def id(self) -> str:
        """Its id in the bundle's ``datasets``, e.g. a histogram number"""
        ...

    @property
    def ambient_temp(self) -> float | None:
        """Temperature during data collection, in K (:mmcif:`_diffrn.ambient_temp`)"""
        ...

    @property
    def source(self) -> RadiationSource:
        """The radiation source"""
        ...

    @property
    def reflections(self) -> Reflections:
        """The reflections"""
        ...


class DiffractionSetBase(Options):
    """
    The fields every kind of :class:`DiffractionSet` has, for the models of each kind to build on; a model of a
    kind sets :attr:`kind` and adds its own fields.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    kind: ClassVar[str]

    id: str = Option(min_length=1, desc="Its id in the bundle's datasets, e.g. a histogram number")
    ambient_temp: float | None = ModelOption(
        None, gt=0, desc='Temperature during data collection, in K', mmcif='_diffrn.ambient_temp'
    )
    source: RadiationSource = Option(desc='The radiation source')
    reflections: Reflections = Option(desc='The reflections')

    @model_validator(mode='after')
    def _wavelengths_known(self) -> 'DiffractionSetBase':
        known = {w.id for w in self.source.wavelengths}
        if unknown := sorted(set(self.reflections.wavelength_id.tolist()) - known):
            raise ValueError(
                f'reflections at wavelength(s) {", ".join(unknown)}, which the source has not '
                f'(it has {", ".join(sorted(known))})'
            )
        return self
