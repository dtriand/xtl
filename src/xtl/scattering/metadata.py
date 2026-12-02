from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import logging
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, ClassVar

from xtl_core.options import Option, Options
from xtl.scattering.files import Scattering1DFileType

if TYPE_CHECKING:
    from xtl.scattering.profiles import ScatteringProfile


logger = logging.getLogger(__name__)


class ScatteringProfileMetadata(Options):
    """
    Metadata for a 1D scattering profile that were extracted from a file.
    """

    origin_file_type: Scattering1DFileType | None = Option(
        default=None, desc='Type of the file where the profile originates from'
    )
    name: str | None = Option(default=None, desc='Dataset title')
    filepath: Path | None = Option(default=None, desc='File path')
    wavelength: float | None = Option(default=None, ge=0.0, desc='Wavelength in Angstroms')


class AtsasDatScatteringProfileMetadata(ScatteringProfileMetadata):
    """
    Metadata for a 1D scattering profile extracted from an ATSAS DAT file.
    """

    _SAMPLE_LINE_RE: ClassVar[re.Pattern[str]] = re.compile(r'^c=\s*[-+\d.eE]*\s*mg/ml\s+Code:', re.IGNORECASE)
    """The ``Sample`` line at the top of the DAT file, which includes concentration and sample code"""

    origin_file_type: Scattering1DFileType = Option(
        default=Scattering1DFileType.DAT, desc='Type of the file where the profile originates from'
    )
    description: str | None = Option(default=None, desc='Sample description', alias='Sample description')
    parents: list[str] = Option(default_factory=list, desc='Parent scattering profiles', alias='Parent(s)')
    working_directory: str | None = Option(
        default=None, desc='Working directory for data reduction and processing', alias='working-directory'
    )
    angular_axis_file: str | None = Option(
        default=None, desc='File containing angular axis information', alias='angular-axis-file'
    )
    mask_file: str | None = Option(default=None, desc='Mask file for data reduction', alias='beamstop-mask-file')
    detector_response_file: str | None = Option(
        default=None, desc='File containing detector response information', alias='detector-response-file'
    )
    flatfield_file: str | None = Option(
        default=None, desc='File containing flat-field information', alias='flatfield-file'
    )
    beam_center_x: float | None = Option(default=None, desc='Beam center x coordinate', alias='beam-center-x')
    beam_center_y: float | None = Option(default=None, desc='Beam center y coordinate', alias='beam-center-y')
    unit_time: float | None = Option(default=None, alias='unit-time')
    channel_first: int | float | None = Option(default=None, alias='channel-first')
    channel_last: int | float | None = Option(default=None, alias='channel-last')
    angular_unit: str | None = Option(default=None, desc='Units for radial axis', alias='angular-unit')
    petra_current: float | None = Option(default=None, desc='PETRA III current in mA', alias='PETRA Current')
    bragg_angle: float | None = Option(default=None, alias='Bragg Angle [°]')
    wavelength: float | None = Option(
        default=None, ge=0.0, desc='Wavelength in Angstroms', alias='Wavelength [nm]'
    )  # NB: nm in the file, converted when read and written
    energy: float | None = Option(default=None, desc='Energy in eV', alias='Energy [eV]')
    qbpm_1: float | None = Option(default=None, alias='QBPM 1')
    diode_1: float | None = Option(default=None, alias='Diode 1')
    diode_2: float | None = Option(default=None, alias='Diode 2')
    piezo_x: float | None = Option(
        default=None, desc='SEU2B piezo motor x coordinate in mm', alias='Piezo motor X position [mm]'
    )
    piezo_y: float | None = Option(
        default=None, desc='SEU2B piezo motor y coordinate in mm', alias='Piezo motor Y position [mm]'
    )
    piezo_z: float | None = Option(
        default=None, desc='SEU2B piezo motor z coordinate in mm', alias='Piezo motor Z position [mm]'
    )
    detector_distance: float | None = Option(
        default=None, desc='Sample to detector distance in m', alias='Detector Distance [m]'
    )
    sample_code: str | None = Option(default=None, desc='Sample code', alias='Code')
    exposure_delay: float | None = Option(default=None, desc='Exposure delay in s', alias='Exposure Delay [s]')
    concentration: float | None = Option(default=None, desc='Concentration in mg/mL', alias='Concentration [mg/ml]')
    contrast: float | None = Option(default=None, desc='Sample contrast in 10^10 cm^-2', alias='Contrast [10^10cm^-2]')
    exposure_period: float | None = Option(default=None, desc='Exposure period in s', alias='Exposure period [s]')
    buffer: str | None = Option(default=None, desc='Buffer description', alias='Buffer')
    run_no: int | float | None = Option(
        default=None, desc='Run number', alias='Run Number'
    )  # NB: int for single runs, float for merged runs
    detector: str | None = Option(default=None, desc='Detector name', alias='Detector Name')
    partial_specific_volume: float | None = Option(
        default=None, desc='Partial specific volume in cm^3/g', alias='Partial Specific Volume [cm^3/g]'
    )
    exposure_time: float | None = Option(default=None, desc='Exposure time in s', alias='Exposure time [s]')
    transmission: float | None = Option(
        default=None,
        desc='Mean transmitted beam intensity as recorded (not normalized to the incident beam)',
        alias='Transmitted Beam (mean)',
    )
    time_start: datetime | None = Option(default=None, desc='Start time of data collection', alias='Timestamp (begin)')
    time_end: datetime | None = Option(default=None, desc='End time of data collection', alias='Timestamp (end)')
    creator: str | None = Option(default=None, desc='Program that created the file', alias='creator')
    creator_version: str | None = Option(default=None, desc='Version of creator program', alias='creator-version')
    frame_no: int | None = Option(default=None, desc='Frame number', alias='Frame Number')
    extra: list[tuple[str, str]] = Option(
        default_factory=list, desc='Metadata lines without a field, or repeating a key, in the order of the file'
    )

    @classmethod
    def from_text(cls, text: str) -> AtsasDatScatteringProfileMetadata:
        """
        Initialize a metadata instance from a text block containing ATSAS DAT formatted metadata, i.e. key-value pairs
        separated by a colon. Lines that do not match this format are ignored.

        :param text: The metadata lines of the file
        :raises OptionsValidationError: If a value doesn't fit its field
        """
        # `Option(alias=...)` sets the serialization alias
        aliases = {field.serialization_alias for field in cls.model_fields.values() if field.serialization_alias}
        data: dict[str, Any] = {}
        extra: list[tuple[str, str]] = []
        parents: list[str] = []
        for line in text.splitlines():
            groups = line.split(':', maxsplit=1)
            if len(groups) != 2:
                # Ignore lines that don't have a key-value pair
                continue

            key, value = groups[0].strip(), groups[1].strip()
            if key == 'parent':
                # Populate parents from the `parent` lines at the end of the file
                #  since they keep paths with whitespace intact
                if value:
                    parents.append(value)
            elif key == 'Sample' and cls._SAMPLE_LINE_RE.match(value):
                # Ignore the top sample line, since it can be reconstructed from the concentration and the code
                continue
            elif key in aliases and key not in data:
                # Every other known key
                if not value:
                    # If the value is empty, leave the field unset
                    continue
                # Parse the top `Parent(s)` line, but it may be incorrect if filepaths contain whitespace
                data[key] = value.split() if key == 'Parent(s)' else value
            else:
                # Everything else goes into `extra`, in parsing order
                extra.append((key, value))

        if parents:
            # Replace the `Parent(s)` field with the `parent` lines
            data['Parent(s)'] = parents
        if 'Wavelength [nm]' in data:
            # nm in the file, Angstroms in the model
            try:
                data['Wavelength [nm]'] = float(data['Wavelength [nm]']) * 10
            except ValueError:
                pass  # Left to the validation
        return cls(**data, extra=extra)

    @classmethod
    def from_profile(
        cls,
        profile: ScatteringProfile,
        metadata: ScatteringProfileMetadata | Mapping[str, Any] | None = None,
    ) -> AtsasDatScatteringProfileMetadata:
        """
        Metadata for writing a profile to an ATSAS DAT file, in three layers, each over the one before: the profile's
        own metadata (from another format, only the fields that all formats share), then ``metadata``, then what the
        profile itself says (the wavelength, the units of the radial axis, which the writer converts to). A difference
        between the last layer and the others is logged as a warning.

        :param profile: The profile to write
        :param metadata: Metadata on top of the profile's own: an instance (replaces it, converted like the profile's)
            or a mapping of field names or file keys to values, in the units of the fields (e.g. the wavelength in
            Angstroms)
        :raises OptionsValidationError: If a value doesn't fit its field
        """
        data = cls._fields_of(profile.metadata)
        if isinstance(metadata, ScatteringProfileMetadata):
            data = cls._fields_of(metadata)
        elif metadata is not None:
            # `Options.__init__` maps the file keys to field names, unless both are given
            update = cls(**metadata).model_dump(exclude_unset=True)
            data.update(update)

        # What the profile says wins
        for name, value in (('wavelength', profile.wavelength), ('angular_unit', 'nanometer')):
            if value is None:
                continue
            old = data.get(name)
            if old is not None and old != value and not (isinstance(old, float) and math.isclose(old, value)):
                logger.warning('Metadata %s %r differs from the profile, %r is written', name, old, value)
            data[name] = value
        return cls(**data)

    @classmethod
    def _fields_of(cls, metadata: ScatteringProfileMetadata | None) -> dict[str, Any]:
        """The values of ``metadata`` for the fields of this class; all of them if it is one."""
        if metadata is None:
            return {}
        if isinstance(metadata, cls):
            return metadata.model_dump()
        shared = ScatteringProfileMetadata.model_fields.keys() - {'origin_file_type'}
        return metadata.model_dump(include=shared)

    def to_text(self) -> tuple[str, str]:
        """
        The metadata as ATSAS writes them, around the data: the description, the sample
        (concentration and code) and the parents above; below, the fields in order, the
        lines of ``extra``, a ``parent`` line for each parent, and the creator last.
        Values are reformatted (e.g. ``1.00338E+02`` as ``100.338``).

        :return: The lines above and below the data, each ending with a newline
        """
        top = [
            f'Sample description: {self.description or ""}',
            f'Sample:   c= {self.concentration or 0.0:.4f} mg/ml  Code: {self.sample_code or ""}',
            f'Parent(s): {" ".join(self.parents)}',
        ]

        first = {'description', 'parents'}
        last = ('creator', 'creator_version')
        bottom = []
        for name, field in type(self).model_fields.items():
            alias = field.serialization_alias
            if not alias or name in first or name in last:
                continue
            value = getattr(self, name)
            if value is None:
                continue
            if name == 'wavelength':
                value = value / 10  # Angstroms in the model, nm in the file
            bottom.append(f'{alias}: {self._format(value)}')
        bottom += [f'{key}: {value}' for key, value in self.extra]
        bottom += [f'parent: {parent}' for parent in self.parents]
        for name in last:
            if (value := getattr(self, name)) is not None:
                bottom.append(f'{type(self).model_fields[name].serialization_alias}: {value}')

        return '\n'.join(top) + '\n', '\n'.join(bottom) + '\n'

    @staticmethod
    def _format(value: Any) -> str:
        if isinstance(value, datetime):
            # Milliseconds, as ATSAS writes them, unless that loses some
            if value.microsecond % 1000:
                return value.strftime('%Y-%m-%d %H:%M:%S.%f')
            return value.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        if isinstance(value, float):
            # 15 digits: what a double keeps, without the noise of unit conversions
            #  (`0.12397900000000002`)
            return f'{value:.15g}'
        return str(value)


ScatteringProfileMetadataType = ScatteringProfileMetadata | AtsasDatScatteringProfileMetadata
