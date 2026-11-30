import logging
import abc
from collections.abc import Mapping
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from xtl_core.system.compatibility.py310 import StrEnum
from xtl.datasets.scattering import AngleQInverseNanometerDtype, IntensityArbitraryDtype, IntensitySigmaArbitraryDtype
from xtl.files.meta import FileContainer, FileFormatMeta

if TYPE_CHECKING:
    from xtl.scattering.metadata import ScatteringProfileMetadata
    from xtl.scattering.profiles import ScatteringProfile


logger = logging.getLogger(__name__)


class Scattering1DFileType(StrEnum):
    """
    Enum for different types of 1D SAXS files.
    """

    DAT = 'atsas_dat'


class Scattering1DFile(FileContainer[Scattering1DFileType, 'ScatteringProfile'], abc.ABC):
    """
    Base class for 1D SAXS file formats.
    """

    file_type: Scattering1DFileType
    """Type of scattering profile file"""


class Scattering1DFileFormats(FileFormatMeta[Scattering1DFile, Scattering1DFileType, 'ScatteringProfile']):
    """
    Metaclass for registering scattering profile file formats.
    This allows for dynamic registration of new file types.
    """

    extensions = {
        Scattering1DFileType.DAT: ['.dat'],
    }
    base_class = Scattering1DFile


read_scattering_profile = Scattering1DFileFormats.read_file
"""Generic reader for scattering profile files."""

write_scattering_profile = Scattering1DFileFormats.write_file
"""Generic writer for scattering profile files."""


class AtsasDatScatteringFile(Scattering1DFile, metaclass=Scattering1DFileFormats):
    """
    Class for reading ATSAS DAT files.
    """

    file_type = Scattering1DFileType.DAT

    _METADATA_RE: re.Pattern = re.compile(
        r'^('
        + '|'.join(
            re.escape(k)
            for k in [
                'Sample description',
                'Sample',
                'Parent(s)',
                'working-directory',
                'angular-axis-file',
                'beamstop-mask-file',
                'creator',
                'creator-version',
            ]
        )
        + r')\s*:\s*(.*)$',
        re.IGNORECASE,
    )
    _DATA_RE: re.Pattern = re.compile(
        r'^\s*'
        r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+'
        r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
        r'(?:\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?\s*$'
    )
    """A data line: q, I and optionally sigma"""

    @staticmethod
    def sniff(file: str | Path) -> bool:
        """
        Check if the file is a valid ATSAS DAT file by looking for key-value pairs and
        two or three columns of data.
        """
        file = Path(file)
        # Same encoding as `read()`; bytes that aren't UTF-8 don't stop the check
        with file.open('r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
            metadata_lines, data_lines = 0, 0
            for line in lines:
                if metadata_lines > 0 and data_lines >= 10:
                    # 10 data points and _some_ metadata
                    return True

                line = line.rstrip('\n')
                metadata = AtsasDatScatteringFile._METADATA_RE.match(line)
                if metadata and len(metadata.groups()) == 2:
                    metadata_lines += 1

                if AtsasDatScatteringFile._DATA_RE.match(line):
                    data_lines += 1

        return False

    def read(self) -> 'ScatteringProfile':
        """
        Read the DAT file.
        """
        from xtl.scattering.profiles import ScatteringProfile
        from xtl.scattering.metadata import AtsasDatScatteringProfileMetadata

        # Read file contents
        # NB: UTF-8 is required for parsing special characters (e.g. deg/A)
        with open(self.file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # Separate data from metadata
        metadata_text = ''
        data: list[tuple[str, ...]] = []
        for line in lines:
            line = line.rstrip('\n')
            if not line:
                # Skip empty lines
                continue
            if match := self._DATA_RE.match(line):
                # First check if the line contains 2 or 3 columns of numbers
                data.append(match.groups() if match.group(3) is not None else match.groups()[:2])
            else:
                # If not, assume it is metadata
                metadata_text += line + '\n'
        no_columns = {len(row) for row in data}
        if len(no_columns) > 1:
            raise ValueError(f'Data lines with and without sigma in file: {self.file}')
        columns = ('q', 'I', 'sigma') if no_columns != {2} else ('q', 'I')

        # Convert to metadata object
        metadata = AtsasDatScatteringProfileMetadata.from_text(metadata_text)
        metadata.name = self.file.stem
        metadata.filepath = self.file

        # Determine radial axis units
        #  Probably always q_nm, but we shall warn when it is not...
        if not metadata.angular_unit:
            logger.warning('No angular unit specified in file: %s', self.file)
        elif metadata.angular_unit != 'nanometer':
            logger.warning("Unexpected angular unit '%s' in file: %s", metadata.angular_unit, self.file)

        # Determine wavelength (in Angstroms, converted from the file's nm)
        if not metadata.wavelength:
            logger.warning('No wavelength specified in file: %s', self.file)

        dtypes = {
            'q': AngleQInverseNanometerDtype(),
            'I': IntensityArbitraryDtype(),
            'sigma': IntensitySigmaArbitraryDtype(),
        }
        return ScatteringProfile(
            data,
            columns=columns,
            dtypes={col: dtypes[col] for col in columns},
            radial_col='q',
            metadata=metadata,
            wavelength=metadata.wavelength or None,
        )

    @classmethod
    def _write(
        cls,
        data: 'ScatteringProfile',
        file: Path,
        *,
        metadata: 'ScatteringProfileMetadata | Mapping[str, Any] | None' = None,
    ) -> None:
        """
        Write the profile as ATSAS does: the metadata around the data, q in nm^-1, and I and sigma (if the profile has
        it) in three ``%e`` columns, with OS-native line endings. The metadata are the profile's, with ``metadata`` on
        top (see ``AtsasDatScatteringProfileMetadata.from_profile()``).
        """
        from xtl.scattering.metadata import AtsasDatScatteringProfileMetadata
        from xtl.units.scattering.radial import RadialUnits

        top, bottom = AtsasDatScatteringProfileMetadata.from_profile(data, metadata).to_text()
        columns = [data.get_radial_array(RadialUnits.Q_NM), data.intensity.astype(np.float64).to_numpy()]
        if data.sigma is not None:
            columns.append(data.sigma.astype(np.float64).to_numpy())
        lines = ''.join(' '.join(f'{value:14.6e}' for value in row) + '\n' for row in zip(*columns))

        with open(file, 'w', encoding='utf-8') as f:
            f.write(top + lines + bottom)
