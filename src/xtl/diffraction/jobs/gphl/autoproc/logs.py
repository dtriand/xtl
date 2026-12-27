"""
The log files of autoPROC, each as a model of what it says.
"""

from collections.abc import Callable, Iterable
from datetime import datetime
from itertools import islice
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from xtl.diffraction.crystals import SpaceGroupField, UnitCellField, to_space_group, to_unit_cell
from xtl.diffraction.files.xds import CorrectLpData
from xtl.files.logfiles import LogFileData, Problems, parse_date, parse_number, parse_numbers
from xtl.shared.dependencies import requires_extra
from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import Self
from xtl_core.utils.paths import absolute_path

with requires_extra('extra'):
    from defusedxml import ElementTree

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element


def _parse_xml(text: str) -> 'Element':
    try:
        return ElementTree.fromstring(text)
    except ElementTree.ParseError as e:
        raise ValueError(f'invalid XML: {e}') from e


def _text(element: 'Element | None') -> str:
    return (element.text or '').strip() if element is not None else ''


# The units of each kind of value, and the conversion to the one that is kept
_SECONDS = {'s': lambda v: v, 'seconds': lambda v: v}
_MILLIMETRES = {'mm': lambda v: v, 'cm': lambda v: v * 10, 'm': lambda v: v * 1000}
_ANGSTROMS = {'A': lambda v: v, 'nm': lambda v: v * 10}
_DEGREES = {'deg': lambda v: v, 'degree': lambda v: v}
_PIXELS = {'px': lambda v: v, 'pixel': lambda v: v}

_IMGINFO: dict[str, tuple[tuple[str, ...], dict[str, Callable[[float], float]]]] = {
    'exposure time': (('exposure_time',), _SECONDS),
    'distance': (('detector_distance',), _MILLIMETRES),
    'wavelength': (('wavelength',), _ANGSTROMS),
    'Phi-angle': (('phi_angle',), _DEGREES),
    'Omega-angle (start, end)': (('omega_angle_start', 'omega_angle_end'), _DEGREES),
    'Oscillation-angle in Omega': (('omega_angle_step',), _DEGREES),
    'Kappa-angle': (('kappa_angle',), _DEGREES),
    '2-Theta angle': (('two_theta_angle',), _DEGREES),
    'Beam centre in X': (('beam_center_x',), _PIXELS),
    'Beam centre in Y': (('beam_center_y',), _PIXELS),
}
"""The values of each item of ``imginfo.xml`` that has a unit."""


class ImgInfoData(LogFileData):
    """
    What autoPROC read from the headers of a sweep's images (``imginfo.xml``). Values that
    the images don't have are ``None``.
    """

    collection_time: datetime | None = Option(default=None, desc='When the images were collected')
    exposure_time: float | None = Option(default=None, desc='Exposure time per image, in seconds')
    detector_distance: float | None = Option(default=None, desc='Distance of the detector, in mm')
    wavelength: float | None = Option(default=None, desc='Wavelength in Angstroms')
    phi_angle: float | None = Option(default=None, desc='Phi angle of the goniostat, in degrees')
    omega_angle_start: float | None = Option(default=None, desc='Omega angle at the first image, in degrees')
    omega_angle_end: float | None = Option(default=None, desc='Omega angle at the last image, in degrees')
    omega_angle_step: float | None = Option(default=None, desc='Rotation in omega per image, in degrees')
    kappa_angle: float | None = Option(default=None, desc='Kappa angle of the goniostat, in degrees')
    two_theta_angle: float | None = Option(default=None, desc='2-theta angle of the detector, in degrees')
    beam_center_x: float | None = Option(default=None, desc='Beam centre along X, in pixels')
    beam_center_y: float | None = Option(default=None, desc='Beam centre along Y, in pixels')
    no_images: int | None = Option(default=None, desc='Number of images')
    image_first: int | None = Option(default=None, desc='Number of the first image')
    image_last: int | None = Option(default=None, desc='Number of the last image')

    @classmethod
    def _parse(cls, text: str, problems: Problems) -> dict[str, Any]:
        # The file has no root element, so it isn't valid XML by itself
        content = re.sub(r'^\s*<\?xml[^>]*>', '', text)
        root = _parse_xml(f'<root>{content}</root>')
        items = {_text(item.find('id')): item for item in root.findall('item')}
        if not items:
            raise ValueError('it has no items')

        data: dict[str, Any] = {}
        if 'date' in items:
            data['collection_time'] = problems.attempt('date', parse_date, _text(items['date'].find('value')))
        for id_, (names, units) in _IMGINFO.items():
            if id_ in items:
                numbers = problems.attempt(id_, cls._parse_quantity, items[id_], len(names), units)
                data.update(zip(names, numbers or []))
        id_ = 'Number of images in sweep'
        if id_ in items:
            numbers = problems.attempt(id_, cls._parse_images, _text(items[id_].find('value')))
            data.update(zip(('no_images', 'image_first', 'image_last'), numbers or []))
        return data

    @staticmethod
    def _parse_quantity(item: 'Element', count: int, units: dict[str, Callable[[float], float]]) -> list[float]:
        unit = _text(item.find('unit'))
        if unit not in units:
            raise ValueError(f'expected a unit from {", ".join(units)}, not {unit!r}')
        return [units[unit](number) for number in parse_numbers(_text(item.find('value')), count)]

    @staticmethod
    def _parse_images(text: str) -> list[int]:
        match = re.fullmatch(r'(\d+)\s*\(\s*(\d+)\s*-\s*(\d+)\s*\)', text)
        if not match:
            raise ValueError(f'expected a number and a range, not {text!r}')
        return [int(number) for number in match.groups()]


class ShellStatistics(Options):
    """The merging statistics of a resolution shell."""

    resolution_low: float | None = Option(default=None, desc='Low resolution limit, in Angstroms')
    resolution_high: float | None = Option(default=None, desc='High resolution limit, in Angstroms')
    r_merge: float | None = Option(default=None, desc='Rmerge')
    r_meas_within_i_plus_minus: float | None = Option(default=None, desc='Rmeas, within I+ and I-')
    r_meas_all_i_plus_i_minus: float | None = Option(default=None, desc='Rmeas, of all I+ and I-')
    r_pim_within_i_plus_minus: float | None = Option(default=None, desc='Rpim, within I+ and I-')
    r_pim_all_i_plus_i_minus: float | None = Option(default=None, desc='Rpim, of all I+ and I-')
    no_observations: int | None = Option(default=None, desc='Number of observations')
    no_observations_unique: int | None = Option(default=None, desc='Number of unique reflections')
    i_over_sigma_mean: float | None = Option(default=None, desc='Mean I/sigma(I)')
    completeness: float | None = Option(default=None, desc='Completeness, in %')
    multiplicity: float | None = Option(default=None, desc='Multiplicity')
    cc_half: float | None = Option(default=None, desc='CC1/2')
    anomalous_completeness: float | None = Option(default=None, desc='Anomalous completeness, in %')
    anomalous_multiplicity: float | None = Option(default=None, desc='Anomalous multiplicity')
    anomalous_cc: float | None = Option(default=None, desc='Anomalous CC1/2')
    dano_over_sigma_dano: float | None = Option(default=None, desc='Mean of |DANO|/sigma(DANO)')


_STATISTICS: dict[str, tuple[str, type]] = {
    'resolution_low': ('resolutionLimitLow', float),
    'resolution_high': ('resolutionLimitHigh', float),
    'r_merge': ('rMerge', float),
    'r_meas_within_i_plus_minus': ('rMeasWithinIPlusIMinus', float),
    'r_meas_all_i_plus_i_minus': ('rMeasAllIPlusIMinus', float),
    'r_pim_within_i_plus_minus': ('rPimWithinIPlusIMinus', float),
    'r_pim_all_i_plus_i_minus': ('rPimAllIPlusIMinus', float),
    'no_observations': ('nTotalObservations', int),
    'no_observations_unique': ('nTotalUniqueObservations', int),
    'i_over_sigma_mean': ('meanIOverSigI', float),
    'completeness': ('completeness', float),
    'multiplicity': ('multiplicity', float),
    'cc_half': ('ccHalf', float),
    'anomalous_completeness': ('anomalousCompleteness', float),
    'anomalous_multiplicity': ('anomalousMultiplicity', float),
    'anomalous_cc': ('ccAnomalous', float),
    'dano_over_sigma_dano': ('DanoOverSigDano', float),
}
"""The tag of each statistic, and its type."""

_SHELLS = {'overall': 'overall', 'inner': 'innerShell', 'outer': 'outerShell'}


class Statistics(Options):
    """The merging statistics of all reflections, and of the first and last resolution shell."""

    overall: ShellStatistics = Option(default_factory=ShellStatistics, desc='All reflections')
    inner: ShellStatistics = Option(default_factory=ShellStatistics, desc='Shell with the lowest resolution')
    outer: ShellStatistics = Option(default_factory=ShellStatistics, desc='Shell with the highest resolution')


def _parse_tag(
    parent: 'Element', tag: str, parse: Callable[..., Any], *args: Any, problems: Problems, where: str = ''
) -> Any:
    """The value of a child element, or ``None`` if it's missing or can't be read, which is noted."""
    element = parent.find(tag)
    name = f'{where}{tag}'
    if element is None:
        problems.append(f'{name}: not found')
        return None
    return problems.attempt(name, parse, _text(element), *args)


class TruncateXmlData(LogFileData):
    """The unit cell and merging statistics of the isotropic data (``truncate-unique.xml``)."""

    processing_time: datetime | None = Option(default=None, desc='When the data were scaled')
    space_group: SpaceGroupField | None = Option(default=None, desc='Space group')
    unit_cell: UnitCellField | None = Option(default=None, desc='Unit cell, in Angstroms and degrees')
    wavelength: float | None = Option(default=None, desc='Wavelength in Angstroms')
    statistics: Statistics = Option(default_factory=Statistics, desc='Merging statistics')
    autoproc_version: str | None = Option(default=None, desc='Version of autoPROC, if known')

    @classmethod
    def _parse(cls, text: str, problems: Problems) -> dict[str, Any]:
        root = _parse_xml(text)
        data: dict[str, Any] = {}

        program = _text(root.find('AutoProcProgramContainer/AutoProcProgram/processingPrograms'))
        if match := re.match(r'autoPROC\s+(\d\S*)', program):
            data['autoproc_version'] = match[1]

        if (crystal := root.find('AutoProc')) is None:
            problems.append('The unit cell (AutoProc) is missing')
        else:
            data['space_group'] = _parse_tag(crystal, 'spaceGroup', to_space_group, problems=problems)
            data['wavelength'] = _parse_tag(crystal, 'wavelength', parse_number, problems=problems)
            cell = [
                _parse_tag(crystal, f'refinedCell_{name}', parse_number, problems=problems)
                for name in ('a', 'b', 'c', 'alpha', 'beta', 'gamma')
            ]
            if None not in cell:
                data['unit_cell'] = problems.attempt('refinedCell', to_unit_cell, cell)

        if (scaling := root.find('AutoProcScalingContainer/AutoProcScaling')) is None:
            problems.append('The details of the scaling (AutoProcScaling) are missing')
        else:
            data.update(cls._parse_scaling(scaling, problems))

        shells = {
            _text(shell.find('scalingStatisticsType')): shell
            for shell in root.findall('AutoProcScalingContainer/AutoProcScalingStatistics')
        }
        data['statistics'] = {}
        for name, type_ in _SHELLS.items():
            if type_ not in shells:
                problems.append(f'The statistics of the shell {type_!r} are missing')
                continue
            data['statistics'][name] = {
                key: _parse_tag(shells[type_], tag, parse_number, number, problems=problems, where=f'{type_}/')
                for key, (tag, number) in _STATISTICS.items()
            }
        return data

    @classmethod
    def _parse_scaling(cls, scaling: 'Element', problems: Problems) -> dict[str, Any]:
        return {'processing_time': _parse_tag(scaling, 'recordTimeStamp', parse_date, problems=problems)}


class StaranisoXmlData(TruncateXmlData):
    """
    The unit cell and merging statistics of the anisotropic data, and the ellipsoid of their
    resolution (``staraniso_alldata-unique.xml``).
    """

    resolution_ellipsoid_axes: list[list[float | None]] = Option(
        default_factory=lambda: [[None] * 3 for _ in range(3)], desc='Directions of the axes of the ellipsoid', length=3
    )
    resolution_limits: list[float | None] = Option(
        default_factory=lambda: [None] * 3, desc='Resolution along each axis, in Angstroms', length=3
    )

    @classmethod
    def _parse_scaling(cls, scaling: 'Element', problems: Problems) -> dict[str, Any]:
        def number(name: str) -> float | None:
            return _parse_tag(scaling, f'resolutionEllipsoid{name}', parse_number, problems=problems)

        return super()._parse_scaling(scaling, problems) | {
            'resolution_ellipsoid_axes': [[number(f'Axis{i}{j}') for j in (1, 2, 3)] for i in (1, 2, 3)],
            'resolution_limits': [number(f'Value{i}') for i in (1, 2, 3)],
        }


_BANNER_LINES = 50


def read_version(stdout: str | Path) -> str | None:
    """
    The version of autoPROC, from the banner at the start of its standard output; ``None`` if it
    isn't there, or the file can't be read.

    :param stdout: The file with the standard output.
    """
    try:
        with Path(stdout).open(encoding='utf-8', errors='replace') as f:
            # Only the start, since other programs tell their versions further down
            for line in islice(f, _BANNER_LINES):
                if match := re.match(r'\s*Version:\s+(\d\S*)', line):
                    return match[1]
    except OSError:
        pass
    return None


class AutoPROCLogs(Options):
    """
    The log files of a run of autoPROC. Files that are missing or can't be read don't raise an
    error: their values are ``None``, and their ``problems`` tell what is wrong.
    """

    directory: Path = Option(desc='Output directory of autoPROC')
    imginfo: dict[str, ImgInfoData] = Option(desc='The image headers of each sweep, by its ID')
    truncate: TruncateXmlData = Option(desc='The isotropic data')
    staraniso: StaranisoXmlData = Option(desc='The anisotropic data')
    correct: dict[str, CorrectLpData] = Option(desc='The scaling of each sweep by XDS, by its ID')
    autoproc_version: str | None = Option(default=None, desc='Version of autoPROC, if known')

    @classmethod
    def from_directory(cls, directory: str | Path, sweep_ids: Iterable[str], stdout: str | Path | None = None) -> Self:
        """
        Read the log files in an output directory.

        :param directory: The directory that autoPROC wrote its output to.
        :param sweep_ids: The IDs that the sweeps were given in autoPROC, in the same order.
        :param stdout: The file with autoPROC's standard output, which tells its version if the
            log files don't, as after most failed runs.
        :raises ValueError: If there are no IDs, or two are the same.
        """
        directory = absolute_path(directory)
        sweep_ids = list(sweep_ids)
        if not sweep_ids or len(set(sweep_ids)) < len(sweep_ids):
            raise ValueError(f'Every sweep must have an ID of its own, not {sweep_ids}')
        # The files of a single sweep are next to the others
        sweeps = {id_: directory / id_ if len(sweep_ids) > 1 else directory for id_ in sweep_ids}
        truncate = TruncateXmlData.from_file_or_blank(directory / 'truncate-unique.xml')
        staraniso = StaranisoXmlData.from_file_or_blank(directory / 'staraniso_alldata-unique.xml')
        version = truncate.autoproc_version or staraniso.autoproc_version
        if version is None and stdout is not None:
            version = read_version(stdout)
        return cls(
            directory=directory,
            imginfo={id_: ImgInfoData.from_file_or_blank(sweep / 'imginfo.xml') for id_, sweep in sweeps.items()},
            truncate=truncate,
            staraniso=staraniso,
            correct={id_: CorrectLpData.from_file_or_blank(sweep / 'CORRECT.LP') for id_, sweep in sweeps.items()},
            autoproc_version=version,
        )

    @property
    def all(self) -> list[LogFileData]:
        """Every log file, also those that are missing."""
        return [*self.imginfo.values(), self.truncate, self.staraniso, *self.correct.values()]
