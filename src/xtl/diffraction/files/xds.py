"""
The log files of XDS.
"""

from collections.abc import Callable
from datetime import date
import re
from typing import Any

from xtl.diffraction.crystals import SpaceGroupField, UnitCellField, to_space_group, to_unit_cell
from xtl.files.logfiles import LogFileData, Problems, parse_date, parse_number, parse_numbers
from xtl_core.options import Option, Options


def _blanks(count: int) -> Callable[[], list[None]]:
    return lambda: [None] * count


class XDSVersion(Options):
    """The version of XDS."""

    version: date | None = Option(default=None, desc='Date of the version')
    release: str | None = Option(default=None, desc='Number of the version, e.g. 2026.12. Older versions have none')
    build: str | None = Option(default=None, desc='Build, as year, month and day')


class CorrectInputParams(Options):
    """The input parameters of the CORRECT step."""

    space_group: SpaceGroupField | None = Option(default=None, desc='Space group, given by its number in XDS')
    unit_cell: UnitCellField | None = Option(default=None, desc='Unit cell, in Angstroms and degrees')
    friedels_law: bool | None = Option(default=None, desc='Whether Friedel pairs are treated as equivalent')
    image_template: str | None = Option(default=None, desc='Path to the images, with a `?` for each digit')
    data_range: list[int | None] = Option(default_factory=_blanks(2), desc='First and last image', length=2)
    rotation_axis: list[float | None] = Option(
        default_factory=_blanks(3), desc='Rotation axis in the laboratory frame', length=3
    )
    oscillation_angle: float | None = Option(default=None, desc='Rotation per image, in degrees')
    wavelength: float | None = Option(default=None, desc='Wavelength in Angstroms')
    polarization_fraction: float | None = Option(default=None, desc='Fraction of polarization of the beam')
    detector: str | None = Option(default=None, desc='Type of the detector')
    no_pixels_x: int | None = Option(default=None, desc='Number of pixels along X')
    no_pixels_y: int | None = Option(default=None, desc='Number of pixels along Y')
    pixel_size_x: float | None = Option(default=None, desc='Size of a pixel along X, in mm')
    pixel_size_y: float | None = Option(default=None, desc='Size of a pixel along Y, in mm')
    beam_center_x: float | None = Option(default=None, desc='Origin of the detector along X, in pixels')
    beam_center_y: float | None = Option(default=None, desc='Origin of the detector along Y, in pixels')
    detector_distance: float | None = Option(default=None, desc='Distance of the detector, in mm')
    beam_divergence_esd: float | None = Option(default=None, desc='E.s.d. of the beam divergence, in degrees')
    reflecting_range_esd: float | None = Option(default=None, desc='E.s.d. of the reflecting range, in degrees')
    spot_position_error_max: float | None = Option(default=None, desc='Maximum error of a spot position, in e.s.d.')
    spindle_position_error_max: float | None = Option(
        default=None, desc='Maximum error of a spindle position, in e.s.d.'
    )


class CorrectRefinedParams(Options):
    """The diffraction parameters, refined with all images."""

    indexed_spots: int | None = Option(default=None, desc='Number of indexed spots')
    deviation_spot_position: float | None = Option(
        default=None, desc='Standard deviation of the spot positions, in pixels'
    )
    deviation_spindle_position: float | None = Option(
        default=None, desc='Standard deviation of the spindle positions, in degrees'
    )
    space_group: SpaceGroupField | None = Option(default=None, desc='Space group, given by its number in XDS')
    unit_cell: UnitCellField | None = Option(default=None, desc='Unit cell, in Angstroms and degrees')
    unit_cell_esd: list[float | None] = Option(default_factory=_blanks(6), desc='E.s.d. of the unit cell', length=6)
    mosaicity: float | None = Option(default=None, desc='Mosaicity of the crystal, in degrees')
    beam_center_x: float | None = Option(default=None, desc='Direct beam on the detector along X, in pixels')
    beam_center_y: float | None = Option(default=None, desc='Direct beam on the detector along Y, in pixels')
    detector_distance: float | None = Option(default=None, desc='Distance of the detector, in mm')


class CorrectISa(Options):
    """The error model of the intensities, and the I/sigma it tends to for strong reflections."""

    value: float | None = Option(default=None, desc='Asymptotic I/sigma')
    params: list[float | None] = Option(
        default_factory=_blanks(2), desc='Parameters a and b of the error model', length=2
    )


class CorrectLpData(LogFileData):
    """The version, parameters and error model in ``CORRECT.LP``."""

    xds: XDSVersion = Option(default_factory=XDSVersion, desc='Version of XDS')
    input_params: CorrectInputParams = Option(default_factory=CorrectInputParams, desc='Input parameters')
    refined_params: CorrectRefinedParams = Option(default_factory=CorrectRefinedParams, desc='Refined parameters')
    isa: CorrectISa = Option(default_factory=CorrectISa, desc='Error model')

    @classmethod
    def _parse(cls, text: str, problems: Problems) -> dict[str, Any]:
        lines = text.splitlines()
        header = next((line for line in lines if line.startswith(' ***** CORRECT *****')), None)
        if header is None:
            raise ValueError('it has no output of the CORRECT step')
        return {
            'xds': _parse_version(header, problems),
            'input_params': _parse_input(lines, problems),
            'refined_params': _parse_refined(lines, problems),
            'isa': _parse_isa(lines, problems),
        }


def _block(lines: list[str], start: str, end: str = '') -> list[str]:
    """The lines between one that starts with ``start``, and the first that is ``end``."""
    for i, line in enumerate(lines):
        if line.startswith(start):
            block = lines[i + 1 :]
            ends = (j for j, line in enumerate(block) if line.strip() == end)
            return block[: next(ends, len(block))]
    return []


def _parse_version(line: str, problems: Problems) -> dict[str, Any]:
    """
    The version from the first line of a step, *e.g.* ``(VERSION Jan  2, 2020  BUILT=20200103)``, or in newer
    versions ``(VERSION Jan  2, 2020 v2020.1  BUILT=20200103)``. Its parts are read one by one, so that a new format of
    one doesn't lose the others.
    """
    match = re.search(r'\(VERSION\s+([^)]+)\)', line)
    if not match:
        problems.append(f'version: not found in {line.strip()!r}')
        return {}
    text, _, build = match[1].partition('BUILT=')
    release = re.search(r'(?<!\S)v(\d\S*)', text)
    if release:
        text = text[: release.start()] + text[release.end() :]
    if not build.strip():
        problems.append(f'build: not found in {match[0]!r}')
    parsed = problems.attempt('version', parse_date, text)
    return {
        'version': parsed.date() if parsed else None,
        'release': release[1] if release else None,
        'build': build.strip() or None,
    }


def _parse_word(text: str) -> str:
    if not text.strip():
        raise ValueError('no value')
    return text.split()[0]


def _parse_flag(text: str) -> bool:
    word = _parse_word(text)
    if word not in ('TRUE', 'FALSE'):
        raise ValueError(f'expected TRUE or FALSE, not {word!r}')
    return word == 'TRUE'


def _start(count: int, type_: type = float) -> Callable[[str], Any]:
    """Reads the numbers at the start of a value, which may be followed by a remark."""
    if count == 1:
        return lambda text: parse_number(text, type_, exact=False)
    return lambda text: parse_numbers(text, count, type_, exact=False)


def _parse_space_group(text: str) -> Any:
    return to_space_group(parse_number(text, int, exact=False))


def _parse_unit_cell(text: str) -> Any:
    return to_unit_cell(parse_numbers(text, 6, exact=False))


_INPUT: dict[str, tuple[str, Callable[[str], Any]]] = {
    'space_group': ('SPACE_GROUP_NUMBER', _parse_space_group),
    'unit_cell': ('UNIT_CELL_CONSTANTS', _parse_unit_cell),
    'friedels_law': ("FRIEDEL'S_LAW", _parse_flag),
    'image_template': ('NAME_TEMPLATE_OF_DATA_FRAMES', _parse_word),
    'data_range': ('DATA_RANGE', _start(2, int)),
    'rotation_axis': ('ROTATION_AXIS', _start(3)),
    'oscillation_angle': ('OSCILLATION_RANGE', _start(1)),
    'wavelength': ('X-RAY_WAVELENGTH', _start(1)),
    'polarization_fraction': ('FRACTION_OF_POLARIZATION', _start(1)),
    'detector': ('DETECTOR', _parse_word),
    'no_pixels_x': ('NX', _start(1, int)),
    'no_pixels_y': ('NY', _start(1, int)),
    'pixel_size_x': ('QX', _start(1)),
    'pixel_size_y': ('QY', _start(1)),
    'beam_center_x': ('ORGX', _start(1)),
    'beam_center_y': ('ORGY', _start(1)),
    'detector_distance': ('DETECTOR_DISTANCE', _start(1)),
    'beam_divergence_esd': ('BEAM_DIVERGENCE_E.S.D.', _start(1)),
    'reflecting_range_esd': ('REFLECTING_RANGE_E.S.D.', _start(1)),
    'spot_position_error_max': ('MAXIMUM_ERROR_OF_SPOT_POSITION', _start(1)),
    'spindle_position_error_max': ('MAXIMUM_ERROR_OF_SPINDLE_POSITION', _start(1)),
}
"""The keyword of each input parameter, and how its value is read."""

_REFINED: dict[str, tuple[str, Callable[[str], Any]]] = {
    'indexed_spots': ('REFINED VALUES OF DIFFRACTION PARAMETERS DERIVED FROM', _start(1, int)),
    'deviation_spot_position': ('STANDARD DEVIATION OF SPOT    POSITION (PIXELS)', _start(1)),
    'deviation_spindle_position': ('STANDARD DEVIATION OF SPINDLE POSITION (DEGREES)', _start(1)),
    'space_group': ('SPACE GROUP NUMBER', _parse_space_group),
    'unit_cell': ('UNIT CELL PARAMETERS', _parse_unit_cell),
    'unit_cell_esd': ('E.S.D. OF CELL PARAMETERS', _start(6)),
    'mosaicity': ('CRYSTAL MOSAICITY (DEGREES)', _start(1)),
    'beam_center': ('DETECTOR COORDINATES (PIXELS) OF DIRECT BEAM', _start(2)),
    'detector_distance': ('CRYSTAL TO DETECTOR DISTANCE (mm)', _start(1)),
}
"""The text in front of each refined parameter, and how its value is read."""


def _parse_values(
    found: dict[str, str], keys: dict[str, tuple[str, Callable[[str], Any]]], problems: Problems
) -> dict[str, Any]:
    """The values that could be read, by name; the others are noted."""
    values = {}
    for name, (key, parse) in keys.items():
        if key not in found:
            problems.append(f'{key}: not found')
        elif (value := problems.attempt(key, parse, found[key])) is not None:
            values[name] = value
    return values


def _parse_input(lines: list[str], problems: Problems) -> dict[str, Any]:
    found = {}
    # NB: These parameters are repeated further down in the file, with other values
    for line in _block(lines, ' INPUT PARAMETER VALUES'):
        key, _, value = line.strip().partition('=')
        found[key] = value
        if key in ('NX', 'ORGX'):  # several on the same line
            found.update(re.findall(r'(\w+)=\s*(\S*)', line))
    if not found:
        problems.append('The input parameters are missing')
        return {}
    return _parse_values(found, _INPUT, problems)


def _parse_refined(lines: list[str], problems: Problems) -> dict[str, Any]:
    block = _block(
        lines,
        '  REFINEMENT OF DIFFRACTION PARAMETERS USING ALL IMAGES',
        'THE DATA COLLECTION STATISTICS REPORTED BELOW ASSUMES:',
    )
    found = {key: line[len(key) + 1 :] for line in block for key, _ in _REFINED.values() if line.startswith(f' {key}')}
    if not found:
        problems.append('The refined parameters are missing')
        return {}
    values = _parse_values(found, _REFINED, problems)
    if 'beam_center' in values:
        values['beam_center_x'], values['beam_center_y'] = values.pop('beam_center')
    return values


def _parse_isa(lines: list[str], problems: Problems) -> dict[str, Any]:
    block = _block(lines, '     a        b          ISa')
    if not block:
        problems.append('The error model (ISa) is missing')
        return {}
    numbers = problems.attempt('ISa', parse_numbers, block[-1], 3)
    return {'params': numbers[:2], 'value': numbers[2]} if numbers else {}
