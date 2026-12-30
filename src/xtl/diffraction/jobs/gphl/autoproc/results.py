"""
The results of a run of autoPROC: the merged data, what is known of each sweep, and the files.
"""

from collections.abc import Iterable
from datetime import datetime
import os
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Literal, overload

from pydantic import field_serializer

from xtl.diffraction.crystals import UnitCellField
from xtl.diffraction.files.xds import CorrectLpData
from xtl.diffraction.jobs.gphl.autoproc.logs import (
    AutoPROCLogs,
    ImgInfoData,
    ShellStatistics,
    StaranisoXmlData,
    TruncateXmlData,
)
from xtl.diffraction.reflections.merging import AnisotropicData, EllipsoidAxis, MergedData, MergingStatistics
from xtl_core.options import Option, Options, VersionedOptions
from xtl_core.system.compatibility.py310 import Self
from xtl_core.utils.paths import absolute_path, directory_size

RESULTS_NAME = 'xtl_autoPROC_results.json'
"""File name of the results of a run."""

FILES = {
    'mtz.iso': 'truncate-unique.mtz',
    'mtz.aniso': 'staraniso_alldata-unique.mtz',
    'statistics.iso': 'truncate-unique.xml',
    'statistics.aniso': 'staraniso_alldata-unique.xml',
    'report.iso': 'report.pdf',
    'report.aniso': 'report_staraniso.pdf',
    'summary': 'summary.html',
}
"""The files of a run, by their role."""

_STATISTICS = {
    'd_max': 'resolution_low',
    'd_min': 'resolution_high',
    'n_observations': 'no_observations',
    'n_unique': 'no_observations_unique',
    'completeness': 'completeness',
    'multiplicity': 'multiplicity',
    'i_over_sigma': 'i_over_sigma_mean',
    'cc_half': 'cc_half',
    'r_merge': 'r_merge',
    'r_meas': 'r_meas_all_i_plus_i_minus',
    'r_pim': 'r_pim_all_i_plus_i_minus',
    'r_meas_anomalous': 'r_meas_within_i_plus_minus',
    'r_pim_anomalous': 'r_pim_within_i_plus_minus',
    'completeness_anomalous': 'anomalous_completeness',
    'multiplicity_anomalous': 'anomalous_multiplicity',
    'cc_anomalous': 'anomalous_cc',
    'dano_over_sigma': 'dano_over_sigma_dano',
}
"""The name of each statistic in the log files."""

_METRICS = ('completeness', 'multiplicity', 'i_over_sigma', 'cc_half', 'r_meas', 'r_pim')
"""The statistics that sum up a run, overall and in the outer shell."""


class Problem(Options):
    """Something that couldn't be read."""

    file: PurePosixPath = Option(desc='The file, relative to the output directory')
    message: str = Option(desc='What could not be read, and why')


class DetectorGeometry(Options):
    """Where the detector is."""

    distance: float | None = Option(default=None, desc='Distance of the detector, in mm')
    beam_center_x: float | None = Option(default=None, desc='Beam centre along X, in pixels')
    beam_center_y: float | None = Option(default=None, desc='Beam centre along Y, in pixels')


class SweepResults(Options):
    """What is known of a sweep after it was processed. What isn't known is ``None``."""

    sweep_id: str = Option(desc='ID of the sweep in autoPROC')
    collected: datetime | None = Option(default=None, desc='When the images were collected')
    exposure_time: float | None = Option(default=None, desc='Exposure time per image, in seconds')
    first_image: int | None = Option(default=None, desc='Number of the first image that was processed')
    last_image: int | None = Option(default=None, desc='Number of the last image that was processed')
    oscillation_angle: float | None = Option(default=None, desc='Rotation per image, in degrees')
    header: DetectorGeometry = Option(
        default_factory=DetectorGeometry, desc='The geometry according to the headers of the images'
    )
    refined: DetectorGeometry = Option(default_factory=DetectorGeometry, desc='The geometry after its refinement')
    unit_cell: UnitCellField | None = Option(default=None, desc='Unit cell, refined with the geometry')
    mosaicity: float | None = Option(default=None, desc='Mosaicity of the crystal, in degrees')
    spot_deviation: float | None = Option(default=None, desc='Standard deviation of the spot positions, in pixels')
    spindle_deviation: float | None = Option(
        default=None, desc='Standard deviation of the spindle positions, in degrees'
    )
    isa: float | None = Option(default=None, desc='Asymptotic I/sigma')


class AutoPROCResults(VersionedOptions):
    """
    The results of a run of autoPROC. They are read from its log files; whatever is missing
    there or can't be read is ``None``, and ``problems`` tells why.
    """

    # NB: Raise it when the layout changes, with an upgrade step for the results saved before
    _version_path: ClassVar[str] = 'layout_version'
    _current_version: ClassVar[str] = '1.0.0'

    layout_version: str = Option(default='1.0.0', desc='Version of the layout of these results')
    directory: Path = Option(desc='Output directory of autoPROC')
    outcome: Literal['complete', 'isotropic_only', 'failed'] = Option(
        desc='Whether autoPROC wrote the anisotropic reflections, only the isotropic ones, or none'
    )
    versions: dict[str, str] = Option(default_factory=dict, desc='Versions of the programs, if known')
    isotropic: MergedData | None = Option(default=None, desc='The data with an isotropic resolution')
    anisotropic: AnisotropicData | None = Option(default=None, desc='The data with an anisotropic resolution')
    sweeps: list[SweepResults] = Option(default_factory=list, desc='The sweeps, in the order they were given')
    files: dict[str, PurePosixPath] = Option(
        default_factory=dict, desc='The files that exist, by their role, relative to the output directory'
    )
    disk_space: int | None = Option(default=None, desc='Size of all files in the output directory, in bytes')
    problems: list[Problem] = Option(default_factory=list, desc='What could not be read')

    @classmethod
    def from_directory(cls, directory: str | Path, sweep_ids: Iterable[str], stdout: str | Path | None = None) -> Self:
        """
        Read the results in an output directory of autoPROC.

        :param directory: The directory that autoPROC wrote its output to.
        :param sweep_ids: The IDs that the sweeps were given in autoPROC, in the same order.
        :param stdout: The file with autoPROC's standard output, which tells its version if the
            log files don't.
        :raises ValueError: If there are no IDs, or two are the same.
        """
        return cls.from_logs(AutoPROCLogs.from_directory(directory, sweep_ids, stdout))

    @classmethod
    def from_logs(cls, logs: AutoPROCLogs) -> Self:
        """The results, from log files that were read already."""
        files = {role: logs.directory / name for role, name in FILES.items()}
        for id_ in logs.imginfo:
            files[f'dat.{id_}'] = logs.directory / f'{id_}.dat'
            files[f'imginfo.{id_}'] = logs.imginfo[id_].file
            files[f'correct.{id_}'] = logs.correct[id_].file
        files = {role: _relative(file, logs.directory) for role, file in files.items() if file.exists()}

        builds = [correct.xds.build for correct in logs.correct.values()]
        versions = {
            'autoproc': logs.autoproc_version,
            'xds': next(filter(None, builds), None),
        }
        return cls(
            directory=logs.directory,
            outcome='complete' if 'mtz.aniso' in files else 'isotropic_only' if 'mtz.iso' in files else 'failed',
            versions={program: version for program, version in versions.items() if version},
            isotropic=MergedData(**_merged(logs.truncate)) if logs.truncate.is_read else None,
            anisotropic=AnisotropicData(**_merged(logs.staraniso), ellipsoid=_ellipsoid(logs.staraniso))
            if logs.staraniso.is_read
            else None,
            sweeps=[_sweep(id_, logs.imginfo[id_], logs.correct[id_]) for id_ in logs.imginfo],
            files=files,
            disk_space=directory_size(logs.directory),
            problems=[
                Problem(file=_relative(log.file, logs.directory), message=message)
                for log in logs.all
                for message in log.problems
            ],
        )

    def path(self, role: str) -> Path:
        """
        The path to a file.

        :raises KeyError: If autoPROC didn't write it.
        """
        return self.directory / self.files[role]

    def metrics(self) -> dict[str, float | int | str]:
        """
        The numbers that sum up the run, *e.g.* for a table of runs, with flat names:
        ``cc_half.outer.aniso``, or ``isa`` for a single sweep and ``isa.<sweep ID>`` for
        several. Those that aren't known are left out.
        """
        metrics: dict[str, Any] = {'outcome': self.outcome}
        for kind, data in (('iso', self.isotropic), ('aniso', self.anisotropic)):
            if data is None:
                continue
            metrics[f'space_group.{kind}'] = data.space_group.xhm() if data.space_group else None
            metrics[f'd_min.{kind}'] = data.overall.d_min if data.overall else None
            for shell, statistics in (('overall', data.overall), ('outer', data.outer)):
                if statistics is not None:
                    metrics |= {f'{name}.{shell}.{kind}': getattr(statistics, name) for name in _METRICS}
        for sweep in self.sweeps:
            suffix = f'.{sweep.sweep_id}' if len(self.sweeps) > 1 else ''
            metrics |= {f'{name}{suffix}': getattr(sweep, name) for name in ('isa', 'mosaicity')}
        return {name: value for name, value in metrics.items() if value is not None}

    @field_serializer('directory', when_used='json')
    def _dump_directory(self, directory: Path) -> str:
        return directory.as_posix()  # it may be read on another system

    @overload
    def to_json(self, filename: None = None, /, **kwargs: Any) -> str: ...

    @overload
    def to_json(self, filename: str | Path, /, **kwargs: Any) -> Path: ...

    def to_json(self, filename: str | Path | None = None, /, **kwargs: Any) -> str | Path:
        """
        Write the results to a JSON file, or return them as a string, see
        :meth:`Options.to_json() <xtl_core.options.base.Options.to_json>`. In a file, the
        output directory is relative to that file, so that both can be moved together.
        """
        if filename is None:
            return super().to_json(**kwargs)
        try:
            directory = Path(os.path.relpath(self.directory, Path(filename).parent))
        except ValueError:  # on another drive, on Windows
            directory = self.directory
        results = self.model_copy(update={'directory': directory})
        return super(AutoPROCResults, results).to_json(filename, **kwargs)

    @classmethod
    def from_json(cls, s: str | Path, /, **kwargs: Any) -> Self:
        """
        Read the results from a JSON file or string, see :meth:`Options.from_json()
        <xtl_core.options.base.Options.from_json>`. The output directory in a file is taken
        as relative to that file.
        """
        results = super().from_json(s, **kwargs)
        if isinstance(s, Path) or not s.lstrip().startswith('{'):
            results.directory = absolute_path(Path(s).parent / results.directory)
        return results


def _relative(file: Path, directory: Path) -> PurePosixPath:
    return PurePosixPath(file.relative_to(directory).as_posix())


def _statistics(shell: ShellStatistics) -> MergingStatistics | None:
    statistics = {name: getattr(shell, key) for name, key in _STATISTICS.items()}
    if all(value is None for value in statistics.values()):
        return None
    return MergingStatistics(**statistics)


def _merged(log: TruncateXmlData) -> dict[str, Any]:
    return {
        'space_group': log.space_group,
        'unit_cell': log.unit_cell,
        'wavelength': log.wavelength,
        'processed': log.processing_time,
        'overall': _statistics(log.statistics.overall),
        'inner': _statistics(log.statistics.inner),
        'outer': _statistics(log.statistics.outer),
    }


def _ellipsoid(log: StaranisoXmlData) -> list[EllipsoidAxis] | None:
    """The axes of the ellipsoid, unless a part of them isn't known."""
    if None in log.resolution_limits or any(None in axis for axis in log.resolution_ellipsoid_axes):
        return None
    axes = zip(log.resolution_ellipsoid_axes, log.resolution_limits)
    return [EllipsoidAxis(direction=direction, d_min=limit) for direction, limit in axes]


def _sweep(sweep_id: str, imginfo: ImgInfoData, correct: CorrectLpData) -> SweepResults:
    refined = correct.refined_params
    # What XDS processed, or else what the headers say
    first, last = correct.input_params.data_range
    if first is None or last is None:
        first, last = imginfo.image_first, imginfo.image_last
    oscillation = correct.input_params.oscillation_angle
    return SweepResults(
        sweep_id=sweep_id,
        collected=imginfo.collection_time,
        exposure_time=imginfo.exposure_time,
        first_image=first,
        last_image=last,
        oscillation_angle=oscillation if oscillation is not None else imginfo.omega_angle_step,
        header=DetectorGeometry(
            distance=imginfo.detector_distance,
            beam_center_x=imginfo.beam_center_x,
            beam_center_y=imginfo.beam_center_y,
        ),
        refined=DetectorGeometry(
            distance=refined.detector_distance,
            beam_center_x=refined.beam_center_x,
            beam_center_y=refined.beam_center_y,
        ),
        unit_cell=refined.unit_cell,
        mosaicity=refined.mosaicity,
        spot_deviation=refined.deviation_spot_position,
        spindle_deviation=refined.deviation_spindle_position,
        isa=correct.isa.value,
    )
