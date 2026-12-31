"""
The sweeps of a Global Phasing workflow, from the namelist file (``stratcal_gen.nml``) that
``aP_wf_process`` reads.
"""

from pathlib import Path
from typing import Any

from xtl.diffraction.images.sweeps import ImageSweep
from xtl.shared.dependencies import requires_extra
from xtl_core.options import Option, Options

with requires_extra('extra'):
    import f90nml


class WorkflowSweep(Options):
    """A sweep of a workflow, and the settings of the beamline it was collected with."""

    sweep_id: int = Option(desc='Number of the sweep in the file, from 1')
    images: ImageSweep = Option(desc='The images as the file gives them; not checked to exist')
    exposure: float | None = Option(default=None, desc='Exposure time per image, in seconds')
    scan_axis: int | None = Option(default=None, desc='Number of the goniostat axis that is rotated')
    start_angle: float | None = Option(default=None, desc='Angle of the scan axis at the first image, in degrees')
    oscillation_angle: float | None = Option(default=None, desc='Rotation per image, in degrees')
    kappa_angle: float | None = Option(default=None, desc='Kappa angle of the goniostat, in degrees')
    phi_angle: float | None = Option(default=None, desc='Phi angle of the goniostat, in degrees')
    translations: list[float] | None = Option(default=None, desc='Translations of the centred goniostat, in mm')
    wavelength: float | None = Option(default=None, desc='Wavelength in Angstroms')
    detector_distance: float | None = Option(default=None, desc='Distance of the detector along its normal, in mm')


class ImagesNotInDirectoryError(ValueError):
    """The images of a sweep are not in the directory to replace."""


def _groups(nml: Any, name: str) -> list[Any]:
    """All the groups of a name: ``f90nml`` gives a list only if there are several."""
    groups = nml.get(name, [])
    return groups if isinstance(groups, list) else [groups]


def _read(nml_file: str | Path, replace: tuple[str, str] | None) -> f90nml.Namelist:
    """
    Read a namelist file, with the directory of the images replaced if wanted.

    :raises ImagesNotInDirectoryError: If images are not in the directory to replace.
    :raises ValueError: If the file isn't valid.
    :raises OSError: If the file can't be opened.
    """
    try:
        nml = f90nml.read(nml_file)
    except OSError:
        raise
    except Exception as e:  # f90nml has no error class of its own
        raise ValueError(f'Failed to read the NML file {nml_file}: {e}') from e
    if replace is None:
        return nml

    old, new = map(Path, replace)
    for i, sweep in enumerate(_groups(nml, 'simcal_sweep_list'), start=1):
        if sweep.get('name_template') is None:
            continue  # reported with what else is missing
        template = Path(sweep['name_template'])
        try:
            # Whole names of directories only: `/data/raw` is not in `/data/raw2/x`
            sweep['name_template'] = (new / template.relative_to(old)).as_posix()
        except ValueError:
            raise ImagesNotInDirectoryError(
                f'The images of sweep {i} of {nml_file} are not in {old.as_posix()}: {template.as_posix()}'
            ) from None
    return nml


def write_replaced_nml(nml_file: str | Path, output: str | Path, replace: tuple[str, str]) -> None:
    """
    Write a copy of a namelist file with another directory for the images of all sweeps. The rest
    has the same values, but comments are lost.

    :param nml_file: The path to the namelist file.
    :param output: The path of the copy.
    :param replace: The directory in the paths of the images, and the one to replace it with.
    :raises FileExistsError: If the copy exists already.
    :raises ValueError: If the file isn't valid, or images are not in the directory to replace.
    :raises OSError: If the file can't be opened, or the copy can't be written.
    """
    nml = _read(nml_file, replace)
    nml.uppercase = True  # as autoPROC writes it
    with Path(output).open('x', encoding='utf-8', newline='\n') as f:
        nml.write(f)


def read_workflow_sweeps(nml_file: str | Path, replace: tuple[str, str] | None = None) -> list[WorkflowSweep]:
    """
    Read the sweeps of a workflow. Only their images are required: a setting that the file
    doesn't have is ``None``.

    :param nml_file: The path to the namelist file.
    :param replace: The directory in the paths of the images, and the one to replace it with, *e.g.*
        because they were copied. The file itself doesn't change.
    :raises ImagesNotInDirectoryError: If images are not in the directory to replace.
    :raises ValueError: If the file has no sweeps, their images are missing, or they name settings
        that aren't in the file.
    :raises OSError: If the file can't be opened.
    """
    nml = _read(nml_file, replace)

    def setting(group: Any, key: str, name: str) -> Any:
        """The settings that a group of sweep `i` names under a key; empty if it names none."""
        if group.get(key) is None:
            return {}
        for settings in _groups(nml, name):
            if settings.get('id') == group[key]:
                return settings
        raise ValueError(f'Sweep {i} of {nml_file} needs {key.upper()} {group[key]!r}, which is not in the file')

    sweeps = []
    for i, sweep in enumerate(_groups(nml, 'simcal_sweep_list'), start=1):
        missing = [key for key in ('name_template', 'image_no', 'n_frames') if sweep.get(key) is None]
        if missing:
            raise ValueError(f'Sweep {i} of {nml_file} has no {", ".join(key.upper() for key in missing)}')
        centred = setting(sweep, 'centred_goniostat_setting_id', 'centred_goniostat_setting_list')
        goniostat = setting(centred, 'goniostat_setting_id', 'goniostat_setting_list')
        beam = setting(sweep, 'beam_setting_id', 'simcal_beam_setting_list')
        detector = setting(sweep, 'detector_setting_id', 'detector_setting_list')
        translations = [centred.get(f'trans_{axis}') for axis in (1, 2, 3)]
        template = Path(sweep['name_template'])
        images = ImageSweep(
            directory=template.parent,
            template=template.name.replace('?', '#'),
            first_image=sweep['image_no'],
            last_image=sweep['image_no'] + sweep['n_frames'] - 1,
        )
        sweeps.append(
            WorkflowSweep(
                sweep_id=i,
                images=images,
                exposure=sweep.get('exposure'),
                scan_axis=goniostat.get('scan_axis_no'),
                start_angle=sweep.get('start_deg'),
                oscillation_angle=sweep.get('step_deg'),
                kappa_angle=goniostat.get('kappa_deg'),
                phi_angle=goniostat.get('phi_deg'),
                translations=None if None in translations else translations,
                wavelength=beam.get('lambda'),
                detector_distance=detector.get('det_coord'),
            )
        )
    if not sweeps:
        raise ValueError(f'The NML file has no sweeps: {nml_file}')
    return sweeps
