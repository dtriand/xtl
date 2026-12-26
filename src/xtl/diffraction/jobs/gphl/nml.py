"""
The sweeps of a Global Phasing workflow, from the namelist file (``stratcal_gen.nml``) that
``aP_wf_process`` reads.
"""

from pathlib import Path
import re
from typing import Any

from xtl.shared.dependencies import requires_extra
from xtl_core.options import Option, Options

with requires_extra('extra'):
    import f90nml


class WorkflowSweep(Options):
    """A sweep of a workflow, and the settings of the beamline it was collected with."""

    sweep_id: int = Option(desc='Number of the sweep in the file, from 1')
    image_template: str = Option(desc='Path to the images, with a question mark for each digit of their number')
    first_image: int = Option(desc='Number of the first image')
    last_image: int = Option(desc='Number of the last image')
    exposure: float | None = Option(default=None, desc='Exposure time per image, in seconds')
    scan_axis: int | None = Option(default=None, desc='Number of the goniostat axis that is rotated')
    start_angle: float | None = Option(default=None, desc='Angle of the scan axis at the first image, in degrees')
    oscillation_angle: float | None = Option(default=None, desc='Rotation per image, in degrees')
    kappa_angle: float | None = Option(default=None, desc='Kappa angle of the goniostat, in degrees')
    phi_angle: float | None = Option(default=None, desc='Phi angle of the goniostat, in degrees')
    translations: list[float] | None = Option(default=None, desc='Translations of the centred goniostat, in mm')
    wavelength: float | None = Option(default=None, desc='Wavelength in Angstroms')
    detector_distance: float | None = Option(default=None, desc='Distance of the detector along its normal, in mm')

    @property
    def first_image_path(self) -> Path:
        """The path to the first image."""
        return Path(re.sub(r'\?+', lambda m: str(self.first_image).zfill(len(m[0])), self.image_template))


def _groups(nml: Any, name: str) -> list[Any]:
    """All the groups of a name: ``f90nml`` gives a list only if there are several."""
    groups = nml.get(name, [])
    return groups if isinstance(groups, list) else [groups]


def read_workflow_sweeps(nml_file: str | Path) -> list[WorkflowSweep]:
    """
    Read the sweeps of a workflow. Only their images are required: a setting that the file
    doesn't have is ``None``.

    :param nml_file: The path to the namelist file.
    :raises ValueError: If the file has no sweeps, their images are missing, or they name
        settings that aren't in the file.
    :raises OSError: If the file can't be opened.
    """
    try:
        nml = f90nml.read(nml_file)
    except OSError:
        raise
    except Exception as e:  # f90nml has no error class of its own
        raise ValueError(f'Failed to read the namelist file {nml_file}: {e}') from e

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
        sweeps.append(
            WorkflowSweep(
                sweep_id=i,
                image_template=sweep['name_template'],
                first_image=sweep['image_no'],
                last_image=sweep['image_no'] + sweep['n_frames'] - 1,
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
        raise ValueError(f'The namelist file has no sweeps: {nml_file}')
    return sweeps
