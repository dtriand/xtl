"""
The flags that ``process`` and ``process_wf`` share: those for the options of autoPROC, and those for the runs.
"""

from dataclasses import dataclass, replace
import inspect
from pathlib import Path
import re
from typing import Any

import typer

from xtl.cli.utilities.decorators import attach_hook
from xtl.cli.utilities.flags import flag_order, flags_from_options
from xtl.diffraction.jobs.gphl.autoproc.datasets import DEFAULTS, DatasetPaths, read_extra_params
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions
from xtl.shared.cli import CLIGroup

FOLDERS_GROUP = 'Folder structure (to mirror the raw data)'
"""Title of the group of flags that only matter if the results should be in the same folders as the images."""

IMAGE_PATHS_GROUP = 'Update image paths'
"""Title of the group of flags for images that aren't where the NML files say."""


def parse_resolution_range(text: str) -> tuple[float | None, float | None]:
    """
    The low and the high resolution limit from text: ``80-1.2`` in either order, ``80-`` for the low one only, and
    ``1.2`` or ``-1.2`` for the high one only.

    :raises ValueError: If the text is none of these, or a limit is zero.
    """
    number = r'\d+(?:\.\d*)?|\.\d+'
    match = re.fullmatch(rf'(?:(?P<low>{number})?-)?(?P<high>{number})?', text.replace(' ', ''))
    if not match or not any(match.groups()):
        raise ValueError(f'Expected a range such as 80-1.2, 80- or 1.2, not {text!r}')
    low, high = (float(limit) if limit else None for limit in (match['low'], match['high']))
    if 0 in (low, high):
        raise ValueError(f'A resolution limit must be above 0, not {text!r}')
    if low is not None and high is not None and high > low:
        low, high = high, low
    return low, high


@flag_order(
    *('unit_cell', 'space_group', 'resolution', 'resolution_cutoff_criterion', 'anomalous', 'exclude_ice_rings'),
    *('rfree_mtz', 'reference_mtz'),
    'no_residues',
    *('wavelength', 'macros', 'extra'),
)
@attach_hook(flags_from_options(AutoPROCOptions, defaults=DEFAULTS), hook_output='options')
def get_autoproc_options(
    options: dict[str, Any],
    resolution: str = typer.Option(
        None,
        '-r',
        '--resolution',
        metavar='LOW-HIGH',
        rich_help_panel=CLIGroup.MAIN,
        help='Resolution range in Angstroms, or a single limit: 80- for the low and 1.2 for the high one. '
        'A high limit turns the default cutoff off',
    ),
    extra: list[str] = typer.Option(
        None,
        '-x',
        '--extra',
        metavar='PARAMETER=VALUE',
        rich_help_panel=CLIGroup.EXPERT,
        help='Any other parameter of autoPROC; can be given several times',
    ),
) -> dict[str, Any]:
    """
    A hook for :func:`~xtl.cli.utilities.decorators.attach_hook`: the options that were given, by their names without
    nesting, for :func:`~xtl.diffraction.jobs.gphl.autoproc.datasets.group_rows`.
    """
    options = dict(options)
    if resolution is not None:
        try:
            low, high = parse_resolution_range(resolution)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="'-r' / '--resolution'") from e
        limits = {'resolution_low': low, 'resolution_high': high}
        options |= {name: limit for name, limit in limits.items() if limit is not None}
    if extra:
        try:
            options['extra_params'] = read_extra_params(extra)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="'-x' / '--extra'") from e
    return options


@dataclass(frozen=True)
class RunFlags:
    """What the user asks for with the flags of ``process`` and ``process_wf``, which share most of them."""

    dry: bool
    """Only show what would run"""

    options: dict[str, Any]
    """The options of autoPROC that were given, by their names without nesting"""

    paths: DatasetPaths
    """Paths for the datasets that don't have their own"""

    label: str | None
    """Label at the end of the names of the run directories"""

    h5_path: str | None
    """Path of the images within HDF5 master files"""

    csv_dir: Path | None
    """Directory for the list of runs"""

    max_jobs: int
    """How many runs at a time"""

    nml_from: str | None = None
    """Where the images of workflows were, for the datasets that don't have their own"""

    nml_to: str | None = None
    """Where the images of workflows are now, for the datasets that don't have their own"""


# The order of the flags in the help
_EXPERT_FLAGS = ('wavelength', 'macros', 'extra', 'h5_path')
_FIRST_FLAGS = (
    'dry',
    *(
        name
        for name in inspect.signature(get_autoproc_options).parameters
        if name not in _EXPERT_FLAGS and not name.startswith('xds_')
    ),
    *('out_dir', 'label', 'csv_dir', 'raw_dir', 'out_subdir'),
)


@flag_order(*_FIRST_FLAGS, *_EXPERT_FLAGS, 'max_jobs')
@attach_hook(get_autoproc_options, hook_output='options')
def get_run_flags(
    options: dict[str, Any],
    dry: bool = typer.Option(
        False, '--dry', help='Only show the runs and, if wanted, their macro files. Nothing is started or written'
    ),
    h5_path: str = typer.Option(
        None,
        '--h5-path',
        metavar='PATH',
        rich_help_panel=CLIGroup.EXPERT,
        help='Path of the images within HDF5 master files, to count and check them, e.g. /entry/data',
    ),
    out_dir: Path = typer.Option(
        None,
        '-o',
        '--out-dir',
        file_okay=False,
        show_default='cwd',
        rich_help_panel=CLIGroup.OUTPUT,
        help='Directory for the results. Each run gets a new directory in it',
    ),
    label: str = typer.Option(
        None,
        '--label',
        metavar='TEXT',
        rich_help_panel=CLIGroup.OUTPUT,
        help='Text at the end of the names of the run directories, to tell them apart',
    ),
    csv_dir: Path = typer.Option(
        None,
        '--csv-dir',
        file_okay=False,
        show_default="xtl's state directory",
        rich_help_panel=CLIGroup.OUTPUT,
        help='Directory for the CSV file with the list of runs',
    ),
    raw_dir: Path = typer.Option(
        None,
        '-i',
        '--raw-dir',
        exists=True,
        file_okay=False,
        rich_help_panel=FOLDERS_GROUP,
        help='Directory of all raw data. The results get the same folders below --out-dir as the images have in it, '
        'and relative paths of images start here',
    ),
    out_subdir: str = typer.Option(
        None,
        '--out-subdir',
        metavar='PATH',
        rich_help_panel=FOLDERS_GROUP,
        help='Directory for the runs within the output directory of each dataset',
    ),
    max_jobs: int = typer.Option(
        1,
        '-n',
        '--no-jobs',
        min=1,
        rich_help_panel=CLIGroup.PARALLELIZATION,
        help='Number of runs at the same time',
    ),
) -> RunFlags:
    """
    A hook for :func:`~xtl.cli.utilities.decorators.attach_hook`: all flags that the commands share, also those of
    :func:`get_autoproc_options`.
    """
    paths = {'raw_data_dir': raw_dir, 'processed_data_dir': out_dir, 'output_subdir': out_subdir}
    return RunFlags(
        dry=dry,
        options=options,
        paths=DatasetPaths(**{name: str(path) for name, path in paths.items() if path is not None}),
        label=label,
        h5_path=h5_path,
        csv_dir=csv_dir,
        max_jobs=max_jobs,
    )


@flag_order(*_FIRST_FLAGS, 'nml_from', 'nml_to', *_EXPERT_FLAGS, 'max_jobs')
@attach_hook(get_run_flags, hook_output='flags')
def get_workflow_flags(
    flags: RunFlags,
    nml_from: str = typer.Option(
        None,
        '--from',
        metavar='OLD_DIR',
        rich_help_panel=IMAGE_PATHS_GROUP,
        help='Where the images were, as written in the NML file',
    ),
    nml_to: Path = typer.Option(
        None,
        '--to',
        exists=True,
        file_okay=False,
        metavar='NEW_DIR',
        rich_help_panel=IMAGE_PATHS_GROUP,
        help='Where the images are now',
    ),
) -> RunFlags:
    """
    A hook for :func:`~xtl.cli.utilities.decorators.attach_hook`: the flags of :func:`get_run_flags`, and those that
    only ``process_wf`` has. The user can give only one of these, if a CSV file has the other.
    """
    return replace(flags, nml_from=nml_from, nml_to=str(nml_to) if nml_to is not None else None)
