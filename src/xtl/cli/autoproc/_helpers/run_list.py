"""
The CSV file in which ``process`` and ``process_wf`` list their runs, for other commands to read.
"""

import os
from pathlib import Path
import re

from xtl.cli.autoproc._helpers.planning import PlannedRun
from xtl.jobs.results import JobResults
from xtl_core.containers import Table
from xtl_core.utils.paths import absolute_path

CSV_COLUMNS = (
    *('job_dir', 'run_no', 'success', 'outcome', 'disk_space_gb', 'sweep_id', 'autoproc_id', 'group_id', 'label'),
    *('dataset_name', 'dataset_dir', 'first_image', 'nml_file'),
    *('raw_data_dir', 'processed_data_dir', 'output_dir', 'output_subdir'),
    *('mtz_project_name', 'mtz_crystal_name', 'mtz_dataset_name'),
)
"""Columns of the list of runs, which has a line for each sweep."""

RUN_LIST_NAME = 'datasets_output.csv'
"""What the file name of a list of runs ends with, after the command and the time."""


def create_run_list(file: Path) -> Path:
    """
    Create a CSV file for the list of runs, with the names of its columns. Its directory is created if needed.

    :param file: The path of the file. If it exists, the name of the new one gets a number.
    :return: The path of the new file.
    :raises OSError: If the file can't be created.
    """
    file.parent.mkdir(parents=True, exist_ok=True)
    header = Table(headers=list(CSV_COLUMNS)).to_csv(header_char='# ')
    for suffix in ('', *(f'_{i}' for i in range(2, 1000))):
        path = file.with_stem(f'{file.stem}{suffix}')
        try:
            with path.open('x', encoding='utf-8', newline='') as f:
                f.write(str(header))
            return path
        except FileExistsError:
            continue  # another command that started in the same second, e.g. on another computer
    raise FileExistsError(f'Too many lists of runs with the name {file.name} in {file.parent}')


def append_to_run_list(
    file: Path, plan: PlannedRun, result: JobResults, *, outcome: str, disk_space: int | None = None
) -> None:
    """
    Add a line to the list of runs for each sweep of a run.

    :param file: The CSV file, from :func:`create_run_list`.
    :param plan: The run.
    :param result: The results of its job.
    :param outcome: How far autoPROC got: ``complete``, ``isotropic_only`` or ``failed``.
    :param disk_space: The size of its output in bytes, which is that of the whole run on each line.
    :raises OSError: If the file can't be written.
    """
    directory = result.job_directory
    number = re.search(r'_run(\d+)', directory.name) if directory is not None else None
    mtz = plan.config.options.mtz
    rows = []
    for i, (id_, sweep, row) in enumerate(zip(plan.config.sweep_ids, plan.config.sweeps, plan.rows), start=1):
        paths = row.paths
        processed = absolute_path(paths.processed_data_dir or '.')
        output = paths.model_copy(update={'output_subdir': None}).output_directory(plan.config.sweeps[0])
        raw = absolute_path(paths.raw_data_dir) if paths.raw_data_dir is not None else None
        values = {
            'job_dir': directory,
            'run_no': int(number[1]) if number else None,
            'success': outcome != 'failed',
            'outcome': outcome,
            # As on the console, 1 GB is 1024³ bytes
            'disk_space_gb': f'{disk_space / 1024**3:.3f}' if disk_space is not None else None,
            'sweep_id': i,
            'autoproc_id': id_,
            'group_id': row.group_id,
            'label': plan.run.label,
            'dataset_name': sweep.name,
            'dataset_dir': sweep.directory if raw is None else os.path.relpath(sweep.directory, raw),
            'first_image': sweep.first_image_path,
            'nml_file': plan.run.nml_file,
            'raw_data_dir': raw,
            'processed_data_dir': processed,
            'output_dir': os.path.relpath(output, processed),
            'output_subdir': paths.output_subdir,
            'mtz_project_name': mtz.project_name,
            'mtz_crystal_name': mtz.crystal_name,
            'mtz_dataset_name': mtz.dataset_name,
        }
        rows.append(['' if values[name] is None else str(values[name]) for name in CSV_COLUMNS])
    # NB: At once, so that the lines of a run are never cut in two
    with file.open('a', encoding='utf-8', newline='') as f:
        f.write(str(Table(rows).to_csv()))
