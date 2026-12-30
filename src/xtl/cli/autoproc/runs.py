"""
What ``process`` and ``process_wf`` share: from the files that a user gives to runs of autoPROC.
"""

import asyncio
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
import logging
import os
from pathlib import Path
import re
import textwrap
import time
from typing import TYPE_CHECKING, Any

from xtl.diffraction.images.sweeps import ImageSweep
from xtl.diffraction.jobs.gphl.autoproc.datasets import (
    AutoPROCRun,
    DatasetPaths,
    DatasetRow,
    from_images,
    from_nml_files,
    group_rows,
    read_csv,
)
from xtl.diffraction.jobs.gphl.autoproc.jobs import (
    AutoPROCProcessJob,
    AutoPROCProcessJobConfig,
    AutoPROCProcessWFJob,
    AutoPROCProcessWFJobConfig,
)
from xtl.diffraction.jobs.gphl.autoproc.results import AutoPROCResults
from xtl.diffraction.jobs.sweeps import FindImageSweepJob, FindImageSweepJobConfig
from xtl.jobs.directories import RunDirectory
from xtl.jobs.results import JobResults
from xtl.math import si_units
from xtl.shared.cli import ExitCode
from xtl_core.containers import Table
from xtl_core.errors import describe_error
from xtl_core.utils.paths import absolute_path, directory_size, has_extension, shorten_path
from xtl_core.utils.strings import count_noun

if TYPE_CHECKING:
    import rich.table

    from xtl.tui.console import ConsoleIO

CSV_COLUMNS = (
    *('job_dir', 'run_no', 'success', 'outcome', 'disk_space_gb', 'sweep_id', 'autoproc_id', 'group_id', 'label'),
    *('dataset_name', 'dataset_dir', 'first_image', 'nml_file'),
    *('raw_data_dir', 'processed_data_dir', 'output_dir', 'output_subdir'),
    *('mtz_project_name', 'mtz_crystal_name', 'mtz_dataset_name'),
)
"""Columns of the list of runs, which has a line for each sweep."""

RUN_LIST_NAME = 'datasets_output.csv'
"""What the file name of a list of runs ends with, after the command and the time."""

_OUTCOMES = {
    'complete': ('completed', 'green'),
    'isotropic_only': ('completed (isotropic only)', 'yellow'),
    'failed': ('failed', 'red'),
}
"""How the outcomes of :class:`~xtl.diffraction.jobs.gphl.autoproc.results.AutoPROCResults` are shown."""

_MAX_RANGES = 3
"""How many gaps in the images of a sweep are shown."""


@dataclass
class PlannedRun:
    """A run of autoPROC whose images were found."""

    run: AutoPROCRun
    config: AutoPROCProcessJobConfig | AutoPROCProcessWFJobConfig
    rows: list[DatasetRow]
    """The dataset of each sweep."""
    warnings: list[str] = field(default_factory=list)

    @property
    def job_cls(self) -> type[AutoPROCProcessJob | AutoPROCProcessWFJob]:
        """The job that does the run."""
        return AutoPROCProcessJob if self.run.nml_file is None else AutoPROCProcessWFJob

    @property
    def directory(self) -> str:
        """The directory of the run. Its number is only known once the run starts."""
        directory = self.config.job_directory
        if not isinstance(directory, RunDirectory):
            return str(directory)
        label = f'_{directory.label}' if directory.label else ''
        return str(shorten_path(directory.parent) / f'{self.job_cls._job_prefix}_run<NN>{label}')


class UsageError(ValueError):
    """The arguments of the command are wrong, whatever is in the files."""


def read_inputs(
    files: Iterable[str | Path],
    paths: DatasetPaths,
    *,
    workflow: bool = False,
    label: str | None = None,
    h5_path: str | None = None,
) -> tuple[list[DatasetRow], list[str]]:
    """
    The datasets from what the user gives: a CSV file, or images (for workflows: namelist files).

    :param files: The paths to the files.
    :param paths: Paths for the datasets that don't have their own.
    :param workflow: Whether the datasets are workflows.
    :param label: Label for the run directories of the datasets that don't have their own.
    :param h5_path: Path of the images within HDF5 master files, for the datasets that don't have their own.
    :return: The datasets, and warnings about the CSV file.
    :raises OSError: If the CSV file can't be opened.
    :raises UsageError: If the label isn't valid, or these files can't be given together.
    :raises ValueError: If the files aren't valid. The message has all problems.
    """
    if label is not None:
        try:
            RunDirectory(parent=Path(), label=label)
        except ValueError as e:
            raise UsageError(
                f'A label can only have letters, digits, `.`, `_` and `-`, without a dot at the end, not {label!r}'
            ) from e

    files = list(files)
    warnings = []
    if any(has_extension(file, '.csv') for file in files):
        if len(files) > 1:
            raise UsageError('A CSV file must be the only input')
        datasets = read_csv(files[0], paths, workflow=workflow)
        rows = datasets.rows
        if datasets.unknown_columns:
            names = ', '.join(f'`{name}`' for name in datasets.unknown_columns)
            warnings.append(f'{files[0]} has unknown columns, which are ignored: {names}')
    elif workflow:
        rows = from_nml_files(files, paths)
    elif nml_files := [str(file) for file in files if has_extension(file, '.nml')]:
        raise UsageError(f'Namelist files are for process_wf, not for process: {", ".join(nml_files)}')
    else:
        rows = from_images(files, paths)

    given = {'label': label, 'h5_path': h5_path}
    rows = [row.model_copy(update={k: v for k, v in given.items() if getattr(row, k) is None}) for row in rows]
    return rows, warnings


async def find_runs(runs: Iterable[AutoPROCRun]) -> list[PlannedRun]:
    """
    Find the images of all runs, and work out the configurations of their jobs. Nothing is written.

    :param runs: The runs, from :func:`~xtl.diffraction.jobs.gphl.autoproc.datasets.group_rows`.
    :raises ValueError: If images are missing, or can't be processed. The message has all problems.
    """
    from xtl import settings
    from xtl.jobs.logging import LoggerConfig
    from xtl.jobs.pools import AsyncPool

    problems: list[str] = []
    to_find: list[tuple[AutoPROCRun, list[FindImageSweepJobConfig]]] = []
    for run in runs:
        try:
            to_find.append((run, run.find_configs()))
        except (OSError, ValueError) as e:
            problems.append(f'{run.source}: {describe_error(e)}')

    # NB: The pool is silent. Missing images are in the table, and errors are reported below, all together
    silent = LoggerConfig(level=logging.WARNING, propagate=False, handlers=[])
    configs = [config for _, run_configs in to_find for config in run_configs]
    results = []
    if configs:
        async with AsyncPool(max_jobs=settings.jobs.resources.max_jobs, logger_config=silent) as pool:
            pool.submit(FindImageSweepJob, configs=configs)
            results = await pool.launch('all')

    planned = []
    remaining = iter(results)
    for run, run_configs in to_find:
        # One for each dataset, or for each sweep of a workflow
        rows = run.rows if run.nml_file is None else run.rows * len(run_configs)
        found: list[ImageSweep] = []
        for row, result in zip(rows, remaining):
            if isinstance(result.error, (OSError, ValueError)):
                problems.append(f'{row.source}: {describe_error(result.error)}')
            elif isinstance(result.error, BaseException):
                raise result.error  # a bug, or an optional package that isn't installed
            elif isinstance(result.data, ImageSweep):
                found.append(result.data)
        if len(found) < len(run_configs):
            continue
        sweeps = run.sweeps(found)
        if len(sweeps) < len(found):  # several images of the same sweep: the first dataset stands for all
            keys = [(sweep.directory, sweep.template) for sweep in found]
            rows = [rows[keys.index((sweep.directory, sweep.template))] for sweep in sweeps]
        try:
            planned.append(PlannedRun(run, run.job_config(sweeps), rows, run.missing_images(found)))
        except ValueError as e:
            problems.append(f'{run.source}: {describe_error(e)}')
    if problems:
        raise ValueError('\n'.join(['Some datasets cannot be processed:', *(f'  {problem}' for problem in problems)]))
    return planned


async def plan_runs(
    console: 'ConsoleIO',
    files: Iterable[str | Path],
    paths: DatasetPaths,
    options: Mapping[str, Any],
    *,
    workflow: bool = False,
    merge: bool = False,
    label: str | None = None,
    h5_path: str | None = None,
) -> list[PlannedRun]:
    """
    From what the user gives to the runs to start, which are shown in a table. Nothing is written.

    :param console: The console to print to.
    :param files: A CSV file, or images (for workflows: namelist files).
    :param paths: Paths for the datasets that don't have their own.
    :param options: Options of autoPROC for all runs, by their names without nesting.
    :param workflow: Whether the datasets are workflows.
    :param merge: Process all datasets in a single run.
    :param label: Label for the run directories of the datasets that don't have their own.
    :param h5_path: Path of the images within HDF5 master files, for the datasets that don't have their own.
    :raises typer.Exit: If there are problems, after printing them: with ``ExitCode.USAGE`` if the arguments are wrong,
        and with ``ExitCode.INPUT`` if the files or images are.
    """
    import typer

    try:
        rows, warnings = read_inputs(files, paths, workflow=workflow, label=label, h5_path=h5_path)
        runs = group_rows(rows, options, merge=merge)
        with console.status(f'Looking for the images of {count_noun(len(rows), "dataset")}'):
            planned = await find_runs(runs)
    except (OSError, ValueError) as e:
        console.print_plain(f'Error: {describe_error(e)}', style='red', stderr=True)
        raise typer.Exit(ExitCode.USAGE if isinstance(e, UsageError) else ExitCode.INPUT) from e

    for warning in [*warnings, *(warning for plan in planned for warning in plan.warnings)]:
        console.print_plain(f'Warning: {warning}', style='yellow', stderr=True)
    console.print(runs_table(planned))
    sweeps = [sweep for plan in planned for sweep in plan.config.sweeps]
    console.print_plain(f'{count_noun(len(planned), "run")} with {count_noun(len(sweeps), "sweep")}')
    if any(sweep.n_images is None for sweep in sweeps):
        console.print_plain('The images in HDF5 files (?) are only counted and checked with --h5-path')
    return planned


def runs_table(planned: Iterable[PlannedRun]) -> 'rich.table.Table':
    """A table of the runs, with a line for each sweep."""
    from rich.markup import escape
    import rich.table

    from xtl import settings

    table = rich.table.Table(box=None, pad_edge=False, header_style='bold')
    table.add_column('Run', justify='right')
    table.add_column('Sweeps', overflow='fold')
    table.add_column('Images', justify='right')
    table.add_column('Missing', overflow='fold')
    table.add_column('Output', overflow='fold')
    for number, plan in enumerate(planned, start=1):
        # Stripes for the runs, not for the lines
        style = 'dim' if settings.cli.format.striped_tables and number % 2 == 0 else None
        for i, sweep in enumerate(plan.config.sweeps):
            table.add_row(
                str(number) if i == 0 else '',
                escape(str(shorten_path(sweep.directory) / sweep.template)),
                '?' if sweep.n_images is None else str(sweep.n_images),
                _missing_text(sweep),
                escape(plan.directory) if i == 0 else '',
                style=style,
            )
    return table


def print_macros(console: 'ConsoleIO', planned: Iterable[PlannedRun]) -> None:
    """Print the macro file of each run, as the run would write it."""
    for number, plan in enumerate(planned, start=1):
        console.print()
        console.print_plain(f'Macro file of run {number}, for {plan.config.program}:', style='bold')
        console.print_plain(plan.config.to_macro())


async def start_runs(
    console: 'ConsoleIO', planned: Sequence[PlannedRun], *, max_jobs: int = 1, csv_dir: Path | None = None
) -> None:
    """
    Run autoPROC, and list the runs in a CSV file as they finish. Runs that fail are only reported: the console counts
    them for the exit code of the command (see :func:`~xtl.cli.utilities.console.attach_console`).

    :param console: The console to print to.
    :param planned: The runs, from :func:`plan_runs`.
    :param max_jobs: How many runs at a time.
    :param csv_dir: The directory of the CSV file (default: the ``state_dir`` of the console).
    :raises typer.Exit: With ``ExitCode.OUTPUT`` if the CSV file can't be created. Then nothing runs.
    """
    import typer

    from xtl import settings

    started = time.monotonic()
    try:
        file = console.get_state_file(RUN_LIST_NAME)
        csv_file = create_run_list(file if csv_dir is None else absolute_path(csv_dir) / file.name)
    except OSError as e:
        # Before any run, whose results would be missing in it
        message = f'Error: Failed to create the list of runs: {describe_error(e)}'
        console.print_plain(message, style='red', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e

    by_id = {f'run_{number}': (number, plan) for number, plan in enumerate(planned, start=1)}
    outcomes: Counter[str] = Counter()
    disk_space = 0
    try:
        async with console.get_pool('async', max_jobs=max_jobs, label='Processing', print_job_errors=False) as pool:
            pool.submit(planned[0].job_cls, configs=[plan.config for plan in planned], job_ids=list(by_id))
            async for result in await pool.launch('stream'):
                number, plan = by_id[result.job_id]
                outcome = _outcome(result)
                outcomes[outcome] += 1
                # In a thread, since it may have to go through all files of the run
                size = await asyncio.to_thread(_disk_space, result)
                disk_space += size or 0
                # At once, above the live display
                text, style = _OUTCOMES[outcome]
                line = f'Run {number}: {text}'
                if result.job_directory is not None:
                    line += f', {shorten_path(result.job_directory)}'
                if size is not None:
                    line += f' ({_format_size(size)})'
                console.print_plain(line, style=style)
                if outcome == 'failed' and result.error is not None:
                    console.print_plain(textwrap.indent(f'Error: {describe_error(result.error)}', '  '), style=style)
                try:
                    append_to_run_list(csv_file, plan, result, disk_space=size)
                except OSError as e:
                    # The other runs go on, and the results are in the directory of the run
                    message = f'Error: Failed to add run {number} to {csv_file}: {describe_error(e)}'
                    console.print_plain(message, style='red', stderr=True)
    finally:
        # Also if it is interrupted
        elapsed = timedelta(seconds=round(time.monotonic() - started))
        console.print_plain(
            f'{count_noun(len(planned), "run")} in {elapsed}: {_count_outcomes(outcomes, len(planned))}'
        )
        if disk_space:
            console.print_plain(f'Disk space used: {_format_size(disk_space)}')
        if outcomes['failed'] and settings.cli.job_logs:
            console.print_plain('The full log of a run is in xtl.log, in its directory', style='dim')
        console.print_plain(f'List of runs: {csv_file}')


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


def append_to_run_list(file: Path, plan: PlannedRun, result: JobResults, *, disk_space: int | None = None) -> None:
    """
    Add a line to the list of runs for each sweep of a run.

    :param file: The CSV file, from :func:`create_run_list`.
    :param plan: The run.
    :param result: The results of its job.
    :param disk_space: The size of its output in bytes, which is that of the whole run on each line.
    :raises OSError: If the file can't be written.
    """
    directory = result.job_directory
    number = re.search(r'_run(\d+)', directory.name) if directory is not None else None
    outcome = _outcome(result)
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


def _results(result: JobResults) -> AutoPROCResults | None:
    """The results of autoPROC, which a run that failed may have too."""
    return (result.data or {}).get('results')


def _outcome(result: JobResults) -> str:
    """How far autoPROC got, one of :data:`_OUTCOMES`."""
    results = _results(result)
    return results.outcome if result.success and results is not None else 'failed'


def _disk_space(result: JobResults) -> int | None:
    """
    The size of what a run wrote, in bytes: autoPROC's output, or all files of the run if there is none, e.g. because
    a step failed. None if the run has no directory.
    """
    results = _results(result)
    if results is not None and results.disk_space:
        return results.disk_space
    return directory_size(result.job_directory) if result.job_directory is not None else None


def _format_size(size: int) -> str:
    return si_units(size, suffix='B', base=1024, digits=1)


def _count_outcomes(outcomes: Mapping[str, int], number: int) -> str:
    """
    How many runs ended in which way.

    :param outcomes: The number of runs with each outcome.
    :param number: The number of all runs; those without an outcome were cancelled.
    """
    isotropic, failed = outcomes['isotropic_only'], outcomes['failed']
    text = f'{outcomes["complete"] + isotropic} completed'
    if isotropic:
        text += f' ({isotropic} of which only with isotropic cutoff)'
    text += f', {failed} failed'
    if cancelled := number - sum(outcomes.values()):
        text += f', {cancelled} cancelled'
    return text


def _missing_text(sweep: ImageSweep) -> str:
    """The missing images of a sweep, as far as they fit."""
    if sweep.missing_images is None:
        return '?'
    ranges = sweep.missing_ranges
    if len(ranges) <= _MAX_RANGES:
        return ', '.join(ranges) or '-'
    return f'{", ".join(ranges[:_MAX_RANGES])} and {len(ranges) - _MAX_RANGES} more ({sweep.n_missing} images)'
