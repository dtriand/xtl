"""
From the files that a user gives to ``process`` and ``process_wf`` to the runs of autoPROC to start.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import logging
from pathlib import Path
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
from xtl.diffraction.jobs.sweeps import FindImageSweepJob, FindImageSweepJobConfig
from xtl.jobs.directories import RunDirectory
from xtl.shared.cli import ExitCode
from xtl_core.errors import describe_error
from xtl_core.utils.paths import has_extension, shorten_path
from xtl_core.utils.strings import count_noun

if TYPE_CHECKING:
    import rich.table

    from xtl.tui.console import ConsoleIO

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


def _missing_text(sweep: ImageSweep) -> str:
    """The missing images of a sweep, as far as they fit."""
    if sweep.missing_images is None:
        return '?'
    ranges = sweep.missing_ranges
    if len(ranges) <= _MAX_RANGES:
        return ', '.join(ranges) or '-'
    return f'{", ".join(ranges[:_MAX_RANGES])} and {len(ranges) - _MAX_RANGES} more ({sweep.n_missing} images)'
