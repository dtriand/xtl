"""
From the files that a user gives to ``process`` and ``process_wf`` to the runs of autoPROC to start.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import sys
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
from xtl_core.utils.paths import absolute_path, has_extension, shorten_path
from xtl_core.utils.strings import count_noun

if TYPE_CHECKING:
    import rich.table
    import rich.text

    from xtl.tui.console import ConsoleIO

_MAX_RANGES = 3
"""How many gaps in the images of a sweep are shown."""

_PATH_STYLES = {'folder': 'cyan', 'sweep': 'green', 'subdir': 'magenta', 'label': 'yellow'}
"""Colors of the parts of a path: the folder of the images or the one named after it, the name of the sweep,
``--out-subdir`` and ``--label``. The rest, *e.g.* ``--raw-dir`` and ``--out-dir``, has none."""

_PATH_TITLES = {'folder': 'dataset folder', 'sweep': 'dataset name', 'subdir': 'output subfolder', 'label': 'label'}
"""What the parts are called below the table of runs."""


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
    merge: bool = False,
    label: str | None = None,
    h5_path: str | None = None,
    nml_from: str | None = None,
    nml_to: str | None = None,
) -> tuple[list[DatasetRow], list[str]]:
    """
    The datasets from what the user gives: a CSV file, or images (for workflows: namelist files).

    :param files: The paths to the files.
    :param paths: Paths for the datasets that don't have their own.
    :param workflow: Whether the datasets are workflows.
    :param merge: Whether all datasets go into a single run, which can't be asked for with a CSV file.
    :param label: Label for the run directories of the datasets that don't have their own.
    :param h5_path: Path of the images within HDF5 master files, for the datasets that don't have their own.
    :param nml_from: Where the images of workflows were, for the datasets that don't have their own.
    :param nml_to: Where the images of workflows are now, for the datasets that don't have their own.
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
        if merge:
            raise UsageError('--merge is only for images: in a CSV file, the column `group_id` says what to merge')
        datasets = read_csv(files[0], paths, workflow=workflow)
        rows = datasets.rows
        if datasets.unknown_columns:
            names = ', '.join(f'`{name}`' for name in datasets.unknown_columns)
            warnings.append(f'{files[0]} has unknown columns, which are ignored: {names}')
    elif workflow:
        if (nml_from is None) != (nml_to is None):
            raise UsageError('--from and --to must be given together')
        rows = from_nml_files(files, paths)
    elif nml_files := [str(file) for file in files if has_extension(file, '.nml')]:
        raise UsageError(f'NML files are for process_wf, not for process: {", ".join(nml_files)}')
    else:
        rows = from_images(files, paths)

    given = {'label': label, 'h5_path': h5_path, 'nml_from': nml_from, 'nml_to': nml_to}
    rows = [row.model_copy(update={k: v for k, v in given.items() if getattr(row, k) is None}) for row in rows]
    problems = []
    for row in rows:
        try:
            _ = row.nml_replace
        except ValueError as e:
            problems.append(f'  {row.source}: {e}')
    if problems:
        raise ValueError('\n'.join([f'{files[0]} is not valid:', *problems]))
    return rows, warnings


async def find_runs(console: 'ConsoleIO', runs: Iterable[AutoPROCRun]) -> list[PlannedRun]:
    """
    Find the images of all runs, and work out the configurations of their jobs. Nothing is written.

    :param console: The console that shows the progress.
    :param runs: The runs, from :func:`~xtl.diffraction.jobs.gphl.autoproc.datasets.group_rows`.
    :raises ValueError: If images are missing, or can't be processed. The message has all problems.
    """
    from xtl import settings

    problems: list[str] = []
    to_find: list[tuple[AutoPROCRun, list[FindImageSweepJobConfig]]] = []
    for run in runs:
        try:
            to_find.append((run, run.find_configs()))
        except (OSError, ValueError) as e:
            problems.append(f'{run.source}: {describe_error(e)}')

    configs = [config for _, run_configs in to_find for config in run_configs]
    results = []
    if configs:
        max_jobs = settings.jobs.resources.max_jobs
        # The errors are reported below, all together
        async with console.get_pool('async', max_jobs=max_jobs, label='Finding images', print_job_errors=False) as pool:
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
    nml_from: str | None = None,
    nml_to: str | None = None,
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
    :param nml_from: Where the images of workflows were, for the datasets that don't have their own.
    :param nml_to: Where the images of workflows are now, for the datasets that don't have their own.
    :raises typer.Exit: If there are problems, after printing them: with ``ExitCode.USAGE`` if the arguments are wrong,
        and with ``ExitCode.INPUT`` if the files or images are.
    """
    import typer

    try:
        rows, warnings = read_inputs(
            files,
            paths,
            workflow=workflow,
            merge=merge,
            label=label,
            h5_path=h5_path,
            nml_from=nml_from,
            nml_to=nml_to,
        )
        runs = group_rows(rows, options, merge=merge)
        planned = await find_runs(console, runs)
    except (OSError, ValueError) as e:
        console.print_plain(f'Error: {describe_error(e)}', style='red', stderr=True)
        raise typer.Exit(ExitCode.USAGE if isinstance(e, UsageError) else ExitCode.INPUT) from e

    for warning in [*warnings, *(warning for plan in planned for warning in plan.warnings)]:
        console.print_plain(f'Warning: {warning}', style='yellow', stderr=True)
    has_colors = console.color_system is not None and not console.no_color
    console.print(runs_table(planned, color_paths=console.verbose >= 1 and has_colors))
    sweeps = [sweep for plan in planned for sweep in plan.config.sweeps]
    console.print_plain(f'Found {count_noun(len(planned), "run")} with {count_noun(len(sweeps), "sweep")}')
    if any(sweep.n_images is None for sweep in sweeps):
        console.print_plain('The images in HDF5 files (?) are only counted and checked with --h5-path')
    return planned


def runs_table(planned: Iterable[PlannedRun], *, color_paths: bool = False) -> 'rich.table.Table':
    """
    A table of the runs, with a line for each sweep.

    :param planned: The runs.
    :param color_paths: Whether the parts of the paths are in color, the same for the images and the output, to see
        where the names of the output come from. What the colors mean is below the table.
    """
    import rich.box
    import rich.table
    import rich.text

    from xtl import settings

    # Only a line below the header
    table = rich.table.Table(box=rich.box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style='bold cyan')
    table.add_column('Run', justify='right')
    table.add_column('Sweeps', overflow='fold')
    table.add_column('Images', justify='right')
    table.add_column('Missing', overflow='fold')
    table.add_column('Output', overflow='fold')
    used = set()
    for number, plan in enumerate(planned, start=1):
        # Stripes for the runs, not for the lines
        style = 'dim' if settings.cli.format.striped_tables and number % 2 == 0 else None
        for i, (sweep, row) in enumerate(zip(plan.config.sweeps, plan.rows)):
            paths = [_color_images(sweep, row.paths), _color_output(plan) if i == 0 else rich.text.Text()]
            used.update(span.style for path in paths for span in path.spans)
            images, output = paths if color_paths else (rich.text.Text(path.plain) for path in paths)
            table.add_row(
                str(number) if i == 0 else '',
                images,
                '?' if sweep.n_images is None else str(sweep.n_images),
                _missing_text(sweep),
                output,
                style=style,
            )
    if color_paths:
        # Only the colors that are in the table
        names = [name for name, color in _PATH_STYLES.items() if color in used]
        key = rich.text.Text(', ').join(rich.text.Text(_PATH_TITLES[name], style=_PATH_STYLES[name]) for name in names)
        table.caption = rich.text.Text('Colors: ', style='italic').append_text(key)
    return table


def _color_images(sweep: ImageSweep, paths: DatasetPaths) -> 'rich.text.Text':
    """The path of the images of a sweep, with the parts of :data:`_PATH_STYLES` in color."""
    raw = absolute_path(paths.raw_data_dir) if paths.raw_data_dir is not None else sweep.directory.parent
    parts = {'folder': sweep.directory, 'sweep': sweep.directory / sweep.name}
    return _color_path(sweep.directory / sweep.template, raw, parts)


def _color_output(plan: PlannedRun) -> 'rich.text.Text':
    """The directory of a run, with the parts of :data:`_PATH_STYLES` in color."""
    import rich.text

    directory = plan.config.job_directory
    if not isinstance(directory, RunDirectory):
        return rich.text.Text(plan.directory)
    paths = plan.rows[0].paths
    output = paths.model_copy(update={'output_subdir': None}).output_directory(plan.config.sweeps[0])
    if paths.output_dir is None and paths.raw_data_dir is None:  # named after the images
        parts = {'folder': output.parent, 'sweep': output}
    else:
        parts = {'folder': output}
    path = directory.parent / Path(plan.directory).name
    text = _color_path(path, absolute_path(paths.processed_data_dir or '.'), {**parts, 'subdir': directory.parent})
    if directory.label:
        text.stylize(_PATH_STYLES['label'], len(text) - len(directory.label))
    return text


def _color_path(path: Path, root: Path, parts: Mapping[str, Path]) -> 'rich.text.Text':
    """
    A path for messages, as from :func:`~xtl_core.utils.paths.shorten_path`, with its parts in color.

    :param path: The absolute path.
    :param root: The directory that the first part starts in.
    :param parts: Where each part ends, as a path from the root of the disk, by its name in :data:`_PATH_STYLES`.
    """
    import rich.text

    text = rich.text.Text(str(shorten_path(path)))
    hidden = len(str(path)) - len(text)
    start = len(str(root))
    for name, end in parts.items():
        stop = len(str(end))
        if stop > max(start, hidden):
            text.stylize(_PATH_STYLES[name], max(start - hidden, 0), stop - hidden)
            start = stop
    return text


def print_macros(console: 'ConsoleIO', planned: Iterable[PlannedRun]) -> None:
    """
    Ask whether to print the macro file of each run, and print them as the runs would write them. With ``--yes`` they
    are printed without asking. If nobody can answer, *e.g.* because the output goes to a file, they aren't printed.

    :param console: The console to print to.
    :param planned: The runs, from :func:`plan_runs`.
    """
    import rich.text

    planned = list(planned)
    if not console.assume_yes:
        if not (sys.stdin.isatty() and console.is_terminal):
            console.print_plain('Use --yes to also print the macro files')
            return
        if not console.confirm(f'Print the {"macro file" if len(planned) == 1 else "macro files"}?', default=False):
            return
    for number, plan in enumerate(planned, start=1):
        console.print()
        name = plan.config.sweeps[0].name
        console.rule(rich.text.Text.assemble((f'Run {number}', 'bold cyan'), (f': {name}', 'cyan')), style='cyan')
        # As it is: a long line isn't folded, so that it can be copied
        console.print(_highlight_macro(plan.config.to_macro().rstrip('\n')), soft_wrap=True)


def _highlight_macro(macro: str) -> 'rich.text.Text':
    """A macro file in color: the titles of its sections, the comments, and the names of the parameters."""
    import rich.text

    text = rich.text.Text(macro)
    text.highlight_regex(r'(?m)^###.*$', 'bold magenta')
    text.highlight_regex(r'(?m)^#(?!##).*$', 'dim')
    text.highlight_regex(r'(?m)^[^#\s=]+(?==)', 'cyan')
    return text


def _missing_text(sweep: ImageSweep) -> str:
    """The missing images of a sweep, as far as they fit."""
    if sweep.missing_images is None:
        return '?'
    ranges = sweep.missing_ranges
    if len(ranges) <= _MAX_RANGES:
        return ', '.join(ranges) or '-'
    return f'{", ".join(ranges[:_MAX_RANGES])} and {len(ranges) - _MAX_RANGES} more ({sweep.n_missing} images)'
