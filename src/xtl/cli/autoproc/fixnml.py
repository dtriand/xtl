"""
Updates the paths of the images of Global Phasing workflows, *e.g.* after they were copied from the synchrotron. The
paths are in NML (namelist) files, such as ``stratcal_gen.nml``. The original files don't change.

``--from`` is the start of the paths in the NML files, in whole names of directories: ``/data/raw`` doesn't stand for
``/data/raw2``.

- **From NML files**, it writes copies with the new paths, as ``<name>_updated.nml``. All sweeps of all files must be in
  the directory given with ``--from``. This is for running autoPROC without XTL: :cli:`xtl.autoproc process_wf` has the
  same flags ``--from`` and ``--to``, and doesn't need the files to be updated before.
- **From a CSV file** for :cli:`xtl.autoproc process_wf`, it writes a copy as ``<name>_updated.csv``, with the two
  directories in the columns ``nml_from`` and ``nml_to`` of each dataset. No NML files are written. Datasets that have
  both already keep them. Those with images that are not in ``--from`` are left as they are, with a warning: if the
  datasets were in several directories, run the command once for each, on the CSV file from the time before. The other
  columns stay the same, but comments are left out.

The copies are written next to the original files, or to ``--out-dir``. Before that, the images of all sweeps with new
paths are looked for. If there is a problem with any file, nothing is written. Use ``--no-check`` if the images are not
on this computer.
"""

from collections import Counter
from collections.abc import Callable, Iterable
import os
from pathlib import Path

import typer

from xtl.cli.autoproc._helpers.planning import find_runs
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.diffraction.jobs.gphl.autoproc.datasets import AutoPROCRun, DatasetRow, fill_csv, from_nml_files, read_csv
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.errors import describe_error
from xtl_core.system.compatibility import OS_POSIX
from xtl_core.utils.paths import absolute_path, has_extension
from xtl_core.utils.strings import count_noun


app = typer.Typer()


@app.command('fixnml', short_help='Update the image paths in NML files')
@examples(
    Example('stratcal_gen.nml --from /synchrotron/raw --to /home/me/raw', desc='Update the paths in a file'),
    Example(
        'xtal1/stratcal_gen.nml xtal2/stratcal_gen.nml --from /synchrotron/raw --to /home/me/raw',
        desc='Update several files, each next to the original',
    ),
    Example(
        'datasets.csv --from /synchrotron/raw --to /home/me/raw',
        desc='Add the directories to a CSV file for process_wf',
    ),
    Example(
        'stratcal_gen.nml --from /synchrotron/raw --to /cluster/raw --no-check',
        desc='Prepare a file for another computer',
    ),
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'A CSV file was given together with other files',
            'Several copies would have the same path (update the files one by one, each with its own ``--out-dir``)',
            'A copy would replace one of the given files (use another ``--out-dir``)',
        ],
        ExitCode.INPUT: [
            'The CSV file or an NML file was not found, or is not valid',
            'A sweep of an NML file is not in the directory given with ``--from``',
            'No dataset of the CSV file can be updated',
            'Images were not found',
        ],
        ExitCode.OUTPUT: [
            'Some of the copies already exist (use ``--force`` to replace them)',
            'A copy could not be written',
        ],
    }
)
@attach_console()
async def cli_autoproc_fixnml(
    files: list[Path] = typer.Argument(
        ..., metavar='FILE(S)', show_default=False, help='NML files to update, or a single CSV file'
    ),
    nml_from: str = typer.Option(
        ..., '--from', metavar='OLD_DIR', show_default=False, help='Where the images were, as written in the NML file'
    ),
    nml_to: Path = typer.Option(..., '--to', metavar='NEW_DIR', show_default=False, help='Where the images are now'),
    out_dir: Path = typer.Option(
        None,
        '--out-dir',
        '-o',
        file_okay=False,
        show_default='next to each file',
        help='Directory for the updated files',
    ),
    check: bool = typer.Option(True, '--check/--no-check', help='Check that the images of all sweeps exist'),
    force: bool = typer.Option(False, '--force', '-f', help='Replace files that were updated before'),
    *,
    console: ConsoleIO,
):
    """
    Write copies of stratcal_gen.nml files with the new paths of their images. Useful when the images have been
    moved from their original location (e.g. copying to your home cluster). With a CSV file for process_wf, the
    directories are added to a copy of it instead.
    """
    from xtl.diffraction.jobs.gphl.nml import write_replaced_nml

    is_csv = any(has_extension(file, '.csv') for file in files)
    if is_csv and len(files) > 1:
        console.print_plain('Error: A CSV file must be the only input', style='red', stderr=True)
        raise typer.Exit(ExitCode.USAGE)
    extension = '.csv' if is_csv else '.nml'
    outputs = [
        absolute_path(out_dir if out_dir is not None else file.parent) / f'{file.stem}_updated{extension}'
        for file in files
    ]
    # Windows ignores the case of names
    names = Counter(os.path.normcase(output) for output in outputs)
    if clashing := [file for file, output in zip(files, outputs) if names[os.path.normcase(output)] > 1]:
        _fail(console, 'The updated files would have the same path', clashing, ExitCode.USAGE)
    given = {file.resolve() for file in files}
    if replaced := [output for output in outputs if output.resolve() in given]:
        _fail(console, 'These files would be replaced by an updated one', replaced, ExitCode.USAGE)

    kept, skipped = [], []
    if is_csv:
        updated, kept, skipped = _read_csv(console, files[0], nml_from, str(nml_to))
    else:
        rows = from_nml_files(files)
        updated = [AutoPROCRun(rows=[_with_directories(row, nml_from, str(nml_to))]) for row in rows]
    await _check_runs(console, [*updated, *kept], images=check)

    existing = [output for output in outputs if output.exists()]
    if existing and not force:
        _fail(console, 'These files already exist, use --force to replace them', existing, ExitCode.OUTPUT)

    if is_csv:
        if skipped:
            title = f'Warning: Datasets left as they are, since they have images that are not in {nml_from}:'
            console.print_plain('\n  '.join([title, *skipped]), style='yellow', stderr=True)
        values = {run.source: dict(zip(('nml_from', 'nml_to'), run.rows[0].nml_replace)) for run in updated}
        _write(console, outputs[0], lambda output: fill_csv(files[0], values).to_csv(output, header_char='# '))
        console.print_plain(f'Updated {count_noun(len(updated), "dataset")}: {outputs[0]}')
        _print_sweeps(console, updated)
        return
    for run, output in zip(updated, outputs):
        _write(console, output, lambda output: write_replaced_nml(run.nml_file, output, run.rows[0].nml_replace))
        console.print_plain(f'Updated {count_noun(len(run.nml_sweeps), "sweep")}: {output}')
        _print_sweeps(console, [run])


def _with_directories(row: DatasetRow, nml_from: str, nml_to: str) -> DatasetRow:
    """A dataset with the old and the new directory of its images, unless it has its own."""
    given = {'nml_from': nml_from, 'nml_to': nml_to}
    return row.model_copy(update={name: value for name, value in given.items() if getattr(row, name) is None})


def _read_csv(
    console: ConsoleIO, file: Path, nml_from: str, nml_to: str
) -> tuple[list[AutoPROCRun], list[AutoPROCRun], list[str]]:
    """
    The datasets of a CSV file.

    :return: Those to update, with their new directories; those that have both directories already; and why others stay
        as they are, as text for each.
    :raises typer.Exit: If the file isn't valid, or there is nothing to update.
    """
    from xtl.diffraction.jobs.gphl.nml import ImagesNotInDirectoryError

    try:
        rows = read_csv(file, workflow=True).rows
    except (OSError, ValueError) as e:
        console.print_plain(f'Error: {describe_error(e)}', style='red', stderr=True)
        raise typer.Exit(ExitCode.INPUT) from e

    updated, kept, skipped = [], [], []
    for row in rows:
        run = AutoPROCRun(rows=[_with_directories(row, nml_from, nml_to)])
        if row.nml_from is not None and row.nml_to is not None:
            kept.append(run)
            continue
        if row.nml_from is None and row.nml_to is None:
            try:
                _ = run.nml_sweeps
            except ImagesNotInDirectoryError as e:
                skipped.append(f'{row.source}: {e}')
                continue
            except (OSError, ValueError):
                pass  # reported with all other problems
        updated.append(run)
    if not updated:
        reasons = skipped or ['All datasets have `nml_from` and `nml_to` already']
        _fail(console, f'No dataset of {file} can be updated', reasons, ExitCode.INPUT)
    return updated, kept, skipped


async def _check_runs(console: ConsoleIO, runs: list[AutoPROCRun], *, images: bool) -> None:
    """
    Check the NML files of all datasets.

    :param images: Whether to look for their images too.
    :raises typer.Exit: If there are problems, after printing them all.
    """
    if images:
        try:
            for plan in await find_runs(console, runs):
                for warning in plan.warnings:
                    console.print_plain(f'Warning: {warning}', style='yellow', stderr=True)
        except ValueError as e:
            console.print_plain(f'Error: {e}', style='red', stderr=True)
            raise typer.Exit(ExitCode.INPUT) from e
        return
    problems = []
    for run in runs:
        try:
            _ = run.nml_sweeps
        except (OSError, ValueError) as e:
            problems.append(f'{run.source}: {describe_error(e)}')
    if problems:
        _fail(console, 'Some files cannot be updated', problems, ExitCode.INPUT)


def _write(console: ConsoleIO, output: Path, write: Callable[[Path], object]) -> None:
    """
    Write an updated file, in place of an earlier one.

    :param write: Writes the file to the path that it is given.
    :raises typer.Exit: If that fails.
    """
    from xtl import settings

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.unlink(missing_ok=True)
        write(output)
        if OS_POSIX and settings.jobs.permissions.update:
            output.chmod(settings.jobs.permissions.files.decimal)
    except (OSError, ValueError) as e:
        console.print_plain(f'Error: Failed to write {output}: {describe_error(e)}', style='red', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e


def _print_sweeps(console: ConsoleIO, runs: Iterable[AutoPROCRun]) -> None:
    """Print the new paths of the images with ``--verbose``."""
    if not console.verbose:
        return
    for run in runs:
        for sweep in run.nml_sweeps:
            console.print_plain(f'  {(sweep.directory / sweep.template).as_posix()}')


def _fail(console: ConsoleIO, message: str, items: Iterable[object], code: ExitCode) -> None:
    """
    Print an error about several files.

    :raises typer.Exit: Always, with the code.
    """
    console.print_plain('\n'.join([f'Error: {message}:', *(f'  {item}' for item in items)]), style='red', stderr=True)
    raise typer.Exit(code)
