"""
A run is found by its record, ``xtl-run.json``, which has what ran, when, and how it ended. So failed and cancelled runs
are in the table too, and those that are ``unfinished``, *i.e.* that still run or were killed. A run that gave only some
of its results is ``partial``. Steps of a run aren't runs of their own.

Each type of job has a table, and can have more than one, *e.g.* of the datasets in each run. The terminal shows the table
of the runs with the most important columns. Files have all tables and columns, with the values as they were recorded:

- **CSV** has one table in each file: with ``-o summary.csv``, that of the runs is in ``summary.csv``, and another in
  ``summary_<table>.csv``. If there are several types of jobs, pick one with ``--job``.
- **JSON** has all tables in one file, also with the titles and units of the columns, and what couldn't be read.
- **HTML** is a page for a browser with all tables, which also works offline. A click on the header of a column sorts by
  it, a second one the other way around, and a third one brings back the original order. Above the tables, runs can be
  filtered by their status, and by words in any column: also with patterns (``run[0-9]``, ``run*_b``), as a whole
  (``"run1"``, but not ``run10``), or those without a word (``!scaling``). Only the most important columns are shown at
  first, and *Columns* above a table has the others. A right click on a header opens a menu: to sort, to show only some
  values or a range of them, *e.g.* the best 10%, to keep the column in view (*Freeze*), or to hide it.

JSON and HTML also have how the runs and the report were started: the commands, their directories, hosts, users and
versions.

To share a report, leave out what others shouldn't see with ``--hide``, in the terminal and in all files:

- ``user``: the names of users, also in paths, commands and messages.
- ``host``: the names of computers, in the same way, and their column.
- ``command``: the commands that started the runs and the report.
- ``cwd``: the directories in which they were started.
- ``paths``: ``cwd``, and all other absolute paths. They become relative to the directory that the runs share, or only
  the name is left.
- ``all``: all of these.

Messages and commands can have anything in them, and only what looks like a name or a path is found. So check the report
before you share it. Warnings about runs that can't be read still have the whole paths in the terminal.

Runs can be moved or copied, but a list of runs has their directories at the time. Use the new directory instead of
the list after moving them.
"""

from pathlib import Path
from typing import NoReturn

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import CLIGroup, ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.errors import describe_error
from xtl_core.system.compatibility.py310 import StrEnum
from xtl_core.utils.paths import path_exists


app = typer.Typer()


class Hideable(StrEnum):
    """
    What can be left out of a report.
    """

    # NB: The same as in `xtl.jobs.provenance.hiding`, which takes long to import
    USER = 'user'
    HOST = 'host'
    COMMAND = 'command'
    CWD = 'cwd'
    PATHS = 'paths'
    ALL = 'all'


@app.command('summarize', short_help='Make tables of recorded runs', no_args_is_help=True)
@examples(
    Example('xtl.autoproc', 'xtl.autoproc process', desc='The runs that a program or a command started last'),
    Example('--latest', desc='The runs of the last command that recorded any'),
    Example(
        'processed/  # all runs in this directory, at any depth',
        'processed/run01 processed/run02',
        'xtl.autoproc_process_20260131-154500_runs.csv',
        desc='Some runs, or a list of them',
    ),
    Example(
        'processed/ -o summary.html  # a page for a browser',
        'processed/ -o summary.csv -o summary.json',
        desc='Save all columns',
    ),
    Example(
        'processed/ -o summary.html --hide all',
        'processed/ -o summary.html --hide user,paths',
        desc='Leave out what others should not see',
    ),
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'No list of runs was found for the given command',
            'There are several types of jobs, but CSV can have only one (pick one with ``--job``)',
            'There is no table for the given ``--job`` and ``--table``',
            'Two tables would be written to the same file',
        ],
        ExitCode.INPUT: [
            'A given path does not exist, or is neither a directory nor a list of runs',
            'No recorded runs were found, or none could be read',
        ],
        ExitCode.OUTPUT: [
            'An output file already exists (use ``--force`` to overwrite it)',
            'An output file could not be written',
        ],
    }
)
@attach_console(verbose=False, highlight=False)
def cli_jobs_summarize(
    words: list[str] | None = typer.Argument(
        None,
        metavar='[PROGRAM [COMMAND] | RUNS...]',
        help='What started the runs, or where they are: run directories, directories that have some, or lists of runs',
    ),
    latest: bool = typer.Option(False, '--latest', help='The runs of the last command that recorded any'),
    detailed: bool = typer.Option(
        False, '--detailed', help='Add columns that are read from the output of the runs again, if the job has some'
    ),
    by_time: bool = typer.Option(
        False, '--by-time/--by-name', help='Sort the runs by when they started, or by their directories'
    ),
    job: str | None = typer.Option(None, '--job', metavar='NAME', help='Only this type of job'),
    table: str | None = typer.Option(None, '--table', metavar='NAME', help='Only this table of the jobs'),
    output: list[Path] | None = typer.Option(
        None,
        '--output',
        '-o',
        dir_okay=False,
        help='Save the tables to a file: .html, .csv or .json. Can be repeated',
        rich_help_panel=CLIGroup.OUTPUT,
    ),
    force: bool = typer.Option(
        False, '--force', '-f', help='Overwrite existing files', rich_help_panel=CLIGroup.OUTPUT
    ),
    hide_: list[str] | None = typer.Option(
        None,
        '--hide',
        metavar='WHAT,...',
        help=f'Leave out sensitive information, e.g. to share the report: {", ".join(Hideable)}',
        rich_help_panel=CLIGroup.OUTPUT,
    ),
    as_json: bool = typer.Option(False, '--json', help='Print as JSON', rich_help_panel=CLIGroup.OUTPUT),
    as_csv: bool = typer.Option(False, '--csv', help='Print as CSV', rich_help_panel=CLIGroup.OUTPUT),
    *,
    console: ConsoleIO,
):
    """
    Make tables of recorded runs: how they ended, how long they took, and their main results.
    """
    from xtl.cli.jobs._helpers.outputs import EXTENSIONS, make_files, print_table, to_csv
    from xtl.jobs.provenance import Report
    from xtl.jobs.provenance.hiding import HIDEABLE, hide
    from xtl.jobs.provenance.runs import RUNS

    words, output = words or [], output or []
    if as_json and as_csv:
        raise typer.BadParameter('Use only one of --json and --csv')
    if latest and words:
        raise typer.BadParameter('--latest needs no program, command or path')
    if not latest and not words:
        raise typer.BadParameter('Which runs? Give what started them or where they are, or use --latest')
    for path in output:
        if path.suffix.lower() not in EXTENSIONS:
            raise typer.BadParameter(f'Not one of {", ".join(EXTENSIONS)}: {path}')
    hidden = _parse_hidden(hide_ or [])

    full = Report.from_runs(_find_runs(words, console), detailed=detailed, by_time=by_time)
    for problem in full.problems:
        console.print_plain(f'Warning: {problem.directory}: {problem.message}', style='warning', stderr=True)
    if not any(t.rows for t in full.tables):
        _fail(console, 'No recorded runs found', ExitCode.INPUT)

    # Names are typed, so upper and lower case don't matter
    jobs, names = {t.job.lower(): t.job for t in full.tables}, {t.name.lower(): t.name for t in full.tables}
    report = full.select(
        job=job and jobs.get(job.lower(), job),
        table=table and names.get(table.lower(), table),
    )
    if not report.tables:
        found = '\n'.join(f'- {t.job}: {t.name}' for t in full.tables)
        _fail(console, f'There is no such table. These are the jobs and their tables:\n{found}', ExitCode.USAGE)
    found_jobs = list(dict.fromkeys(t.job for t in report.tables))
    if len(found_jobs) > 1 and (as_csv or any(path.suffix.lower() == '.csv' for path in output)):
        _fail(console, f'CSV needs one type of job. Pick one with --job: {", ".join(found_jobs)}', ExitCode.USAGE)

    # Before anything is made of it, so that no format can have more than another
    report = hide(report, HIDEABLE if Hideable.ALL in hidden else hidden)
    if output:
        try:
            files = make_files(report, output)
        except ValueError as e:
            _fail(console, str(e), ExitCode.USAGE)
        if (existing := [path for path in files if path_exists(path)]) and not force:
            _fail(
                console,
                f'These files already exist: {", ".join(map(str, existing))}. Use --force to overwrite them',
                ExitCode.OUTPUT,
            )

    # The other tables are only in files, unless one is picked
    shown = [t for t in report.tables if table is not None or t.name == RUNS]
    if as_json:
        console.print_json(data=report.to_dict())
    elif as_csv:
        console.print_plain(to_csv(shown[0]).removesuffix('\n'))
    else:
        if (base := report.get_base()) is not None:
            console.print_plain(f'Runs in {base}\n', style='muted')
        for i, t in enumerate(shown):
            if i:
                console.print()
            if len(found_jobs) > 1:
                console.print_plain(t.job, style='secondary')
            print_table(console, t, base)
        if others := list(dict.fromkeys(t.name for t in report.tables if t not in shown)):
            console.print_plain(f'\nOther tables, for --table: {", ".join(others)}', style='muted')

    if output:
        try:
            for path, text in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                # Line breaks as they are, also on Windows
                path.write_text(text, encoding='utf-8', newline='')
                console.print_plain(f'Saved {path}', stderr=as_json or as_csv)
        except OSError as e:
            _fail(console, f'Could not write the file: {describe_error(e)}', ExitCode.OUTPUT)


def _fail(console: ConsoleIO, message: str, code: ExitCode) -> NoReturn:
    console.print_plain(f'Error: {message}', style='error', stderr=True)
    raise typer.Exit(code)


def _parse_hidden(values: list[str]) -> set[str]:
    """
    What to leave out, from the values of ``--hide``, which can have several each.
    """
    names = {name.strip().lower() for value in values for name in value.split(',')}
    # Also if one is empty, e.g. from a variable of a shell that isn't set: otherwise, nothing would be left out
    if unknown := sorted(names.difference(Hideable)):
        raise typer.BadParameter(
            f'Not one of {", ".join(Hideable)}: {", ".join(name or "(empty)" for name in unknown)}', param_hint='--hide'
        )
    return names


def _find_runs(words: list[str], console: ConsoleIO) -> list[Path]:
    """
    The job directories that were asked for.

    :param words: Paths, or a program and a command. The last command that recorded runs, if empty.
    """
    from xtl.cli.jobs._helpers.inputs import InputError, find_run_lists, find_runs, read_run_list

    try:
        # Only the first one decides, since there may also be a directory with the name of the command
        if words and path_exists(words[0]):
            return find_runs([Path(word) for word in words])
        if lists := find_run_lists(*words):
            # To stderr, since the output may be for another program
            console.print_plain(f'List of runs: {lists[0]}', style='muted', stderr=True)
            return read_run_list(lists[0])
    except InputError as e:
        _fail(console, str(e), ExitCode.INPUT)
    if words:
        _fail(console, f'Neither a path, nor a command that recorded runs: {" ".join(words)}', ExitCode.USAGE)
    _fail(console, 'No command has recorded any runs yet', ExitCode.USAGE)
