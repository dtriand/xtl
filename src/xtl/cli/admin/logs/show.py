"""
In a terminal, the level of each message is in color, and the lines that have warnings and errors are named at the end.
Without the level (``--hide level``), the message itself is in color.

``--path`` is for other programs, *e.g.* to page through the log:

.. shell-command::
   :bash: less "$(xtl.admin logs show 3 --path)"
   :pwsh: Get-Content (xtl.admin logs show 3 --path) | more
   :cmd: for /f "delims=" %p in ('xtl.admin logs show 3 --path') do more "%p"

When jobs run at the same time, their messages are mixed. ``--tree`` sorts them, also together with ``--level``,
``--errors`` or ``--hide``. The names of a job and its steps have the color of the worst message in the job. What the
command printed is at the top:

.. code-block:: text

   xtl.saxs compare a.dat b.dat
   ├── Comparing 2 files
   └── AsyncPool#Xa3f9
       ├── DatcmpJob|1
       │   ├── 15:45:00,123 INFO     Launching job
       │   └── 15:45:02,456 INFO     Job finished: completed (2.3 s)
       └── DatcmpJob|2
           ├── 15:45:00,125 INFO     Launching job
           └── 15:45:01,789 ERROR    Job failed due to an exception: no such file

The jobs of a command have logs of their own, with more detail, which ``--jobs`` and ``--job`` find. The log of a job
with a temporary directory is ``deleted`` once the job succeeds, so only those of failed jobs are left. One that was in
another directory and isn't there anymore is ``missing``.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from rich.text import Text
import typer

from xtl.cli.admin.logs._helpers.common import OUTCOME_STYLES, iter_logs
from xtl.cli.admin.logs._helpers.formatting import LEVEL_STYLES, Part, format_entry, print_lines
from xtl.cli.admin.logs._helpers.tree import make_tree, print_tree
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import ExitCode
from xtl.shared.cli.log_files import Entry, JobLog, Level, LogFile, Outcome
from xtl.tui.console import ConsoleIO


app = typer.Typer()


@app.command(name='show', short_help='Show the log of a command or a job', no_args_is_help=True)
@examples(
    Example(
        '--latest  # the last command',
        '3  # number 3 of xtl.admin logs list',
        'xtl.saxs compare  # the last xtl.saxs compare',
        'path/to/xtl.log',
        desc='Choose a log',
    ),
    Example(
        '--latest --errors', '--latest --level info', desc='Only the warnings and errors, or all but debug messages'
    ),
    Example('3 --hide time,pool', desc='Make the messages shorter'),
    Example('3 --tree', '3 --tree --errors', desc='Sort the messages by pool and job'),
    Example('3 --jobs', '3 --job 2 --errors', desc='Find the logs of its jobs, and see what went wrong in one'),
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'No log was found for the given number or command',
            'The log does not mention the job given with ``--job`` (use ``--jobs`` to list all of them)',
        ],
        ExitCode.INPUT: [
            'The job given with ``--job`` did not write a log, or its log was deleted',
            'The log file could not be read',
        ],
    }
)
@attach_console(verbose=False, highlight=False)
def cli_admin_logs_show(
    which: list[str] | None = typer.Argument(
        None,
        metavar='[NUMBER | PATH | PROGRAM [COMMAND]]',
        help='The number of a log in [b]xtl.admin logs list[/b], its path, or the command that wrote it',
    ),
    latest: bool = typer.Option(False, '--latest', help='The log of the last command'),
    job: str | None = typer.Option(None, '--job', metavar='NUMBER | ID', help='The log of one of its jobs instead'),
    jobs: bool = typer.Option(False, '--jobs', help='Only list its jobs and where their logs are'),
    path: bool = typer.Option(False, '--path', help='Only the path of the log'),
    level: Level | None = typer.Option(
        None,
        '--level',
        case_sensitive=False,
        help='Only messages of this level and above, with their line numbers',
    ),
    errors: bool = typer.Option(False, '--errors', help='Only warnings and errors, the same as --level warning'),
    hide: list[str] | None = typer.Option(
        None,
        '--hide',
        metavar='PART,...',
        help=f'Leave out parts of the messages: {", ".join(Part)}. [b]time[/b] also leaves out the date',
    ),
    tree: bool = typer.Option(False, '--tree', help='Sort the messages by pool, job and step, then by time'),
    *,
    console: ConsoleIO,
):
    """
    Show the log of a command, or that of one of its jobs. If another program reads the output, it gets the log as it is.
    """
    which = which or []
    hidden = _parse_parts(hide or [])
    if errors and level is not None:
        raise typer.BadParameter('Use only one of --level and --errors')
    if errors:
        level = Level.WARNING
    if (path or jobs) and (path and jobs or level is not None or hidden or tree):
        raise typer.BadParameter('--path and --jobs show nothing else, so use them without other flags for the output')
    if jobs and job is not None:
        raise typer.BadParameter('Use only one of --jobs and --job')
    if not which and not latest:
        raise typer.BadParameter('Which log? Give its number, its path or its command, or use --latest')

    log = _find_log(which, console)
    try:
        if job is not None:
            log = _find_job(log, job, console)
        # What is shown is in a log already
        with console.dont_log():
            if path:
                console.print_plain(str(log.path.absolute()))
            elif jobs:
                _print_jobs(log, console)
            elif tree:
                _print_tree(log, console, level, hidden)
            elif level is not None:
                _print_messages(log, console, level, hidden)
            else:
                _print_log(log, console, hidden)
                if console.is_terminal:
                    _print_summary(log, console, None if job is not None else ' '.join(which) or '--latest')
    except OSError as e:
        _fail(console, f'Could not read the log: {e}', ExitCode.INPUT)


def _fail(console: ConsoleIO, message: str, code: ExitCode) -> NoReturn:
    console.print_plain(message, style='error', stderr=True)
    raise typer.Exit(code)


def _parse_parts(values: Sequence[str]) -> set[Part]:
    """
    The parts of messages to leave out, from the values of ``--hide``, which can have several each.
    """
    names = [name.strip().lower() for value in values for name in value.split(',') if name.strip()]
    if unknown := [name for name in names if name not in list(Part)]:
        raise typer.BadParameter(f'Unknown parts: {", ".join(unknown)} (not one of {", ".join(Part)})')
    return {Part(name) for name in names}


def _find_log(which: list[str], console: ConsoleIO) -> LogFile:
    """
    The log that was asked for.
    """
    assert console.caller is not None
    if len(which) == 1:
        if which[0].isdecimal():
            for number, log in iter_logs([], console.caller.program):
                if number == int(which[0]):
                    return log
            _fail(console, f'There is no log with number {which[0]}', ExitCode.USAGE)
        if Path(which[0]).is_file():
            return LogFile(which[0])
    for _, log in iter_logs(which, console.caller.program):
        return log
    _fail(console, f'No log found: {" ".join(which)}' if which else 'No logs found', ExitCode.USAGE)


def _find_job(log: LogFile, job: str, console: ConsoleIO) -> LogFile:
    """
    The log of a job, from its ID or its number.
    """
    found = next((other for other in log.jobs if other.job_id == job), None)
    if found is None and job.isdecimal() and 0 < int(job) <= len(log.jobs):
        found = log.jobs[int(job) - 1]
    if found is None:
        _fail(console, f'The log has no job {job}: see --jobs', ExitCode.USAGE)
    if found.path is None:
        _fail(console, f'{found.job_id} had no log', ExitCode.INPUT)
    if not found.exists:
        reason = 'it was deleted with its temporary directory' if found.is_temporary else 'it is not there anymore'
        _fail(console, f'The log of {found.job_id} is missing, {reason}: {found.path}', ExitCode.INPUT)
    return LogFile(found.path)


def _describe_log(job: JobLog) -> str:
    """
    Where the log of a job is, or why it isn't there, with rich's markup.
    """
    from rich.markup import escape

    if job.path is None:
        return '[muted]none[/]'
    if job.exists:
        return escape(str(job.path))
    return '[muted]deleted[/]' if job.is_temporary else f'{escape(str(job.path))} [muted](missing)[/]'


def _print_log(log: LogFile, console: ConsoleIO, hidden: set[Part]) -> None:
    if not console.is_terminal and not hidden:
        print_lines(console, [Text(line) for line in log.lines])
        return
    lines = [Text(line, 'muted') for line in log.lines[: log.header_size]]
    for entry in log.entries:
        lines += format_entry(entry, log.lines[entry.first - 1 : entry.last], hidden)
    lines += [Text(line, 'muted') for line in log.lines[len(log.lines) - log.footer_size :]]
    print_lines(console, lines)


def _find_messages(log: LogFile, console: ConsoleIO, level: Level) -> list[Entry]:
    """
    The entries of a level and those above it. If there are none, say so.
    """
    entries = [entry for entry in log.entries if entry.level is not None and entry.level.rank >= level.rank]
    if not entries:
        message = (
            'No warnings or errors found'
            if level is Level.WARNING
            else f'No messages of level {level.value} or above found'
        )
        if log.outcome is Outcome.FAILED:
            message += ', but it failed: see the end of the log'
        console.print_plain(message, stderr=True)
    return entries


def _print_messages(log: LogFile, console: ConsoleIO, level: Level, hidden: set[Part]) -> None:
    """
    Print the messages of a level and those above it with their line numbers, as `grep -n` does.
    """
    lines = []
    for entry in _find_messages(log, console, level):
        formatted = format_entry(entry, log.lines[entry.first - 1 : entry.last], hidden)
        lines += [Text.assemble((f'{number}:', 'muted'), line) for number, line in enumerate(formatted, entry.first)]
    if lines:
        print_lines(console, lines)


def _print_tree(log: LogFile, console: ConsoleIO, level: Level | None, hidden: set[Part]) -> None:
    entries = log.entries if level is None else _find_messages(log, console, level)
    if entries or level is None:
        print_tree(console, make_tree(log, entries, console, hidden))


def _print_jobs(log: LogFile, console: ConsoleIO) -> None:
    if not log.jobs:
        console.print_plain('The log names no jobs with logs of their own', stderr=True)
        return

    from rich.markup import escape
    from rich.table import Table

    table = Table(box=None, pad_edge=False)
    table.add_column('#', justify='right', no_wrap=True)
    table.add_column('Job', overflow='fold')
    table.add_column('Outcome', no_wrap=True)
    table.add_column('Duration', no_wrap=True, justify='right')
    table.add_column('Log', overflow='fold')
    for number, job in enumerate(log.jobs, start=1):
        table.add_row(
            str(number),
            escape(job.job_id),
            f'[{OUTCOME_STYLES[job.outcome]}]{job.outcome.value}[/]',
            job.duration or '',
            _describe_log(job),
        )
    console.print_table(table)


def _print_summary(log: LogFile, console: ConsoleIO, which: str | None) -> None:
    """
    Print where the log is, and in which lines its warnings and errors are.

    :param which: What was typed to choose the log, to suggest how to see the logs of failed jobs. None if it's the log
        of a job.
    """
    console.print()
    console.print_plain(f'Log: {log.path.absolute()}', style='muted')
    for level in (Level.ERROR, Level.WARNING):
        # Critical ones count as errors
        is_error = level is Level.ERROR
        if problems := [problem for problem in log.problems if (problem.level is not Level.WARNING) is is_error]:
            count = f'{len(problems)} {level.value}{"s" if len(problems) > 1 else ""}'
            console.print_plain(f'{count} in {_describe_lines(problems)}', style=LEVEL_STYLES[level])
    failed = [i for i, job in enumerate(log.jobs, start=1) if job.outcome is Outcome.FAILED and job.exists]
    if failed and which is not None:
        count = '1 job' if len(failed) == 1 else f'{len(failed)} jobs'
        console.print_plain(
            f'{count} failed. To see why: {console.caller} {which} --job {failed[0]} --errors', style='error'
        )


def _describe_lines(problems: Sequence[Entry], limit: int = 10) -> str:
    """
    Where the first problems are, *e.g.* ``lines 12, 20-35``.
    """
    lines = [f'{p.first}' if p.first == p.last else f'{p.first}-{p.last}' for p in problems[:limit]]
    text = f'line{"s" if len(problems) > 1 or "-" in lines[0] else ""} {", ".join(lines)}'
    return f'{text} and {len(problems) - limit} more' if len(problems) > limit else text
