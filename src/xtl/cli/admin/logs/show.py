from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from typing import NoReturn

import typer

from xtl.cli.admin.logs._helpers.common import OUTCOME_STYLES, iter_logs
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.shared.cli.log_files import Entry, JobLog, Level, LogFile, Outcome
from xtl.tui.console import ConsoleIO


app = typer.Typer()

STYLES = {Level.WARNING: 'yellow', Level.ERROR: 'red', Level.CRITICAL: 'red'}

CONTEXT = 2
"""How many lines before and after a problem are shown with ``--errors``"""


@app.command(name='show', short_help='Show the log of a command or a job', no_args_is_help=True)
@examples(
    Example(
        '--latest  # the last command',
        '3  # number 3 of xtl.admin logs list',
        'xtl.saxs compare  # the last xtl.saxs compare',
        'path/to/xtl.log',
        desc='Choose a log',
    ),
    Example('--latest --errors', desc='Only the warnings and errors'),
    Example('3 --jobs', '3 --job 2 --errors', desc='Find the logs of its jobs, and see what went wrong in one'),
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
    errors: bool = typer.Option(False, '--errors', help='Only the warnings and errors, with their line numbers'),
    path: bool = typer.Option(False, '--path', help='Only the path of the log'),
    *,
    console: ConsoleIO,
):
    """
    Show the log of a command, with its warnings and errors in color, or that of one of its jobs. If another program
    reads the output, it gets the log as it is.
    """
    which = which or []
    if [jobs, errors, path].count(True) > 1 or jobs and job is not None:
        raise typer.BadParameter('Use only one of --jobs, --errors and --path, and --jobs without --job')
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
            elif errors:
                _print_problems(log, console)
            else:
                _print_log(log, console)
                if console.is_terminal:
                    _print_summary(log, console, None if job is not None else ' '.join(which) or '--latest')
    except OSError as e:
        _fail(console, f'Could not read the log: {e}')


def _fail(console: ConsoleIO, message: str) -> NoReturn:
    console.print_plain(message, style='red', stderr=True)
    raise typer.Exit(code=1)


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
            _fail(console, f'There is no log with number {which[0]}')
        if Path(which[0]).is_file():
            return LogFile(which[0])
    for _, log in iter_logs(which, console.caller.program):
        return log
    _fail(console, f'No log found: {" ".join(which)}' if which else 'No logs found')


def _find_job(log: LogFile, job: str, console: ConsoleIO) -> LogFile:
    """
    The log of a job, from its ID or its number.
    """
    found = next((other for other in log.jobs if other.job_id == job), None)
    if found is None and job.isdecimal() and 0 < int(job) <= len(log.jobs):
        found = log.jobs[int(job) - 1]
    if found is None:
        _fail(console, f'The log has no job {job}: see --jobs')
    if found.path is None:
        _fail(console, f'{found.job_id} had no log')
    if not found.exists:
        reason = 'it was deleted with its temporary directory' if found.is_temporary else 'it is not there anymore'
        _fail(console, f'The log of {found.job_id} is missing, {reason}: {found.path}')
    return LogFile(found.path)


def _describe_log(job: JobLog) -> str:
    """
    Where the log of a job is, or why it isn't there, with rich's markup.
    """
    from rich.markup import escape

    if job.path is None:
        return '[dim]none[/]'
    if job.exists:
        return escape(str(job.path))
    return '[dim]deleted[/]' if job.is_temporary else f'{escape(str(job.path))} [dim](missing)[/]'


def _print_text(console: ConsoleIO, text: str, style: str | None = None) -> None:
    """
    Print lines of a log. What the terminal or the other program can't show, *e.g.* lines of tables, becomes ``?``.
    """
    console.print_plain(text.encode(console.encoding, 'replace').decode(console.encoding), style=style)


def _print_log(log: LogFile, console: ConsoleIO) -> None:
    if not console.is_terminal:
        _print_text(console, '\n'.join(log.lines))
        return
    styles: list[str | None] = [None] * len(log.lines)
    for i in (*range(log.header_size), *range(len(log.lines) - log.footer_size, len(log.lines))):
        styles[i] = 'dim'
    for problem in log.problems:
        styles[problem.first - 1 : problem.last] = [STYLES[problem.level]] * (problem.last - problem.first + 1)
    for style, lines in groupby(zip(styles, log.lines), key=lambda item: item[0]):
        _print_text(console, '\n'.join(line for _, line in lines), style)


def _print_problems(log: LogFile, console: ConsoleIO) -> None:
    """
    Print the warnings and errors with the lines around them, as `grep -n -C` does.
    """
    if not log.problems:
        message = 'No warnings or errors found'
        if log.outcome is Outcome.FAILED:
            message += ', but it failed: see the end of the log'
        console.print_plain(message, stderr=True)
        return
    levels = {line: problem.level for problem in log.problems for line in range(problem.first, problem.last + 1)}
    start, end = log.header_size + 1, len(log.lines) - log.footer_size
    shown = {
        line
        for problem in log.problems
        for line in range(max(start, problem.first - CONTEXT), min(end, problem.last + CONTEXT) + 1)
    }
    previous = None
    for line in sorted(shown):
        if previous is not None and line > previous + 1:
            console.print_plain('--', style='dim')
        level = levels.get(line)
        _print_text(
            console,
            f'{line}{":" if level else "-"}{log.lines[line - 1]}',
            STYLES[level] if level else 'dim',
        )
        previous = line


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
    console.print_plain(f'Log: {log.path.absolute()}', style='dim')
    for level in (Level.ERROR, Level.WARNING):
        # Critical ones count as errors
        is_error = level is Level.ERROR
        if problems := [problem for problem in log.problems if (problem.level is not Level.WARNING) is is_error]:
            count = f'{len(problems)} {level.value}{"s" if len(problems) > 1 else ""}'
            console.print_plain(f'{count} in {_describe_lines(problems)}', style=STYLES[level])
    failed = [i for i, job in enumerate(log.jobs, start=1) if job.outcome is Outcome.FAILED and job.exists]
    if failed and which is not None:
        count = '1 job' if len(failed) == 1 else f'{len(failed)} jobs'
        console.print_plain(
            f'{count} failed. To see why: {console.caller} {which} --job {failed[0]} --errors', style='red'
        )


def _describe_lines(problems: Sequence[Entry], limit: int = 10) -> str:
    """
    Where the first problems are, *e.g.* ``lines 12, 20-35``.
    """
    lines = [f'{p.first}' if p.first == p.last else f'{p.first}-{p.last}' for p in problems[:limit]]
    text = f'line{"s" if len(problems) > 1 or "-" in lines[0] else ""} {", ".join(lines)}'
    return f'{text} and {len(problems) - limit} more' if len(problems) > limit else text
