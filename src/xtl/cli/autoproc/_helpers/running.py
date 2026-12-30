"""
Start the runs of autoPROC that ``process`` and ``process_wf`` have planned, and report how they ended.
"""

import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
import contextlib
from datetime import timedelta
from pathlib import Path
import textwrap
import time
from typing import TYPE_CHECKING

from xtl.cli.autoproc._helpers.planning import PlannedRun
from xtl.cli.autoproc._helpers.run_list import RUN_LIST_NAME, append_to_run_list, create_run_list
from xtl.diffraction.jobs.gphl.autoproc.results import AutoPROCResults
from xtl.jobs.results import JobResults
from xtl.math import si_units
from xtl.shared.cli import ExitCode
from xtl_core.errors import describe_error
from xtl_core.utils.paths import absolute_path, directory_size, shorten_path
from xtl_core.utils.strings import count_noun

if TYPE_CHECKING:
    import rich.text

    from xtl.tui.console import ConsoleIO

_OUTCOMES = {
    'complete': ('completed', 'green'),
    'isotropic_only': ('completed (isotropic only)', 'yellow'),
    'failed': ('failed', 'red'),
}
"""How the outcomes of :class:`~xtl.diffraction.jobs.gphl.autoproc.results.AutoPROCResults` are shown."""


async def start_runs(
    console: 'ConsoleIO', planned: Sequence[PlannedRun], *, max_jobs: int = 1, csv_dir: Path | None = None
) -> None:
    """
    Run autoPROC, and list the runs in a CSV file as they finish; if all are cancelled, the file is deleted. Runs that
    fail are only reported: the console counts them for the exit code of the command (see
    :func:`~xtl.cli.utilities.console.attach_console`).

    :param console: The console to print to.
    :param planned: The runs, from :func:`~xtl.cli.autoproc._helpers.planning.plan_runs`.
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
        message = f'Error: Failed to create the run list file: {describe_error(e)}'
        console.print_plain(message, style='red', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e

    outcomes: Counter[str] = Counter()
    disk_space = 0
    has_log = False  # of a run that failed
    try:
        async with console.get_pool('async', max_jobs=max_jobs, label='Processing', print_job_errors=False) as pool:
            jobs = pool.submit(planned[0].job_cls, configs=[plan.config for plan in planned])
            by_id = {job.job_id: (number, plan) for number, (job, plan) in enumerate(zip(jobs, planned), start=1)}
            async for result in await pool.launch('stream'):
                number, plan = by_id[result.job_id]
                outcome = _outcome(result)
                outcomes[outcome] += 1
                # Without a directory if that couldn't be created
                has_log = has_log or (outcome == 'failed' and result.job_directory is not None)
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
                    append_to_run_list(csv_file, plan, result, outcome=outcome, disk_space=size)
                except OSError as e:
                    # The other runs go on, and the results are in the directory of the run
                    message = f'Error: Failed to add run {number} to {csv_file}: {describe_error(e)}'
                    console.print_plain(message, style='red', stderr=True)
    finally:
        # Also if it is interrupted
        elapsed = timedelta(seconds=round(time.monotonic() - started))
        console.print(_summarize(outcomes, len(planned), elapsed), soft_wrap=True)
        if disk_space and console.verbose >= 1:
            console.print_plain(f'Disk space used: {_format_size(disk_space)}')
        if has_log and settings.cli.job_logs:
            console.print_plain('The full log of a run is in xtl.log, in its directory', style='dim')
        if outcomes:
            console.print_plain(f'List of runs: {csv_file}')
        else:
            # All were cancelled, so it's empty. If it can't be deleted, that isn't worth an error
            with contextlib.suppress(OSError):
                csv_file.unlink()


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


def _summarize(outcomes: Mapping[str, int], number: int, elapsed: timedelta) -> 'rich.text.Text':
    """
    How many runs ended in which way. In brackets is how many of the completed ones are only isotropic, if any.

    :param outcomes: The number of runs with each outcome.
    :param number: The number of all runs; those without an outcome were cancelled.
    :param elapsed: How long all runs took together.
    """
    from rich.text import Text

    isotropic, failed = outcomes['isotropic_only'], outcomes['failed']
    completed, cancelled = outcomes['complete'] + isotropic, number - sum(outcomes.values())
    text = Text(f'Ran {count_noun(number, "job")} in {elapsed}: ')
    text.append(f'{completed} completed', style='green' if completed else None)
    if isotropic:
        text.append(' (').append(f'{isotropic} isotropic only', style='yellow').append(')')
    if failed:
        text.append(', ').append(f'{failed} failed', style='red')
    if cancelled:
        text.append(', ').append(f'{cancelled} cancelled', style='yellow')
    return text
