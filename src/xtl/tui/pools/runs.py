"""
How the jobs of a live pool ended: a line for each on the console, and a list of the runs in a file.
"""

from __future__ import annotations

import csv
from datetime import timedelta
from pathlib import Path
import textwrap
import time
from typing import TYPE_CHECKING, Callable, Iterable, Literal

from rich.text import Text

from xtl.jobs.directories import DirectoryMode
from xtl.jobs.results import JobStatus
from xtl_core.errors import describe_error
from xtl_core.utils.paths import absolute_path, path_exists, shorten_path
from xtl_core.utils.strings import count_noun

if TYPE_CHECKING:
    from xtl.jobs import Job
    from xtl.jobs.pools import BasePool
    from xtl.jobs.results import JobResults
    from xtl.tui.console import ConsoleIO

__all__ = ['RunList', 'RunReporter']

_STYLES = {'completed': 'success', 'partial': 'warning', 'failed': 'error'}
"""The styles of the outcomes that are reported"""


class RunList:
    """
    The list of the recorded runs of a command: a CSV file with their directories, in the state directory of the
    program. It's made when the first run is added. Everything else about a run is in its record, so if the list can't
    be written, that is only a warning.
    """

    FILE_NAME = 'runs.csv'
    """What the name of the file ends with, after the command and the time"""

    COLUMN = 'job_dir'
    """The only column of the file"""

    def __init__(self, console: ConsoleIO):
        """
        :param console: The console of the command.
        """
        self._console = console
        self.path: Path | None = None
        """The file; None if it has no run yet, or if it can't be written"""
        self._has_failed = False
        self._is_announced = False

    def add(self, directory: Path) -> None:
        """
        Add a run.

        :param directory: Its job directory.
        """
        # A console that no command has made has no place for it
        if self._has_failed or self._console.caller is None:
            return
        try:
            if self.path is None:
                self.path = self._create(self._console.get_state_file(self.FILE_NAME))
            self._write(self.path, 'a', str(absolute_path(directory)))
        except OSError as e:
            self._has_failed = True
            self._console.print_plain(
                f'Warning: Could not write the list of runs: {describe_error(e)}', style='warning', stderr=True
            )

    def announce(self, *, stderr: bool) -> None:
        """
        Print where the file is, if there is one. Only the first time.

        :param stderr: Whether to print to stderr.
        """
        if self.path is not None and not self._is_announced:
            self._is_announced = True
            self._console.print_plain(f'List of runs: {self.path}', stderr=stderr)

    def _create(self, file: Path) -> Path:
        file.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ('', *(f'_{i}' for i in range(2, 1000))):
            path = file.with_stem(f'{file.stem}{suffix}')
            try:
                self._write(path, 'x', self.COLUMN)
                return path
            except FileExistsError:
                continue  # of another command that started in the same second, e.g. on another computer
        raise FileExistsError(f'Too many lists of runs with the name {file.name} in {file.parent}')

    @staticmethod
    def _write(path: Path, mode: Literal['a', 'x'], value: str) -> None:
        with path.open(mode, encoding='utf-8', newline='') as f:
            csv.writer(f).writerow([value])


class RunReporter:
    """
    Follows the jobs of a pool. It adds those that record their runs, and keep their directory, to the list of runs of
    the console, each as it ends. If asked to, it also prints how each job ended, and how many ended in which way.
    """

    def __init__(
        self, console: ConsoleIO, pool: BasePool, *, prints: bool = False, get_prefix: Callable[[], str] = str
    ):
        """
        :param console: The console to print to.
        :param pool: The pool.
        :param prints: Whether to print how the jobs ended.
        :param get_prefix: Gives what a line starts with, *e.g.* the label of the pool if others share its display.
        """
        self._console = console
        self._pool = pool
        self._prints = prints
        self._get_prefix = get_prefix
        self._jobs: dict[str, Job] = {}
        self._numbers: dict[str, int] = {}
        self._reported: set[str] = set()
        self._partial = 0
        self._has_job_log = False
        self._started = time.monotonic()
        pool.add_result_callback(self._report)

    def add(self, jobs: Iterable[Job]) -> None:
        """
        Follow more jobs, which were submitted to the pool. They are numbered in this order.

        :param jobs: The jobs.
        """
        for job in jobs:
            self._jobs[job.job_id] = job
            self._numbers[job.job_id] = len(self._jobs)

    def _report(self, result: JobResults) -> None:
        """Report a job that has ended."""
        job = self._jobs.get(result.job_id)
        if job is None:
            return
        self._reported.add(result.job_id)
        directory = result.job_directory
        if directory is not None and self._is_listed(job):
            self._console.run_list.add(directory)
        if not self._prints:
            return

        outcome, text = self._get_outcome(result)
        self._partial += outcome == 'partial'
        self._has_job_log = self._has_job_log or (outcome == 'failed' and directory is not None)
        line = f'{self._get_prefix()}Run {self._numbers[result.job_id]}: {outcome}'
        if text:
            line += f' ({text})'
        if directory is not None:
            line += f', {shorten_path(directory)}'
        # At once, above the live display
        self._console.print_plain(line, style=_STYLES[outcome])
        if result.error is not None:
            self._console.print_plain(textwrap.indent(f'Error: {describe_error(result.error)}', '  '), style='error')

    @staticmethod
    def _is_listed(job: Job) -> bool:
        """Whether the runs of a job are worth listing: they have a record, which isn't deleted with the directory."""
        return job._provenance and job._directory_mode is DirectoryMode.PERMANENT

    @staticmethod
    def _get_outcome(result: JobResults) -> tuple[str, str]:
        """How a job ended, one of the keys of :data:`_STYLES`, and what was missing, if anything."""
        if not result.success:
            return 'failed', ''
        outcome = result.summary.get_outcome() if result.summary is not None else None
        if outcome is not None and outcome.status == 'partial':
            return 'partial', outcome.text
        return 'completed', ''

    def finish(self) -> None:
        """
        Add the jobs that were stopped to the list, and print how many jobs ended in which way, once the pool has
        exited. Only the jobs of a pool that runs them in this thread are known to have started.
        """
        from xtl import settings

        for job_id, job in self._jobs.items():
            # NB: A job that was still waiting has no error
            if job_id in self._reported or job._error is None or not self._is_listed(job):
                continue
            if job.directory is not None and path_exists(job.directory):
                self._console.run_list.add(job.directory)
        if self._prints and self._jobs:
            self._console.print(self._make_total(), soft_wrap=True)
            if self._has_job_log and settings.cli.job_logs:
                self._console.print_plain('The full log of a run is in xtl.log, in its directory', style='muted')

    def _make_total(self) -> Text:
        """How many jobs ended in which way; those that ended in none were stopped, or never started."""
        counts = self._pool.counts()
        completed, failed = counts[JobStatus.DONE], counts[JobStatus.FAILED]
        cancelled = sum(counts.values()) - completed - failed
        elapsed = timedelta(seconds=round(time.monotonic() - self._started))
        text = Text(f'{self._get_prefix()}Ran {count_noun(len(self._jobs), "job")} in {elapsed}: ')
        text.append(f'{completed} completed', style='success' if completed else '')
        if self._partial:
            text.append(' (').append(f'{self._partial} partial', style='warning').append(')')
        if failed:
            text.append(', ').append(f'{failed} failed', style='error')
        if cancelled:
            text.append(', ').append(f'{cancelled} cancelled', style='warning')
        return text
