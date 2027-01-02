"""
Recorded runs, found by their directories, and the summaries of their results.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import os
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any, Literal

from xtl_core.options import Options
from xtl_core.system.compatibility.py310 import Self
from xtl_core.utils.imports import import_object
from xtl_core.utils.paths import absolute_path, path_exists

from .records import RECORD_NAME, RunRecord, read_record

if TYPE_CHECKING:
    from xtl.jobs.config import JobConfig
    from xtl.jobs.jobs import Job

    from .reports import Column

__all__ = ['REPORT_TITLE', 'RUNS', 'SUMMARY_NAME', 'JobRun', 'JobSummary', 'Outcome']

REPORT_TITLE = 'Run report'
"""Title of a report of runs, unless their job has its own."""

RUNS = 'runs'
"""Name of the table that has one row for each run."""

SUMMARY_NAME = 'xtl-summary.json'
"""File name of the summary of a run, in its job directory."""


class JobRun:
    """
    A recorded run of a job: its record, where it is now, and what can be looked up from there. It only reads; the job
    writes the files.

    What isn't available is None, *e.g.* the summary of a job that has none. What is there but can't be read raises a
    :class:`ValueError`.
    """

    def __init__(self, directory: Path | str, record: RunRecord, job: Job | None = None):
        """
        :param directory: The job directory of the run, where it is now.
        :param record: The record of the run. See :meth:`open` to read it from the directory.
        :param job: The job itself, while it runs: :attr:`job_cls` and :attr:`config` are its own.
        """
        if job is not None:
            self.job_cls, self.config = type(job), job.config
        self.directory: Path = absolute_path(directory)
        """The job directory of the run, where it is now; its record has the one where it ran."""
        self.record: RunRecord = record
        """The record of the run."""

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({str(self.directory)!r}, run_id={self.record.run_id!r})'

    @classmethod
    def open(cls, directory: Path | str) -> Self:
        """
        Open the run in a directory.

        :param directory: The job directory of the run.
        :raises FileNotFoundError: If there is no record in it.
        :raises ValueError: If its record can't be read.
        """
        path = absolute_path(directory) / RECORD_NAME
        try:
            record = read_record(path)
        except (ValueError, TypeError) as e:
            raise ValueError(f'Could not read the record {path}: {e}') from e
        return cls(path.parent, record)

    @staticmethod
    def find(*directories: Path | str) -> list[Path]:
        """
        Find the directories that hold a recorded run: those given, and the ones below them. The search doesn't go into
        the runs that it finds, so neither their steps nor the runs that they started in their own directory are
        listed. Directories that can't be read are left out. The records aren't read, see :meth:`open`.

        :param directories: Where to search.
        :return: The job directories of the runs, each once, in the order of the directories and by path.
        :raises NotADirectoryError: If one of `directories` isn't a directory.
        """
        found: dict[Path, None] = {}
        for directory in map(absolute_path, directories):
            if not directory.is_dir():
                raise NotADirectoryError(f'Not a directory: {directory}')
            for path, subdirectories, files in os.walk(directory):
                if RECORD_NAME in files:
                    found[Path(path)] = None
                    subdirectories.clear()
                subdirectories.sort()
        return list(found)

    @cached_property
    def job_cls(self) -> type[Job] | None:
        """
        The class of the job. Only classes of xtl are imported for this; any other is None unless its module is
        imported already, so that no unknown code runs because of what a record says.
        """
        from xtl.jobs.jobs import Job

        path = str((self.record.job or {}).get('job_cls', ''))
        module, _, name = path.rpartition('.')
        if module.split('.')[0] == 'xtl':
            try:
                job_cls = import_object(path)
            except ImportError:
                # E.g. one that was renamed since
                return None
        else:
            job_cls = getattr(sys.modules.get(module), name, None)
        return job_cls if isinstance(job_cls, type) and issubclass(job_cls, Job) else None

    @cached_property
    def config(self) -> JobConfig | None:
        """
        The configuration that the job ran with, and :attr:`directory` as its job directory; other paths in it are as
        they were. None if the class of the job isn't available (``record.job`` has the values), or if the job had no
        configuration.

        :raises ValueError: If the values aren't valid any more.
        """
        values = (self.record.job or {}).get('config')
        if self.job_cls is None or values is None:
            return None
        try:
            return self.job_cls._config_class.from_dict(values | {'job_directory': self.directory})
        except Exception as e:
            # NB: A validator may raise anything, e.g. if the job ran on another system
            raise ValueError(f'Could not read the configuration in {self.directory / RECORD_NAME}: {e}') from e

    @cached_property
    def summary(self) -> JobSummary | None:
        """
        The summary that the job saved. None if it saved none, or if the class of the job isn't available.

        :raises ValueError: If it can't be read.
        """
        summary_cls = self.job_cls._summary if self.job_cls is not None else None
        path = self.directory / SUMMARY_NAME
        if summary_cls is None or not path_exists(path):
            return None
        try:
            return summary_cls.from_json(path)
        except (ValueError, TypeError) as e:
            raise ValueError(f'Could not read the summary {path}: {e}') from e

    @cached_property
    def steps(self) -> dict[str, JobRun]:
        """
        The steps of a stepped job that this run got to, by name, in their order. Those that an earlier run left in the
        same directory aren't included.

        :raises ValueError: If the record of one can't be read.
        """
        # As `SteppedJob` names their directories: <number>_<name>
        matches = [re.fullmatch(r'(\d+)_(.+)', path.name) for path in self.directory.iterdir()]
        steps = {}
        for match in sorted(filter(None, matches), key=lambda m: int(m.group(1))):
            try:
                step = self.open(self.directory / match.group())
            except (FileNotFoundError, NotADirectoryError):
                continue
            if step.record.kind == 'step' and step.record.parent_id == self.record.run_id:
                steps[match.group(2)] = step
        return steps

    def locate(self, path: Path | str) -> Path:
        """
        Where a file of this run is now, if the run was moved.

        :param path: A path from the record, e.g. of an output.
        :return: The path in :attr:`directory`; `path` itself if it wasn't in the job directory.
        """
        path = Path(path)
        # Outputs are recorded without symbolic links, as `record.directory`, but the configuration may have some
        config = (self.record.job or {}).get('config') or {}
        for directory in (self.record.directory, config.get('job_directory')):
            if directory is not None and path.is_relative_to(directory):
                return self.directory / path.relative_to(directory)
        return path


@dataclass(frozen=True)
class Outcome:
    """What came out of a run that did its work, by its results."""

    status: Literal['complete', 'partial', 'failed'] = 'complete'
    """Whether the run gave all results, only some, or none that are of use"""

    text: str = ''
    """What is missing or went wrong, for the user"""


class JobSummary(Options):
    """
    The results of a run that are worth keeping at hand, *e.g.* for a table of runs. A job names its own subclass in
    ``Job._summary``. The subclass defines the values as options, reads them in
    :meth:`from_run`, and tells what they mean for the run with the other methods.
    """

    @classmethod
    def from_run(cls, run: JobRun) -> Self:
        """
        Read the summary from the output of a run.

        While the job runs, this is called before its record is complete, so use only the directory, the configuration
        and the steps of the run, not its status or outputs.

        :param run: The run.
        """
        raise NotImplementedError(f'{cls.__name__} must define from_run()')

    def get_outcome(self) -> Outcome:
        """Whether the run gave what it should have. Complete by default."""
        return Outcome()

    def get_metrics(self) -> dict[str, Any]:
        """Scalars that describe the run, for its record, by flat dotted keys. None by default."""
        return {}

    @classmethod
    def get_title(cls) -> str:
        """
        The title of a :class:`~xtl.jobs.provenance.reports.Report` with only runs of this job. :data:`REPORT_TITLE` by
        default.
        """
        return REPORT_TITLE

    @classmethod
    def get_columns(cls) -> dict[str, list[Column]]:
        """
        The columns that the job adds to a :class:`~xtl.jobs.provenance.reports.Report` of its runs, by the name of the
        table. The table ``runs`` has one row for each run; any others can have several, *e.g.* one for each dataset.

        None by default. A table of runs without columns from here shows the metrics in their records.
        """
        return {}

    @classmethod
    def get_rows(cls, run: JobRun, table: str, *, detailed: bool = False) -> list[dict[str, Any]]:
        """
        The rows of a run in one of its tables. By default, the metrics in its record for the table ``runs``, so that a
        job that only names and formats its metrics doesn't need this.

        What isn't available can be left out, *e.g.* for a run that failed. If this raises an error, the report says so,
        and goes on with the next run.

        :param run: The run.
        :param table: The name of the table, from :meth:`get_columns`.
        :param detailed: Whether the values of detailed columns are needed.
        :return: The values by the names of the columns. At most one row for the table ``runs``.
        """
        return [run.record.metrics] if table == RUNS else []

    def get_versions(self) -> dict[str, str]:
        """The versions of the programs that ran, for the record of the run, by name. None by default."""
        return {}

    def get_files(self) -> dict[str, Path]:
        """The files that the run wrote, for its record: absolute paths by role. None by default."""
        return {}
