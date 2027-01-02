"""
Tables of recorded runs, for each type of job. How they are shown or written is up to others, which all use the same
:class:`Report`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal

from xtl_core.containers.tables import Table
from xtl_core.errors import describe_error
from xtl_core.system.compatibility.py310 import Self
from xtl_core.utils.paths import absolute_path
from xtl_core.utils.strings import format_duration

from .records import _jsonable, environment
from .runs import REPORT_TITLE, RUNS, JobRun

if TYPE_CHECKING:
    from .runs import JobSummary

__all__ = ['Column', 'Problem', 'Report', 'ReportTable']

REPORT_VERSION = 1
"""Version of the layout of :meth:`Report.to_dict`"""


@dataclass(frozen=True)
class Column:
    """
    A column of a table of runs, defined once for all ways to show it.
    """

    name: str
    """Its name in CSV and JSON files, and in the rows, *e.g.* ``cc_half.outer``"""

    title: str = ''
    """Its header for people, *e.g.* ``CC1/2 (outer)`` (default: its name)"""

    unit: str = ''
    """The unit of the values, *e.g.* ``Å``"""

    format: str | Callable[[Any], str] = ''
    """
    How a value is shown to people: as for :func:`format`, *e.g.* ``.2f``, or a function that gives the text. CSV and
    JSON files have the value itself
    """

    better: Literal['higher', 'lower'] | None = None
    """Which values are better, to color them. None if neither is"""

    is_key: bool = False
    """Whether it's one of the few that are shown in a terminal, and at first in a web page"""

    is_detailed: bool = False
    """Whether it's left out unless all details are asked for, *e.g.* since they have to be read from large files"""

    description: str = ''
    """What the values are, in a few words. A web page shows it when the mouse is over the header"""

    @property
    def header(self) -> str:
        """The title, with the unit if the values are shown without it."""
        title = self.title or self.name
        return f'{title} ({self.unit})' if self.unit and not callable(self.format) else title

    def format_value(self, value: Any) -> str:
        """
        A value as people read it. Empty if there is none. Times are in the time zone of the computer.

        :param value: The value.
        """
        if value is None:
            return ''
        try:
            if callable(self.format):
                return self.format(value)
            if self.format:
                return format(value, self.format)
        except (TypeError, ValueError):
            return str(value)  # e.g. a text among the numbers
        if isinstance(value, datetime):
            return f'{value.astimezone() if value.tzinfo is not None else value:%Y-%m-%d %H:%M:%S}'
        return f'{value:.6g}' if isinstance(value, float) else str(value)


_FIRST = (
    Column('directory', 'Run', is_key=True, description='The directory of the run'),
    Column('status', 'Status', is_key=True, description='How the run ended, or unfinished if it runs or was killed'),
    Column('started', 'Started', is_key=True, description='When the run started'),
    Column('duration', 'Duration', unit='s', format=format_duration, is_key=True, description='How long the run took'),
)
"""The first columns of every table of runs, before those of the job"""

_LAST = (
    Column('message', 'Message', description='Why the run failed, or what is missing'),
    Column('host', 'Host', description='The computer that it ran on'),
    Column('versions', 'Versions', description='The versions of xtl and of the programs that ran'),
)
"""The last columns of every table of runs, after those of the job"""

_ORIGIN = ('command', 'cwd', 'host', 'user')
"""What a report says about the command that made it"""

_ENVIRONMENT = (*_ORIGIN, 'platform', 'python', 'versions')
"""What a report says about how its runs were started"""

_MAX_KEY_METRICS = 6
"""How many metrics are shown in a terminal, for a job that doesn't say which"""


@dataclass(frozen=True)
class Problem:
    """Something that couldn't be read for a report."""

    directory: Path
    """The directory of the run"""

    message: str
    """What is wrong"""


@dataclass
class ReportTable:
    """
    A table of a :class:`Report`.
    """

    job: str
    """The type of the jobs, *i.e.* the name of their class"""

    name: str
    """What the rows are: ``runs``, or another table that the job has"""

    columns: list[Column]
    """The columns"""

    rows: list[dict[str, Any]] = field(default_factory=list)
    """The values by the names of the columns, None if there is none"""

    report_title: str = REPORT_TITLE
    """The title that the job gives to a report of its runs"""

    def to_table(self) -> Table:
        """The values as they are, without formats, and the names of the columns as headers."""
        return Table(
            [[_to_plain(row[column.name]) for column in self.columns] for row in self.rows],
            headers=[column.name for column in self.columns],
            missing_values=[None],
            missing_value_repr='',
        )

    def to_dict(self) -> dict[str, Any]:
        """The table for :mod:`json`."""
        return {
            'job': self.job,
            'name': self.name,
            'columns': [
                {
                    'name': column.name,
                    'title': column.title or column.name,
                    'unit': column.unit,
                    'better': column.better,
                    'is_key': column.is_key,
                    'description': column.description,
                }
                for column in self.columns
            ],
            'rows': [{name: _to_plain(value) for name, value in row.items()} for row in self.rows],
        }


@dataclass
class Report:
    """
    Tables of recorded runs, and what couldn't be read. Each type of job has a table of its runs, and any others that its
    summary defines (see :meth:`JobSummary.get_columns() <xtl.jobs.provenance.runs.JobSummary.get_columns>`).
    """

    tables: list[ReportTable] = field(default_factory=list)
    """The tables, by the type of job. That of the runs is the first of each"""

    problems: list[Problem] = field(default_factory=list)
    """What couldn't be read"""

    created: datetime = field(default_factory=lambda: datetime.now().astimezone())
    """When the report was made"""

    origin: dict[str, Any] = field(default_factory=lambda: _pick(environment(), _ORIGIN))
    """What made the report: the ``command`` with its arguments, its directory ``cwd``, ``host`` and ``user``"""

    environments: dict[Path, dict[str, Any]] = field(default_factory=dict)
    """The same of each run, by its directory, and its ``platform``, ``python`` and ``versions``. See :meth:`get_setup`"""

    hidden: frozenset[str] = frozenset()
    """What was left out on purpose (see :func:`~xtl.jobs.provenance.hiding.hide`)"""

    @classmethod
    def from_runs(cls, directories: Iterable[Path | str], *, detailed: bool = False, by_time: bool = False) -> Self:
        """
        Read recorded runs. What can't be read becomes one of the :attr:`problems`, and leaves cells empty. Steps of
        stepped jobs are left out.

        :param directories: The job directories of the runs, *e.g.* from :meth:`JobRun.find()
            <xtl.jobs.provenance.runs.JobRun.find>`.
        :param detailed: Whether to include the columns that take longer to read.
        :param by_time: Whether to sort the runs by the time they started, instead of by their directories.
        """
        report = cls()
        runs: list[JobRun] = []
        for directory in dict.fromkeys(map(absolute_path, directories)):
            try:
                run = JobRun.open(directory)
            except FileNotFoundError:
                exists = directory.is_dir()
                report._add_problem(directory, 'No record of a run in it' if exists else 'The directory does not exist')
            except (OSError, ValueError) as e:
                report._add_problem(directory, describe_error(e))
            else:
                if run.record.kind == 'run':
                    runs.append(run)
                    report.environments[run.directory] = _describe_environment(run.record.env)

        runs.sort(key=lambda run: _natural(run.directory))
        if by_time:
            runs.sort(key=lambda run: run.record.started)

        jobs: dict[str, list[JobRun]] = {}
        for run in runs:
            jobs.setdefault(str((run.record.job or {}).get('job_cls') or run.record.slug), []).append(run)
        slugs = {path: path.rpartition('.')[2] for path in jobs}
        for path in sorted(jobs, key=lambda path: (slugs[path], path)):
            is_unique = list(slugs.values()).count(slugs[path]) == 1
            report._add_job(slugs[path] if is_unique else path, jobs[path], detailed)
        return report

    def select(self, *, job: str | None = None, table: str | None = None) -> Self:
        """
        The report with only some of its tables, and all of its problems.

        :param job: The type of job.
        :param table: The name of the table.
        """
        tables = [t for t in self.tables if job in (None, t.job) and table in (None, t.name)]
        return replace(self, tables=tables)

    def get_title(self) -> str:
        """
        The title that its jobs give it (see :meth:`JobSummary.get_title()
        <xtl.jobs.provenance.runs.JobSummary.get_title>`), or the default one if they don't agree.
        """
        titles = {table.report_title for table in self.tables}
        return titles.pop() if len(titles) == 1 else REPORT_TITLE

    def get_base(self) -> Path | None:
        """
        The directory that all runs are in, so that their paths can be shown without it. None if they share none, *e.g.*
        on different drives of Windows.
        """
        directories = {str(row['directory'].parent) for table in self.tables for row in table.rows}
        try:
            base = Path(os.path.commonpath(directories))
        except ValueError:
            return None
        # Without the root, a path would look like a relative one
        return base if base != Path(base.anchor) else None

    def get_setup(self) -> dict[str, list[tuple[Any, int]]]:
        """
        How the runs in the tables were started, and where: the different values of each of their :attr:`environments`,
        and how many runs have each, the most frequent first. What no run has is left out, *e.g.* the command of runs
        that were recorded before it was kept.
        """
        environments = self._get_environments()
        counts = {
            name: Counter(env[name] for env in environments if env.get(name) is not None) for name in _ENVIRONMENT
        }
        return {name: count.most_common() for name, count in counts.items() if count}

    def get_commands(self) -> list[tuple[tuple[str, ...] | None, int, dict[str, list[str]]]]:
        """
        The different commands that started the runs in the tables, the most frequent first. Each has its number of runs,
        and where they were started: the different values of ``cwd``, ``user`` and ``host``. The command is None for runs
        that have none, and runs of which nothing is known are left out.
        """
        groups: dict[tuple[str, ...] | None, list[dict[str, Any]]] = {}
        for env in self._get_environments():
            if any(env.get(name) is not None for name in _ORIGIN):
                groups.setdefault(env.get('command'), []).append(env)
        commands = [
            (
                command,
                len(envs),
                {
                    name: list(dict.fromkeys(env[name] for env in envs if env.get(name) is not None))
                    for name in ('cwd', 'user', 'host')
                },
            )
            for command, envs in groups.items()
        ]
        return sorted(commands, key=lambda command: -command[1])

    def _get_environments(self) -> list[dict[str, Any]]:
        """Those of the runs in the tables, in the same order."""
        directories = dict.fromkeys(row['directory'] for table in self.tables for row in table.rows)
        return [self.environments.get(directory, {}) for directory in directories]

    def get_period(self) -> tuple[datetime, datetime] | None:
        """
        When the first of the runs started, and when the last one finished, or started if that was later or isn't known.
        None without runs.
        """
        times = []
        for table in self.tables:
            for row in table.rows if table.name == RUNS else ():
                if (started := row.get('started')) is not None:
                    started = started.astimezone()
                    times += [started, started + timedelta(seconds=row.get('duration') or 0)]
        return (min(times), max(times)) if times else None

    def to_dict(self) -> dict[str, Any]:
        """Everything in the report, for :mod:`json`: values are numbers, text, or None, and times in ISO 8601."""
        from xtl import __version__

        return {
            'report_version': REPORT_VERSION,
            'title': self.get_title(),
            'xtl': str(__version__),
            'created': self.created.isoformat(timespec='seconds'),
            'hidden': sorted(self.hidden),
            'origin': _to_plain(self.origin),
            'period': _to_plain(self.get_period()),
            'setup': {
                name: [{'value': _to_plain(value), 'runs': count} for value, count in values]
                for name, values in self.get_setup().items()
            },
            'tables': [table.to_dict() for table in self.tables],
            'problems': [{'directory': str(p.directory), 'message': p.message} for p in self.problems],
        }

    def to_json(self) -> str:
        """The same as :meth:`to_dict`, as text."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)

    def _add_problem(self, directory: Path, message: str) -> None:
        problem = Problem(directory, message)
        if problem not in self.problems:  # e.g. a broken summary, which each table reads
            self.problems.append(problem)

    def _add_job(self, job: str, runs: list[JobRun], detailed: bool) -> None:
        """Add the tables of one type of job."""
        summary_cls = runs[0].job_cls._summary if runs[0].job_cls is not None else None
        tables = dict(summary_cls.get_columns()) if summary_cls is not None else {}
        title = summary_cls.get_title() if summary_cls is not None else REPORT_TITLE
        own = tables.pop(RUNS, None)

        names = {column.name for column in (*_FIRST, *_LAST)}
        if own:
            if clashes := sorted(names & {column.name for column in own}):
                raise ValueError(f'{summary_cls.__name__} has columns that every table has: {", ".join(clashes)}')
            values = [self._read_run(summary_cls, run, detailed) for run in runs]
        else:
            own, values = _get_metrics(runs, names)
        columns = [*_FIRST, *_select(own, detailed), *_LAST]
        rows = [_make_row(columns, self._describe(run) | value) for run, value in zip(runs, values)]
        self.tables.append(ReportTable(job, RUNS, columns, rows, title))

        for name, own in tables.items():
            # So that each row can be told apart
            columns = [_FIRST[0], *_select(own, detailed)]
            rows = [
                _make_row(columns, value | {'directory': run.directory})
                for run in runs
                for value in self._read_rows(summary_cls, run, name, detailed)
            ]
            self.tables.append(ReportTable(job, name, columns, rows, title))

    def _read_rows(
        self, summary_cls: type[JobSummary], run: JobRun, table: str, detailed: bool
    ) -> list[dict[str, Any]]:
        try:
            return list(summary_cls.get_rows(run, table, detailed=detailed))
        except Exception as e:
            # NB: Anything, since it's the code of each job, and the other runs are still of use
            self._add_problem(run.directory, describe_error(e))
            return []

    def _read_run(self, summary_cls: type[JobSummary], run: JobRun, detailed: bool) -> dict[str, Any]:
        rows = self._read_rows(summary_cls, run, RUNS, detailed)
        if len(rows) > 1:
            self._add_problem(run.directory, f'{summary_cls.__name__} gave {len(rows)} rows for it instead of one')
        return rows[0] if rows else {}

    def _describe(self, run: JobRun) -> dict[str, Any]:
        """The values that every run has."""
        record = run.record
        status = {'running': 'unfinished', 'succeeded': 'completed'}.get(record.status, record.status)
        message = record.error.message if record.error is not None else None
        if status == 'completed' and record.metrics.get('outcome') == 'partial':
            status = 'partial'
            try:
                message = run.summary.get_outcome().text if run.summary is not None else None
            except (OSError, ValueError) as e:
                self._add_problem(run.directory, describe_error(e))
        return {
            'directory': run.directory,
            'status': status,
            'started': record.started,
            'duration': (record.finished - record.started).total_seconds() if record.finished is not None else None,
            'message': message or None,
            'host': record.env.get('host'),
            'versions': _format_versions(record.env),
        }


def _pick(values: dict[str, Any], names: Iterable[str]) -> dict[str, Any]:
    return {name: values.get(name) for name in names}


def _format_versions(env: dict[str, Any]) -> str | None:
    """The versions of xtl and the programs that ran, *e.g.* ``xtl 1.0, xds 20250714``."""
    versions = {'xtl': env.get('xtl')} | (env.get('dependencies') or {})
    return ', '.join(f'{name} {version}' for name, version in versions.items() if version) or None


def _describe_environment(env: dict[str, Any]) -> dict[str, Any]:
    """What a record says about how its run was started, as values that can be counted."""
    values = _pick(env, _ENVIRONMENT) | {'versions': _format_versions(env)}
    return {
        name: tuple(map(str, value)) if isinstance(value, list) else None if value is None else str(value)
        for name, value in values.items()
    }


def _natural(path: Path) -> list[tuple[int, int, str]]:
    """What to sort paths by, so that ``run10`` comes after ``run2``."""
    # A digit may be one that `int` doesn't take, e.g. ², so only those of ASCII
    parts = re.split(r'([0-9]+)', str(path))
    return [(1, int(part), '') if i % 2 else (0, 0, part) for i, part in enumerate(parts)]


def _select(columns: Iterable[Column], detailed: bool) -> list[Column]:
    return [column for column in columns if detailed or not column.is_detailed]


def _make_row(columns: Iterable[Column], values: dict[str, Any]) -> dict[str, Any]:
    """The values of the columns, and nothing else. NaN is no value."""
    row = {column.name: values.get(column.name) for column in columns}
    return {name: None if isinstance(value, float) and math.isnan(value) else value for name, value in row.items()}


def _get_metrics(runs: list[JobRun], taken: set[str]) -> tuple[list[Column], list[dict[str, Any]]]:
    """The metrics in the records, for a job that has no columns of its own."""
    values = [
        # The outcome is in the status
        {f'metrics.{k}' if k in taken else k: v for k, v in run.record.metrics.items() if k != 'outcome'}
        for run in runs
    ]
    names = dict.fromkeys(name for value in values for name in value)
    return [Column(name, is_key=i < _MAX_KEY_METRICS) for i, name in enumerate(names)], values


def _to_plain(value: Any) -> Any:
    """A value that :mod:`json` can write. Infinity is text, since JSON has no number for it."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None if math.isnan(value) else str(value)
    if isinstance(value, datetime):
        return (value.astimezone() if value.tzinfo is not None else value).isoformat(timespec='seconds')
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_plain(v) for v in value]
    return _to_plain(_jsonable(value))
