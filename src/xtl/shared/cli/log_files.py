"""
Reads logs: those of commands, as :class:`~xtl.shared.cli.logging.CommandLog` writes them, and those of jobs
(``xtl.log``).
"""

from collections.abc import Callable, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
import os
from pathlib import Path
import re
from typing import NamedTuple

from xtl.shared.directories import XTL_STATE_DIR
from xtl_core.system.compatibility.py310 import StrEnum


class Outcome(StrEnum):
    """
    How a command or a job ended.
    """

    COMPLETED = 'completed'
    FAILED = 'failed'
    """The command had an exit code other than 0, or the job an error"""

    STOPPED = 'stopped'
    """The user pressed Ctrl+C, the program that read its output has closed the pipe, or the job was cancelled"""

    UNFINISHED = 'unfinished'
    """The log has no end: the command or the job still runs, or was killed"""


class Level(StrEnum):
    """
    How important an :class:`Entry` is, from the least to the most.
    """

    DEBUG = 'debug'
    INFO = 'info'
    WARNING = 'warning'
    ERROR = 'error'
    CRITICAL = 'critical'

    @property
    def rank(self) -> int:
        """Its place among the levels, to compare them."""
        return list(Level).index(self)


@dataclass(frozen=True)
class Entry:
    """
    A part of a log: a message of a job or a library, with its traceback if it has one; a warning, an error or a traceback
    that was printed; or the lines of other text in between.
    """

    first: int
    """Number of its first line, from 1"""

    last: int
    """Number of its last line"""

    level: Level | None = None
    """None for other text"""

    message: str | None = None
    """The text of a message, without its other lines. None for what was printed"""

    name: str = ''
    """The name of the logger of a message, *e.g.* ``AsyncPool#Xa3f9.FitJob|1.2``"""

    date: str = ''
    """The date of a message, as it is written"""

    time: str = ''
    """The time of a message, as it is written"""

    @property
    def is_problem(self) -> bool:
        """Whether it's a warning or an error."""
        return self.level is not None and self.level.rank >= Level.WARNING.rank


class JobLog(NamedTuple):
    """
    Where the log of a job is and how the job ended, as the job wrote it to the log of its command.
    """

    job_id: str
    """The ID of the job. In a pool of another job, that one's ID is before it: ``SweepJob-1>FitJob-2``"""

    path: Path | None = None
    """The path of its log. None if it has none"""

    is_temporary: bool = False
    """Whether the job deletes its log if it succeeds"""

    outcome: Outcome = Outcome.UNFINISHED
    """How the job ended"""

    duration: str | None = None
    """How long the job ran, *e.g.* ``2.9 s``. None if it has no end"""

    @property
    def exists(self) -> bool:
        """Whether the log is there."""
        return self.path is not None and self.path.is_file()


# See `xtl.shared.cli.logging.get_run_name()`
_FILE_NAME = re.compile(r'.+_(\d{8}-\d{6})(?:_(\d+))?\.log')

_STARTED = re.compile(r'# Started: +(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d\d:\d\d)')
_FINISHED = re.compile(r'# Finished: +\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \((.+)\), exit code (-?\d+)')

# A message of a job, in the log of a command (`2026-01-31 15:45:00,123 ERROR    [name] ...`) or in its own
#  (`[2026-01-31 15:45:00] ERROR name: ...`)
_LEVEL = rf'(?P<level>{"|".join(level.name for level in Level)})'
_IN_COMMAND = re.compile(
    rf'(?P<date>\d{{4}}-\d\d-\d\d) (?P<time>\d\d:\d\d:\d\d,\d{{3}}) {_LEVEL} +\[(?P<name>[^]]+)\] ?(?P<message>.*)'
)
_IN_JOB = re.compile(
    rf'\[(?P<date>\d{{4}}-\d\d-\d\d) (?P<time>\d\d:\d\d:\d\d)\] {_LEVEL} (?P<name>.+?):(?: (?P<message>.*)|$)'
)
# What a job says about itself (see `xtl.jobs.jobs`)
_JOB_LOG = re.compile(r'Job log: (?:none|(.+) \((temporary|permanent)\))$')
_JOB_FINISHED = re.compile(r'Job finished: (completed|failed|stopped) \((.+)\)$')
_STEP = re.compile(r'(?:Executing|Skipping) step (\d+)/\d+: (.+)$')
# What commands print. Its color isn't in the log
_PRINTED = re.compile(r'\s*(Warning|Error): ')

KNOWN_PROBLEMS: dict[Level, tuple[str, ...]] = {
    Level.ERROR: (
        # Any command
        'Missing dependencies:',
        'Problems with dependencies:',
        '* needs *, which is not installed.',
        'This only runs on ',
        'Not an interactive terminal: ',
        'An error occurred while executing jobs',
        # `xtl.diffraction`
        'Select a 2\u03b8 angle or Q value to calculate FFT',
        'Select only one parameter to calculate FFT',
        # `xtl.math`
        'Unknown identifier * for radial units.',
        'Please specify either wavelength or energy, not both.',
        'Wavelength required to calculate all units',
        # `xtl.nanobragg`
        'Options file must be JSON or TOML',
        # `xtl.saxs`
        'The job completed unsuccessfully.',
        'The number of background files does not match the number of datasets',
        'Subtraction failed for dataset: ',
    ),
    Level.WARNING: (
        # Any command
        'Ctrl+C received: ',
        'User cancelled the job execution.',
        # `xtl.config`
        'Checks are switched off for jobs ',
        # `xtl.diffraction`
        'Replacing missing values in CCF with ',
        'Skipping zmin normalization: ',
        'Skipping zmax normalization: ',
    ),
}
"""
What lines start with that commands print as errors or warnings, without ``Error:`` or ``Warning:``, by their level;
``*`` is any text. A new message is only needed here if it can't start with one of these two.
"""

_KNOWN = {
    level: re.compile('|'.join('.+?'.join(map(re.escape, text.split('*'))) for text in texts))
    for level, texts in KNOWN_PROBLEMS.items()
}

# Python's, also of a group of exceptions, or that of rich, which is in a box and has no colon
_TRACEBACK = re.compile(r'[\s|+╭┌─-]*(?:Exception Group )?Traceback \(most recent call last\)(:?)')
_BOX_END = re.compile(r'[╰└]|\+-+\+$')
_CHAINED = ('During handling of the above exception', 'The above exception was the direct cause')

_TAIL_SIZE = 8192
"""How much of the end of a log is read for its last lines, in bytes"""


class LogFile:
    """
    A log of a command or a job. The file is read when something of it is asked for, and only once, so what is known
    about a command that still runs doesn't change. For how the command was called and how it ended, only the start and
    the end of the file are read.

    .. code-block:: python

        log = LogFile(path)
        if log.outcome is Outcome.FAILED:
            for problem in log.problems:
                print(*log.lines[problem.first - 1 : problem.last], sep='\\n')
    """

    def __init__(self, path: str | os.PathLike):
        """
        :param path: The path of the log. Everything else raises an :class:`OSError` if it can't be read.
        """
        self.path = Path(path)

    def __repr__(self) -> str:
        return f'{type(self).__name__}({str(self.path)!r})'

    @cached_property
    def _header(self) -> list[str]:
        """
        The first lines: what was typed, after ``$`` (and ``>`` if it has several lines), an empty line, and those that
        start with ``#``. In older logs, all of them start with ``#``.
        """
        header: list[str] = []
        is_typed = False
        with self.path.open(encoding='utf-8', errors='replace') as file:
            for line in file:
                if line.startswith('#'):
                    is_typed = False
                elif not header and line.startswith('$ '):
                    is_typed = True
                elif not (is_typed and line.startswith(('>', '\n'))):
                    break
                header.append(line.rstrip('\n'))
        return header

    @cached_property
    def _started_line(self) -> int | None:
        """Where in the header it says when the command started. What was typed is before it."""
        return next((i for i, line in enumerate(self._header) if _STARTED.match(line)), None)

    @cached_property
    def _footer(self) -> list[str]:
        """The last lines, which say how the command ended. Empty if they aren't there."""
        if not self.is_command:
            return []
        with self.path.open('rb') as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(0, size - _TAIL_SIZE))
            tail = file.read().decode('utf-8', errors='replace').splitlines()
        return tail[_find_footer(tail) :]

    @property
    def is_command(self) -> bool:
        """Whether it's the log of a command."""
        return self._started_line is not None

    @property
    def command(self) -> str | None:
        """What was typed, *e.g.* ``xtl.saxs compare a.dat b.dat``. None for a job."""
        if self._started_line is None:
            return None
        # Without the empty line in between (`#` in older logs)
        return '\n'.join(line[2:] for line in self._header[: self._started_line - 1])

    @property
    def caller(self) -> str | None:
        """
        The program and the command in :attr:`command`, without arguments, *e.g.* ``xtl.saxs compare``. This is from the
        name of the file; if that was changed, it's only the program. None for a job.
        """
        if self.command is None:
            return None
        words = self.command.split()
        if match := _FILE_NAME.fullmatch(self.path.name):
            slug = self.path.name[: match.start(1) - 1]
            for n in range(2, len(words) + 1):
                if '_'.join(words[:n]) == slug:
                    return ' '.join(words[:n])
        return words[0]

    @property
    def started(self) -> datetime | None:
        """When the command started, with its time zone. None for a job."""
        if self._started_line is None:
            return None
        match = _STARTED.match(self._header[self._started_line])
        assert match is not None
        return datetime.strptime(match[1], '%Y-%m-%d %H:%M:%S %z')

    @property
    def exit_code(self) -> int | None:
        """The exit code of the command. None for a job, or if the log has no end."""
        match = _FINISHED.match(self._footer[-1]) if self._footer else None
        return int(match[2]) if match else None

    @property
    def duration(self) -> str | None:
        """How long the command or the job ran, *e.g.* ``2.9 s``. None if the log has no end."""
        if not self.is_command:
            return self._own_job.duration if self._own_job else None
        match = _FINISHED.match(self._footer[-1]) if self._footer else None
        return match[1] if match else None

    @property
    def outcome(self) -> Outcome | None:
        """How the command or the job ended. None if that isn't known, *e.g.* for the log of something else."""
        if not self.is_command:
            return self._own_job.outcome if self._own_job else None
        if self.exit_code is None:
            return Outcome.UNFINISHED
        if self.exit_code == 130 or any(line.startswith('# Stopped:') for line in self._footer):
            return Outcome.STOPPED
        return Outcome.FAILED if self.exit_code else Outcome.COMPLETED

    @cached_property
    def _all_jobs(self) -> list[JobLog]:
        """The jobs that say in this log where their own is, also the one whose log this is."""
        jobs: dict[str, JobLog] = {}
        for entry in self.entries:
            if match := _JOB_LOG.match(entry.message or ''):
                path = Path(match[1]) if match[1] else None
                jobs[entry.name] = JobLog(_get_job_id(entry.name), path, is_temporary=match[2] == 'temporary')
            elif entry.name in jobs and (match := _JOB_FINISHED.match(entry.message or '')):
                jobs[entry.name] = jobs[entry.name]._replace(outcome=Outcome(match[1]), duration=match[2])
        return list(jobs.values())

    @property
    def _own_job(self) -> JobLog | None:
        """The job whose log this is: the first one, since those that it started come later."""
        return self._all_jobs[0] if self._all_jobs and not self.is_command else None

    @property
    def jobs(self) -> list[JobLog]:
        """
        The jobs of the command, in the order they started, with their logs. Jobs that weren't given a log, *e.g.* with
        ``cli.job_logs`` off in ``xtl.toml``, aren't known. For a job, those that it started in a pool.
        """
        return self._all_jobs if self.is_command else self._all_jobs[1:]

    @cached_property
    def steps(self) -> dict[str, str]:
        """
        The names of the steps of jobs, by those of their loggers, *e.g.* ``AsyncPool#Xa3f9.FitJob|1.2`` for the second
        step, which only have numbers.
        """
        steps = {}
        for entry in self.entries:
            if match := _STEP.match(entry.message or ''):
                steps[f'{entry.name}.{match[1]}'] = match[2]
        return steps

    def is_of(self, *words: str) -> bool:
        """
        Whether it's the log of a command, or of one in a group.

        :param words: The program and the command, as they are typed, *e.g.* ``'xtl.saxs', 'compare'``.
        """
        # With a space, since `process` isn't `process_wf`
        return self.command is not None and f'{self.command} '.startswith(' '.join(words) + ' ')

    @cached_property
    def lines(self) -> list[str]:
        """All lines, without their line breaks."""
        # Not `splitlines()`, which also splits at characters that aren't line breaks for an editor
        return self.path.read_text(encoding='utf-8', errors='replace').removesuffix('\n').split('\n')

    @property
    def header_size(self) -> int:
        """How many lines at the start say how the command was called. 0 for a job."""
        return len(self._header) if self.is_command else 0

    @property
    def footer_size(self) -> int:
        """How many lines at the end say how the command ended. 0 for a job, or if the log has no end."""
        return len(self._footer)

    @cached_property
    def entries(self) -> list[Entry]:
        """
        All parts of the log, in their order, without the lines that say how a command was called and how it ended.
        Together they have every line in between.

        Warnings and errors are the messages with these levels, lines that start with ``Warning:`` or ``Error:``,
        tracebacks, and those of :data:`KNOWN_PROBLEMS`, with the list after them if there is one. The log is plain
        text, so what was printed in another way isn't known to be an error.
        """
        lines = self.lines[: len(self.lines) - self.footer_size]
        entries: list[Entry] = []
        i = self.header_size
        while i < len(lines):
            level, parts, end = None, {}, i + 1
            if match := _match_message(lines[i]):
                parts = match.groupdict(default='')
                level = Level[parts.pop('level')]
                is_problem = level.rank >= Level.WARNING.rank
                if is_problem and end < len(lines) and _TRACEBACK.match(lines[end]):
                    end = _find_traceback_end(lines, end)
                elif not self.is_command:
                    # Nothing else writes to the log of a job, so all up to the next message belongs to this one. A
                    #  traceback is an error, whatever the message
                    end = _skip(
                        lines,
                        end,
                        lambda line: not _match_message(line) and (is_problem or not _TRACEBACK.match(line)),
                    )
            elif _TRACEBACK.match(lines[i]):
                level, end = Level.ERROR, _find_traceback_end(lines, i)
            elif level := _get_printed_level(lines[i]):
                if lines[i].endswith(':'):
                    end = _skip(lines, end, lambda line: line.startswith('- '))
            else:
                end = _skip(
                    lines,
                    end,
                    lambda line: not (_match_message(line) or _TRACEBACK.match(line) or _get_printed_level(line)),
                )
            if level is not None:
                # Empty lines after it are other text
                while not lines[end - 1].strip():
                    end -= 1
            entries.append(Entry(i + 1, end, level, **parts))
            i = end
        return entries

    @property
    def problems(self) -> list[Entry]:
        """The warnings and errors, in their order (see :attr:`entries`)."""
        return [entry for entry in self.entries if entry.is_problem]


def find_logs() -> list[LogFile]:
    """
    The logs of all commands in the state directory, the newest first. Only the names of the files are read, so this is
    quick even if there are many.
    """
    found = []
    for directory in XTL_STATE_DIR.contents():
        with contextlib.suppress(OSError):  # not a directory, or not readable
            for path in directory.iterdir():
                if match := _FILE_NAME.fullmatch(path.name):
                    # Those that started in the same second have a number, except the first one
                    found.append((match[1], int(match[2] or 1), path))
    return [LogFile(path) for *_, path in sorted(found, reverse=True)]


def _get_job_id(name: str) -> str:
    """
    The ID of a job from the name of its logger, *e.g.* ``FitJob-1`` from ``ThreadedPool#Xa3f9.FitJob|1``.
    """
    # IDs have no `|`, so it's always from an ID that the pool made
    jobs = re.split(r'(?:^|\.)[^.#]+#[^.]+\.', name)
    return '>'.join(job for job in jobs if job).replace('|', '-')


def _match_message(line: str) -> re.Match[str] | None:
    """The parts of the first line of a message. None if a line isn't one."""
    return _IN_COMMAND.match(line) or _IN_JOB.match(line)


def _get_printed_level(line: str) -> Level | None:
    """The level of a warning or an error that a command printed. None if a line isn't one."""
    if match := _PRINTED.match(line):
        return Level(match[1].lower())
    return next((level for level, known in _KNOWN.items() if known.match(line)), None)


def _find_footer(lines: Sequence[str]) -> int:
    """
    Where the last lines of a command's log start, which say how it ended.

    :param lines: The lines of the log, or the last ones of them.
    :return: The index of the first one, or the number of lines if the log has no end.
    """
    if not lines or not _FINISHED.match(lines[-1]):
        return len(lines)
    start = len(lines) - 1
    while start > 0 and lines[start - 1].startswith('#'):
        start -= 1
    return start


def _skip(lines: Sequence[str], start: int, condition: Callable[[str], object]) -> int:
    """The index of the first line from ``start`` on for which the condition isn't met."""
    while start < len(lines) and condition(lines[start]):
        start += 1
    return start


def _find_traceback_end(lines: Sequence[str], start: int) -> int:
    """
    Where a traceback ends, including those of the errors that led to it.

    :param lines: The lines of the log.
    :param start: The index of its first line.
    :return: The index of the line after it.
    """
    while True:
        match = _TRACEBACK.match(lines[start])
        assert match is not None
        if match[1]:
            indent = _indent(lines[start])
            end = _skip(lines, start + 1, lambda line: _indent(line) > indent or line.lstrip().startswith(('|', '+')))
        else:
            end = min(_skip(lines, start + 1, lambda line: not _BOX_END.match(line)) + 1, len(lines))
        # The error itself, whose message can have several lines
        end = _skip(lines, end, lambda line: line.strip() and not _match_message(line) and not _get_printed_level(line))

        following = _skip(lines, end, lambda line: not line.strip())
        if following == len(lines) or not lines[following].startswith(_CHAINED):
            return end
        start = _skip(lines, following + 1, lambda line: not line.strip())
        if start == len(lines) or not _TRACEBACK.match(lines[start]):
            return following + 1


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())
