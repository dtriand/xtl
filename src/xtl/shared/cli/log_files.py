"""
Reads logs: those of commands, as :class:`~xtl.shared.cli.logging.CommandLog` writes them, and those of jobs
(``xtl.log``).
"""

from collections.abc import Callable, Sequence
from datetime import datetime
from functools import cached_property
import os
from pathlib import Path
import re
from typing import NamedTuple

from xtl_core.system.compatibility.py310 import StrEnum


class Outcome(StrEnum):
    """
    How a command ended.
    """

    COMPLETED = 'completed'
    FAILED = 'failed'
    """It had an exit code other than 0"""

    STOPPED = 'stopped'
    """The user pressed Ctrl+C, or the program that read its output has closed the pipe"""

    UNFINISHED = 'unfinished'
    """The log has no end: the command still runs, or was killed"""


class Level(StrEnum):
    """
    How bad a :class:`Problem` is.
    """

    WARNING = 'warning'
    ERROR = 'error'


class Problem(NamedTuple):
    """
    A warning or an error in a log, with its traceback if it has one.
    """

    level: Level

    first: int
    """Number of its first line, from 1"""

    last: int
    """Number of its last line"""


_STARTED = re.compile(r'# Started: +(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d\d:\d\d)')
_FINISHED = re.compile(r'# Finished: +\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \((.+)\), exit code (-?\d+)')

# A message of a job, in the log of a command (`2026-01-31 15:45:00,123 ERROR    [name] ...`) or in its own
#  (`[2026-01-31 15:45:00] ERROR name: ...`)
_RECORD = re.compile(r'\[?\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d{3}|\]) ([A-Z]+) ')
_LEVELS = {'WARNING': Level.WARNING, 'ERROR': Level.ERROR, 'CRITICAL': Level.ERROR}
# What commands print. Its color isn't in the log
_PRINTED = re.compile(r'\s*(Warning|Error): ')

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
        """The first lines, up to the one that doesn't start with ``#``."""
        header = []
        with self.path.open(encoding='utf-8', errors='replace') as file:
            for line in file:
                if not line.startswith('#'):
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
        # Without the empty line in between
        return '\n'.join(line[2:] for line in self._header[: self._started_line - 1])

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
        """How long the command ran, *e.g.* ``2.9 s``. None for a job, or if the log has no end."""
        match = _FINISHED.match(self._footer[-1]) if self._footer else None
        return match[1] if match else None

    @property
    def outcome(self) -> Outcome | None:
        """How the command ended. None for a job."""
        if not self.is_command:
            return None
        if self.exit_code is None:
            return Outcome.UNFINISHED
        if self.exit_code == 130 or any(line.startswith('# Stopped:') for line in self._footer):
            return Outcome.STOPPED
        return Outcome.FAILED if self.exit_code else Outcome.COMPLETED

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
    def problems(self) -> list[Problem]:
        """
        The warnings and errors, in their order: the messages of jobs with these levels, lines that start with
        ``Warning:`` or ``Error:``, and tracebacks. The log is plain text, so what was printed in another way isn't
        known to be an error.
        """
        lines = self.lines[: len(self.lines) - self.footer_size]
        problems = []
        i = self.header_size
        while i < len(lines):
            level, end = None, i + 1
            if record := _RECORD.match(lines[i]):
                level = _LEVELS.get(record[1])
                if level and end < len(lines) and _TRACEBACK.match(lines[end]):
                    end = _find_traceback_end(lines, end)
                elif level and not self.is_command:
                    # Nothing else writes to the log of a job, so all up to the next message belongs to this one
                    end = _skip(lines, end, lambda line: not _RECORD.match(line))
            elif _TRACEBACK.match(lines[i]):
                level, end = Level.ERROR, _find_traceback_end(lines, i)
            elif printed := _PRINTED.match(lines[i]):
                level = Level(printed[1].lower())
            if level:
                last = end
                while not lines[last - 1].strip():
                    last -= 1
                problems.append(Problem(level, i + 1, last))
            i = end
        return problems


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
        end = _skip(lines, end, lambda line: line.strip() and not _RECORD.match(line) and not _PRINTED.match(line))

        following = _skip(lines, end, lambda line: not line.strip())
        if following == len(lines) or not lines[following].startswith(_CHAINED):
            return end
        start = _skip(lines, following + 1, lambda line: not line.strip())
        if start == len(lines) or not _TRACEBACK.match(lines[start]):
            return following + 1


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())
