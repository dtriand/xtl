"""
Leaves sensitive information out of a :class:`~xtl.jobs.provenance.reports.Report`, before it's shown or written. The
records of the runs stay as they are.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path, PurePath
import re
from typing import Any

from xtl.jobs.provenance.reports import Problem, Report, ReportTable
from xtl_core.utils.paths import shorten_path

__all__ = ['HIDEABLE', 'hide']

HIDEABLE = ('user', 'host', 'command', 'cwd', 'paths')
"""What can be left out of a report, see :func:`hide`"""

_KEPT = ('status', 'versions')
"""Columns that have no text of a user or a program"""

_HOME = re.compile(
    # A name with a space in it only if there is more of the path after it
    r"""(?P<parent>[\\/](?:home|users)[\\/]+)[^\\/\s'"]+(?:[ ][^\\/\s'"]+(?=[\\/]))?""",
    re.IGNORECASE,
)
"""The home directory of any user, on Linux, macOS and Windows"""

_START = (
    r'(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]'  # C:\ and C:/, but not http:/
    r'|(?<![\w.:/\\~>-])(?:\\{2,}|//)(?=[\w?.<])'  # \\server
    r'|(?<![\w.~/\\>-])/(?![/\s])'  # /, but not that of a/b, ../a or http://
    r'|(?<![\w/\\])~[\w.-]*[\\/])'  # ~/ and ~user/
)
"""How absolute paths start"""

_PATHS = re.compile(
    # All that is in quotes. Without them, a space is part of the path only if the next word has another separator
    rf"""(?<=['"]){_START}[^'"\n]*(?=['"])|{_START}(?:<user>|<host>|[^\s'"<>|:;,]|[ ](?=[^\s\\/:]+[\\/]))*"""
)
"""The absolute paths in a text"""


def hide(report: Report, what: Iterable[str]) -> Report:
    """
    A copy of a report without some information.

    - ``user``: the names of the users, also in paths, commands and messages, where they become ``<user>``
    - ``host``: the names of the computers, in the same way
    - ``command``: the commands that started the runs and the report
    - ``cwd``: the directories in which they were started
    - ``paths``: ``cwd``, and the absolute paths everywhere else. Those in the directory that the runs share are relative
      to it, and of others only the name is left

    Text that people or programs wrote, *e.g.* a message, is only searched for what looks like one of these, so it may
    still have some of it.

    :param report: The report. Pick its tables first (see :meth:`Report.select()
        <xtl.jobs.provenance.reports.Report.select>`), since paths are relative to what the runs in them share.
    :param what: Some of :data:`HIDEABLE`.
    :raises ValueError: If something else is in ``what``.
    """
    hidden = set(what)
    if unknown := sorted(hidden.difference(HIDEABLE)):
        raise ValueError(f'Not one of {", ".join(HIDEABLE)}: {", ".join(unknown)}')
    if not hidden:
        return report
    if 'paths' in hidden:
        hidden.add('cwd')

    cleaner = _Cleaner(report, hidden)
    directories = cleaner.clean_directories(row['directory'] for table in report.tables for row in table.rows)
    tables = []
    for table in report.tables:
        columns = [column for column in table.columns if column.name not in hidden]
        rows = [
            {
                name: directories[value] if name == 'directory' else value if name in _KEPT else cleaner.clean(value)
                for name, value in row.items()
                if name not in hidden
            }
            for row in table.rows
        ]
        tables.append(ReportTable(table.job, table.name, columns, rows, table.report_title))
    return replace(
        report,
        tables=tables,
        problems=[
            Problem(
                directories.get(problem.directory) or cleaner.clean_directory(problem.directory),
                cleaner.clean_text(problem.message),
            )
            for problem in report.problems
        ],
        origin=cleaner.clean_environment(report.origin),
        environments={
            new: cleaner.clean_environment(report.environments[old])
            for old, new in directories.items()
            if old in report.environments
        },
        hidden=report.hidden | hidden,
    )


class _Cleaner:
    """
    Removes what should be hidden from single values.

    :param report: The report, which has the names and the directory to look for.
    :param hidden: What to hide.
    """

    def __init__(self, report: Report, hidden: set[str]):
        self._hidden = hidden
        self._names = self._find_names(report)
        self._base: Path | None = None
        self._base_pattern: re.Pattern | None = None
        if 'paths' in hidden and (base := report.get_base()) is not None:
            self._base = self._clean_names_in_path(base)
            # Separators can be doubled, e.g. in the text of an error on Windows
            path = r'[\\/]+'.join(map(re.escape, re.split(r'[\\/]+', str(self._base))))
            self._base_pattern = re.compile(
                rf"""(?<![\w.~\\/-]){path}(?:(?P<inside>[\\/]+(?=[^\s\\/'"]))|[\\/]*(?![\w-]|\.\w))""",
                re.IGNORECASE if self._base.drive else 0,
            )

    def _find_names(self, report: Report) -> dict[str, str]:
        """What to put in place of each name, in lower case."""
        environments = [report.origin, *report.environments.values()]
        names = {}
        if 'host' in self._hidden:
            hosts = {str(env['host']).lower() for env in environments if env.get('host')} - {'localhost'}
            # Also without the domain, unless it's an IP address
            hosts |= {host.partition('.')[0] for host in hosts if re.match('[a-z]', host)}
            names |= dict.fromkeys(hosts, '<host>')
        if 'user' in self._hidden:
            names |= {str(env['user']).lower(): '<user>' for env in environments if env.get('user')}
        return names

    def clean_directories(self, directories: Iterable[Path]) -> dict[Path, Path]:
        """What to show for each directory of a run. They stay different, as a run is known by its directory."""
        cleaned: dict[Path, Path] = {}
        used = set()
        for directory in dict.fromkeys(directories):
            first = path = self.clean_directory(directory)
            number = 1
            while path in used:
                number += 1
                path = first.with_name(f'{first.name} ({number})')
            used.add(path)
            cleaned[directory] = path
        return cleaned

    def clean_directory(self, directory: Path) -> Path:
        """An absolute path. It doesn't have to be a directory."""
        path = self._clean_names_in_path(directory)
        if 'paths' not in self._hidden:
            return path
        if self._base is not None and (short := shorten_path(path, self._base)) != path:
            return short
        return Path(path.name)

    def clean_environment(self, environment: dict[str, Any]) -> dict[str, Any]:
        """How a run or the report was started, with None for what is hidden."""
        values = {name: None if name in self._hidden else value for name, value in environment.items()}
        if values.get('command'):
            values['command'] = type(values['command'])(map(self.clean_word, values['command']))
        if values.get('cwd'):
            values['cwd'] = self._clean_names(f'{values["cwd"]}/')[:-1]
        return values

    def clean(self, value: Any) -> Any:
        """A value of any type, with those in it."""
        if isinstance(value, str):
            return self.clean_text(value)
        if isinstance(value, PurePath):
            return self.clean_directory(Path(value)) if value.anchor else Path(self._clean_names(str(value)))
        if isinstance(value, dict):
            return {self.clean(k): self.clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [self.clean(v) for v in value]
        return value

    def clean_text(self, text: str) -> str:
        """Text that may have names and paths anywhere in it."""
        text = self._clean_names(text)
        if 'paths' not in self._hidden:
            return text
        text = re.sub(r'file://(?:/(?=[A-Za-z]:))?(?=[\w/])', '', text)
        return _PATHS.sub(lambda match: _get_name(match[0]), self._clean_base(text))

    def clean_word(self, word: str) -> str:
        """An argument of a command. Unlike in other text, it's known where a path in it ends."""
        # The path may be after a flag: --flag=path or -Ipath
        match = re.match(r'[\w-]+=|-[A-Za-z](?=[\\/~])', word)
        flag, value = (word[: match.end()], word[match.end() :]) if match else ('', word)
        if 'paths' in self._hidden:
            path = self._clean_base(self._clean_names(f'{value}/')[:-1])
            if re.match(_START, path):
                return self._clean_names(flag) + _get_name(path)
        return self._clean_names(flag) + self.clean_text(value)

    def _clean_names(self, text: str) -> str:
        if 'user' in self._hidden:
            text = _HOME.sub(r'\g<parent><user>', text)
        if not self._names:
            return text
        # The longest first, since one can be the start of another. Only whole words, so that Ann isn't found in Annual
        names = '|'.join(map(re.escape, sorted(self._names, key=len, reverse=True)))
        pattern = rf'(?<![^\W_])(?<!<)(?:{names})(?![^\W_])'
        return re.sub(pattern, lambda match: self._names[match[0].lower()], text, flags=re.IGNORECASE)

    def _clean_names_in_path(self, path: Path) -> Path:
        # With a separator at its end, since a home directory can have spaces in its name
        return Path(self._clean_names(f'{path}/'))

    def _clean_base(self, text: str) -> str:
        """Make the paths in the shared directory relative to it."""
        if self._base_pattern is None:
            return text
        return self._base_pattern.sub(lambda match: '' if match['inside'] else '.', text)


def _get_name(path: str) -> str:
    """The last part of an absolute path. One that has no other parts stays as it is, *e.g.* ``/tmp`` or ``C:\\``."""
    parts = re.split(r'[\\/]+', path.strip('\\/'))
    has_drive = re.match('[A-Za-z]:', path) is not None
    return parts[-1] if len(parts) > 1 + has_drive else path
