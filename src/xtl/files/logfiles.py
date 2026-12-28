"""
What the readers of log files share: a model that keeps what couldn't be read, and the
parsing of numbers and dates.
"""

from abc import abstractmethod
from collections.abc import Callable
from datetime import datetime
import math
from pathlib import Path
import re
from typing import Any, Literal, TypeVar

from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import Self
from xtl_core.utils.paths import absolute_path

_T = TypeVar('_T')


class LogFileData(Options):
    """
    The values read from a log file. A value that can't be read is ``None``, and is listed
    in ``problems``. All values have a default, so that they are also there without the file.
    """

    file: Path = Option(desc='The path to the file')
    status: Literal['complete', 'partial', 'unreadable', 'missing'] = Option(
        default='complete',
        desc='Whether all values were read, some of them, or none since the file is unreadable or missing',
    )
    problems: list[str] = Option(default_factory=list, desc='What could not be read, and why')

    @classmethod
    @abstractmethod
    def _parse(cls, text: str, problems: 'Problems') -> dict[str, Any]:
        """
        Read the values from the text of the file.

        :raises ValueError: If it isn't such a file.
        """

    @classmethod
    def from_file(cls, file: str | Path) -> Self:
        """
        Read a file.

        :raises ValueError: If it isn't such a file.
        :raises OSError: If it can't be opened.
        """
        file = absolute_path(file)
        problems = Problems()
        try:
            data = cls._parse(file.read_text(encoding='utf-8-sig', errors='replace'), problems)
        except ValueError as e:
            raise ValueError(f'Failed to read {file}: {e}') from e
        return cls(file=file, status='partial' if problems else 'complete', problems=list(problems), **data)

    @classmethod
    def from_file_or_blank(cls, file: str | Path) -> Self:
        """Read a file; without any values if it's missing or unreadable, as ``status`` tells."""
        file = absolute_path(file)
        try:
            return cls.from_file(file)
        except FileNotFoundError:
            return cls(file=file, status='missing', problems=['The file is missing'])
        except OSError as e:
            reason = e.strerror or str(e)
        except ValueError as e:
            reason = str(e.__cause__ or e)
        return cls(file=file, status='unreadable', problems=[f'The file is unreadable: {reason}'])

    @property
    def is_read(self) -> bool:
        """Whether the file could be read, at least in part."""
        return self.status in ('complete', 'partial')

    def values(self) -> dict[str, Any]:
        """The values of the file, without its path and status."""
        return {key: value for key, value in self.to_dict().items() if key not in LogFileData.model_fields}


class Problems(list[str]):
    """The values of a file that couldn't be read."""

    def attempt(self, name: str, parse: Callable[..., _T], *args: Any, default: Any = None) -> _T | Any:
        """The result of ``parse(*args)``, or the default if it raises a ``ValueError``, which is noted."""
        try:
            return parse(*args)
        except ValueError as e:
            self.append(f'{name}: {e}')
            return default


_NUMBERS = {
    int: re.compile(r'\s*([+-]?\d+)(?=[\s+-]|$)'),
    # Fortran writes exponents with D too
    float: re.compile(r'\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?)(?=[\s+-]|$)'),
}


def parse_numbers(text: str | None, count: int, type_: type[_T] = float, exact: bool = True) -> list[_T]:
    """
    Read numbers separated by spaces. A minus sign separates them too, since Fortran leaves
    no space before a negative number that fills its column.

    :param count: How many numbers to read.
    :param type_: ``int`` or ``float``.
    :param exact: Whether the text may have nothing else; otherwise, only its start is read.
    :raises ValueError: If there are fewer numbers, or one isn't finite.
    """
    text = text or ''
    numbers = []
    end = 0
    for _ in range(count):
        match = _NUMBERS[type_].match(text, end)
        if not match:
            break
        numbers.append(type_(re.sub('[Dd]', 'e', match[1])))
        end = match.end()
    if len(numbers) < count or (exact and text[end:].strip()) or not all(map(math.isfinite, numbers)):
        kind = 'integer' if type_ is int else 'number'
        raise ValueError(f'expected {count} {kind}{"s" if count > 1 else ""}, not {text.strip()!r}')
    return numbers


def parse_number(text: str | None, type_: type[_T] = float, exact: bool = True) -> _T:
    """Read one number, see :func:`parse_numbers`."""
    return parse_numbers(text, 1, type_, exact)[0]


# NB: The month names of `strptime()` depend on the locale
_MONTHS = ('jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec')
_YEAR, _MONTH, _DAY = r'(?P<year>\d{4})', r'(?P<month>[A-Za-z]{3,9})', r'(?P<day>\d{1,2})'
_TIME = r'(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:\.(?P<fraction>\d+))?)?'
_DATES = [
    re.compile(pattern)
    for pattern in (
        rf'{_YEAR}-(?P<month>\d{{1,2}})-{_DAY}(?:(?:T|\s+){_TIME})?',  # 2020-01-02 03:04:05.500
        rf'{_YEAR}[-/]{_MONTH}[-/]{_DAY}(?:\s+{_TIME})?',  # 2020/Jan/02 03:04:05.500
        rf'{_DAY}[-\s]+{_MONTH}[-\s]+{_YEAR}(?:\s+{_TIME})?',  # 2 Jan 2020 03:04:05.500
        rf'{_MONTH}\s+{_DAY},?\s+{_YEAR}(?:\s+{_TIME})?',  # Jan  2, 2020
        rf'(?:[A-Za-z]{{3}}\s+)?{_MONTH}\s+{_DAY}\s+{_TIME}\s+{_YEAR}',  # Thu Jan  2 03:04:05 2020
    )
]


def parse_date(text: str | None) -> datetime:
    """
    Read a date, with or without a time, in one of the formats of log files: with the month
    as an English name, or in the order year-month-day.

    :raises ValueError: If the format is unknown, or there is no such date.
    """
    text = (text or '').strip()
    for pattern in _DATES:
        if not (match := pattern.fullmatch(text)):
            continue
        month = match['month']
        if not month.isdigit():
            if month[:3].lower() not in _MONTHS:
                break
            month = _MONTHS.index(month[:3].lower()) + 1
        time = [int(match[name] or 0) for name in ('hour', 'minute', 'second')]
        microsecond = int((match['fraction'] or '0')[:6].ljust(6, '0'))
        try:
            return datetime(int(match['year']), int(month), int(match['day']), *time, microsecond)
        except ValueError as e:
            raise ValueError(f'not a date: {text!r} ({e})') from e
    raise ValueError(f'unknown date format: {text!r}')
