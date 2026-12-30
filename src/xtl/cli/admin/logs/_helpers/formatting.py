"""
How ``xtl.admin logs show`` prints the entries of a log.
"""

from collections.abc import Collection, Iterable, Sequence
import re

from rich.console import Console
from rich.text import Text

from xtl.shared.cli.log_files import Entry, Level, LogFile
from xtl_core.system.compatibility.py310 import StrEnum

LEVEL_STYLES = {
    Level.DEBUG: 'green',
    Level.INFO: 'blue',
    Level.WARNING: 'yellow',
    Level.ERROR: 'bold red',
    Level.CRITICAL: 'bold reverse red',
}
"""The same as on live displays, which have those of rich"""

POOL_STYLE = 'magenta'

COMMAND_STYLE = 'bold magenta'

_FLAG_STYLES = {'option': 'bold cyan', 'switch': 'bold green'}
"""The same as in the help of commands"""

# What is in quotes is an argument, also if it looks like a flag; and so is a negative number
_FLAGS = re.compile(r'"[^"]*"|\'[^\']*\'|(?<!\S)(?:(?P<option>--[\w-]+)|(?P<switch>-[A-Za-z]\w*))')


class Part(StrEnum):
    """
    The parts of a message that can be left out.
    """

    DATE = 'date'
    TIME = 'time'
    """Also the date"""

    LEVEL = 'level'
    POOL = 'pool'
    JOB = 'job'


def split_name(name: str) -> list[tuple[bool, str]]:
    """
    The pools and jobs in the name of a logger, from the outer to the inner ones.

    :param name: The name, *e.g.* ``AsyncPool#Xa3f9.FitJob|1.2``.
    :return: For each, whether it's a pool, and its name, *e.g.* ``(True, 'AsyncPool#Xa3f9')`` and
        ``(False, 'FitJob|1.2')``.
    """
    parts: list[tuple[bool, str]] = []
    for part in name.split('.'):
        is_pool = '#' in part
        if parts and not is_pool and not parts[-1][0]:
            parts[-1] = (False, f'{parts[-1][1]}.{part}')
        else:
            parts.append((is_pool, part))
    return parts


def format_command(log: LogFile) -> Text:
    """
    What was typed, with the command and its flags in color. Empty for the log of a job.
    """
    text = Text(log.command or '')
    text.stylize(COMMAND_STYLE, 0, len(log.caller or ''))
    for match in _FLAGS.finditer(text.plain):
        if match.lastgroup:
            text.stylize(_FLAG_STYLES[match.lastgroup], *match.span())
    return text


def format_header(log: LogFile) -> list[Text]:
    """
    The first lines of a command's log: what was typed (see :func:`format_command`), and where it ran, dimmed. None for
    a job.
    """
    header = log.lines[: log.header_size]
    typed = format_command(log).split('\n', allow_blank=True) if header else []
    # With the `$` in front of it
    lines = [Text.assemble((line[:2], COMMAND_STYLE), words) for line, words in zip(header, typed)]
    return lines + [Text(line, 'dim') for line in header[len(typed) :]]


def _format_name(name: str, hide: Collection[Part]) -> Text:
    """
    The name of a logger, with its pools in color. Without them, it's as on a live display.
    """
    parts = split_name(name)
    text, separator = Text(), '.'
    if Part.POOL in hide:
        separator = '>'
        # A pool's own messages have only its class
        kept = [part for part in parts if not part[0]] or [(True, parts[-1][1].partition('#')[0])]
        parts = kept
    if Part.JOB in hide:
        parts = [] if Part.POOL in hide else [part for part in parts if part[0]]
    for i, (is_pool, part) in enumerate(parts):
        text.append(separator if i else '', 'dim')
        text.append(part, POOL_STYLE if is_pool else '')
    return text


def format_entry(entry: Entry, lines: Sequence[str], hide: Collection[Part] = ()) -> list[Text]:
    """
    The lines of an entry, with its level in color. If the level is left out, its text is in color instead.

    :param entry: The entry.
    :param lines: Its lines, as they are in the log.
    :param hide: What to leave out of a message.
    """
    if entry.level is None:
        return [Text(line) for line in lines]
    level_style = LEVEL_STYLES[entry.level]

    if entry.message is None:
        printed = re.match(r'\s*(Warning|Error):', lines[0])
        if printed is None or Part.LEVEL in hide:
            # A traceback or a known message has no level that could be in color
            return [Text(line, level_style) for line in lines]
        first = Text(lines[0])
        first.stylize(level_style, 0, printed.end())
        return [first, *(Text(line) for line in lines[1:])]

    # As in the logs of commands (`2026-01-31 15:45:00,123 ERROR    [name] ...`), or in those of jobs
    #  (`[2026-01-31 15:45:00] ERROR name: ...`)
    of_job = lines[0].startswith('[')
    parts = []
    if Part.TIME not in hide:
        time = entry.time if Part.DATE in hide else f'{entry.date} {entry.time}'
        parts.append(Text(f'[{time}]' if of_job else time, 'dim'))
    if Part.LEVEL not in hide:
        level = Text(entry.level.name, level_style)
        if not of_job:
            level.append(' ' * (8 - len(level)))
        parts.append(level)
    if name := _format_name(entry.name, hide):
        parts.append(Text.assemble(name, ':') if of_job else Text.assemble('[', name, ']'))
    style = level_style if Part.LEVEL in hide else ''
    parts.append(Text(entry.message, style))
    return [Text(' ').join(parts), *(Text(line, style) for line in lines[1:])]


def join_lines(console: Console, lines: Iterable[Text]) -> Text:
    """
    Lines as one text to print. What the terminal or the other program can't show, *e.g.* the frames of tables, becomes
    ``?``.
    """
    text = Text('\n').join(lines)
    text.plain = text.plain.encode(console.encoding, 'replace').decode(console.encoding)
    return text


def print_lines(console: Console, lines: Iterable[Text]) -> None:
    """
    Print lines without folding them (see :func:`join_lines`).
    """
    console.print(join_lines(console, lines), soft_wrap=True, highlight=False)
