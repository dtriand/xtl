"""
A :class:`~xtl.jobs.provenance.reports.Report` as a web page in one file, which needs no other files and no internet.
"""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Sequence
from datetime import datetime
from functools import lru_cache
from html import escape
import json
import os
from pathlib import Path
import re
from string import Template
from typing import Any

from xtl.assets import ASSETS
from xtl.jobs.provenance.reports import Column, Problem, Report, ReportTable
from xtl_core.system.process import join_command
from xtl_core.utils.paths import shorten_path
from xtl_core.utils.strings import count_noun

__all__ = ['make_html']

# fmt: off
_FONTS = (
    ('Silkscreen',     400, 'Silkscreen-Regular.woff2'),
    ('Inter',          400, 'Inter-Regular.woff2'),
    ('Inter',          600, 'Inter-SemiBold.woff2'),
    ('JetBrains Mono', 400, 'JetBrainsMono-Regular.woff2'),
)
# fmt: on
"""The name and weight that ``report.css`` uses for each font, and its file"""

_MAX_BEST = 3
"""How many of the best values in a column are shaded"""

_MAX_PROBLEMS = 3
"""How many directories with the same problem are shown. The others are folded, so the tables aren't too far down"""

_MIN_WIDTH, _MAX_WIDTH = 32, 60
"""How many characters of the names of runs are shown, if they are longer"""

_MAX_TEXT = 48
"""The same for other text, *e.g.* messages. ``report.css`` has this number too"""

_MAX_VALUES = 3
"""How many different values of the same thing are shown in the setup. The others are folded"""

_MAX_COMMAND = 80
"""How many characters of a longer command are shown. All of it is folded below them"""

_SETUP = {'platform': 'System', 'python': 'Python', 'versions': 'Versions'}
"""What the setup shows of the runs (see :meth:`Report.get_setup`) besides their commands, and its labels"""

_PLACES = {'cwd': 'in', 'user': 'by', 'host': 'on'}
"""What is below each command, and the word before it"""

_DOT = ' <span class="dot">·</span> '
"""Between the parts of a line"""

_ARROW = '<span class="icon arrow" aria-hidden="true"></span>'
"""What shows whether something is folded: it points down if there is more to show, and up if not. Within a line, it
points to the right and to the left"""


def make_html(report: Report) -> str:
    """
    Make the web page of a report.

    :param report: The report.
    """
    from xtl import __version__

    base = report.get_base()
    runs = count_noun(len({row['directory'] for table in report.tables for row in table.rows}), 'run')
    jobs = list(dict.fromkeys(table.job for table in report.tables))
    template = Template(_read_text('report.html'))
    # NB: The template takes everything as it is, so all text has to be escaped before
    summary = [runs]
    if jobs:
        summary.insert(0, f'<strong>{escape(", ".join(jobs))}</strong>')
    if base is not None:
        summary.append(f'<span class="path">{escape(str(base))}</span>')
    return template.substitute(
        heading=escape(report.get_title()),
        title=escape(runs if base is None else f'{runs} in {base}'),
        styles=f'<style>\n{_make_fonts()}\n{_read_text("report.css")}\n{_make_icons()}\n</style>',
        summary=_DOT.join(summary),
        created=escape(Column('').format_value(report.created)),
        version=escape(str(__version__)),
        problems=_make_problems(report.problems, base),
        tables='\n'.join(_make_table(table, base, has_job=len(jobs) > 1) for table in report.tables),
        setup=_make_setup(report),
        scripts=_make_scripts(report),
    )


def _read_text(name: str) -> str:
    return (ASSETS / 'web' / name).read_text(encoding='utf-8')


def _make_fonts() -> str:
    """The fonts as CSS, with their files in it."""
    rules = []
    for family, weight, name in _FONTS:
        data = b64encode((ASSETS / 'fonts' / name).read_bytes()).decode()
        source = f"url(data:font/woff2;base64,{data}) format('woff2')"
        rules.append(f"@font-face {{ font-family: '{family}'; font-weight: {weight}; src: {source}; }}")
    return '\n'.join(rules)


def _make_icons() -> str:
    """
    The icons that the page uses as CSS, with their pictures in it: each is there once, however many runs have it. The
    classes are named like the icons, *e.g.* ``square-failed``.
    """
    light, dark = [], []
    for name, icon in _read_icons().items():
        if name.startswith(('square-', 'status-')) or name in ('arrow', 'heart', 'prompt', 'xtl'):
            size = f'width: {icon["width"]}px; height: {icon["height"]}px;'
            light.append(f'.{name} {{ {size} background-image: {_read_picture(name, "light")}; }}')
            dark.append(f'.{name} {{ background-image: {_read_picture(name, "dark")}; }}')
    # Its shape alone, to draw it in any color
    light.append(f':root {{ --arrow: {_read_picture("arrow", "light")}; }}')
    return '\n'.join([*light, '@media (prefers-color-scheme: dark) {', *dark, '}'])


@lru_cache(maxsize=1)
def _read_icons() -> dict[str, dict[str, Any]]:
    """The label and size of each icon, by its name."""
    return json.loads(_read_text('icons/icons.json'))


def _read_picture(name: str, theme: str) -> str:
    data = b64encode((ASSETS / 'web' / 'icons' / f'{name}.{theme}.png').read_bytes()).decode()
    return f'url(data:image/png;base64,{data})'


def _make_scripts(report: Report) -> str:
    """The script of the page, and before it the whole report as JSON, which has the values behind the text."""
    # In a script, HTML ends at the next tag, and isn't escaped. In JSON, < is only in text, where it can have a code
    data = json.dumps(report.to_dict(), ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    return f'<script type="application/json" id="data">{data}</script>\n<script>\n{_read_text("report.js")}</script>'


def _make_problems(problems: list[Problem], base: Path | None) -> str:
    """A section that can be folded, with each message once and its directories below it. Empty without problems."""
    if not problems:
        return ''
    directories: dict[str, list[Path]] = {}
    for problem in problems:
        directories.setdefault(problem.message, []).append(problem.directory)
    lines = ['<details open>', f'<summary><h2>problems{_ARROW}</h2></summary>']
    for message, paths in directories.items():
        count = f' <span class="dim">{len(paths)} directories</span>' if len(paths) > 1 else ''
        items = [
            f'<span class="path" title="{escape(str(path))}">{escape(_get_run_name(path, base))}</span>'
            for path in paths
        ]
        lines += [f'<h3>{escape(message)}{count}</h3>', _make_list(items, _MAX_PROBLEMS)]
    return '\n'.join([*lines, '</details>'])


def _make_list(items: list[str], limit: int) -> str:
    """
    A list with one item in each line. Those after the first few are only shown after a click on the line at its end.

    :param items: The items, as HTML.
    :param limit: How many of them are always shown.
    """
    lines = [f'  <li>{item}</li>' for item in items[:limit]]
    lines += [f'  <li class="rest">{item}</li>' for item in items[limit:]]
    if len(items) > limit:
        lines.append(f'  <li class="more">{_make_switch(len(items) - limit)}</li>')
    return '\n'.join(['<ul class="list">', *lines, '</ul>'])


def _make_switch(count: int) -> str:
    """What shows the rest of a list, and hides it again. ``report.css`` does it, so the list needs no script."""
    words = f'<span class="closed">{count} more</span><span class="opened">less</span>'
    return f'<details><summary>{_ARROW}{words}</summary></details>'


def _make_setup(report: Report) -> str:
    """A section that is folded at first: how the report was made, and how its runs were started."""
    runs = len({row['directory'] for table in report.tables for row in table.rows})

    def note(count: int) -> str:
        # Also if there is only one value, but older runs don't have it
        return count_noun(count, 'run') if count != runs else ''

    missing = 'command hidden' if 'command' in report.hidden else 'no command'
    origin = report.origin
    items = []
    if any(origin.values()):
        places = {name: [origin[name]] if origin.get(name) else [] for name in _PLACES}
        items.append(('Report', [_make_command(origin.get('command'), missing=missing) + _make_places(places)]))
    if (period := report.get_period()) is not None:
        items.append(('Runs', [_format_period(*period)]))
    commands = [
        _make_command(words, note(count), missing) + _make_places(places)
        for words, count, places in report.get_commands()
    ]
    items.append(('Command', commands))
    setup = report.get_setup()
    for name, label in _SETUP.items():
        items.append((label, [escape(value) + _make_note(note(count)) for value, count in setup.get(name, [])]))

    lines = ['<details>', f'<summary><h2>setup{_ARROW}</h2></summary>', '<dl>']
    for label, values in items:
        if values:
            lines += [f'<dt>{label}</dt>', '<dd>', _make_list(values, _MAX_VALUES), '</dd>']
    return '\n'.join([*lines, '</dl>', '</details>'])


def _make_places(places: dict[str, list[str]]) -> str:
    """The line below a command: in which directories it ran, by whom, and on which hosts."""
    parts = []
    for name, word in _PLACES.items():
        if values := [escape(value) for value in places[name]]:
            text = ', '.join(values[:_MAX_VALUES])
            if rest := values[_MAX_VALUES:]:
                text += f'<span class="rest">, {", ".join(rest)}</span>'
                text += f' <span class="more">{_make_switch(len(rest))}</span>'
            parts.append(f'<span class="list"><span class="dim">{word}</span> {text}</span>')
    prompt = '<span class="icon prompt" aria-hidden="true"></span>'
    return f'<div class="places">{prompt}{" ".join(parts)}</div>' if parts else ''


def _make_note(*parts: str) -> str:
    """What is said about a value, after it: the parts that aren't empty, with dots between them."""
    used = _DOT.join(filter(None, parts))
    return f' <span class="dim note">{used}</span>' if used else ''


def _make_command(words: Sequence[str] | None, note: str = '', missing: str = 'no command') -> str:
    """
    A command as it can be typed, with a note after it, or what to say if it's ``missing``. Only the start of a long one
    is shown, *e.g.* if a shell has filled in ``*``, until it's unfolded.
    """
    if not words:
        return f'<span class="dim">{missing}</span>{_make_note(note)}'
    text = _color_command(words)
    if len(join_command(words)) <= _MAX_COMMAND:
        return text + _make_note(note)
    start = _color_command(words, _MAX_COMMAND)
    # The space before the notes is in the part that is hidden when all of it is shown
    notes = _make_note(count_noun(len(words) - 1, 'argument'), note).lstrip()
    summary = f'<summary>{_ARROW}<span class="start">{start}… </span>{notes}</summary>'
    return f'<details class="call">{summary}{text}</details>'


def _color_command(words: Sequence[str], limit: int | None = None) -> str:
    """
    A command with its parts in colors: the program, the command of a program of xtl, and the flags.

    :param words: The name of the program and its arguments.
    :param limit: How many characters to show (default: all).
    """
    parts = []
    length = 0
    for i, word in enumerate(words):
        text = join_command([word])
        if limit is not None:
            text = text[: max(limit - length, 0)]
            length += len(text) + 1
        if not text:
            break
        if i == 0:
            kind, end = 'program', len(text)
        elif i == 1 and words[0].startswith('xtl.') and re.fullmatch(r'[a-z\d][\w-]*', word):
            kind, end = 'command', len(text)
        elif re.match(r'--?[a-zA-Z]', word):  # not a negative number
            # The value may be in the same word: --flag=value
            kind, end = 'flag', len(text.partition('=')[0])
        else:
            kind, end = '', 0
        colored = f'<span class="{kind}">{escape(text[:end])}</span>' if kind else ''
        parts.append(colored + escape(text[end:]))
    return ' '.join(parts)


def _format_period(start: datetime, end: datetime) -> str:
    """To the minute, and the day only once if it's the same."""
    first, last = f'{start:%Y-%m-%d %H:%M}', f'{end:%Y-%m-%d %H:%M}'
    if first == last:
        return first
    return f'{first} <span class="dim">to</span> {last[11:] if start.date() == end.date() else last}'


def _make_table(table: ReportTable, base: Path | None, has_job: bool) -> str:
    """A table with its name above it, and with its job if ``has_job``."""
    job = f' <span class="job">{escape(table.job)}</span>' if has_job else ''
    values = {column.name: [row[column.name] for row in table.rows] for column in table.columns}
    kinds = {name: _get_kind(name, column) for name, column in values.items()}
    best = {column.name: _get_best(values[column.name], column.better) for column in table.columns}
    names = [_get_run_name(directory, base) for directory in values.get('directory', [])]
    headers = []
    for column in table.columns:
        title = f' title="{escape(column.description)}"' if column.description else ''
        attributes = f'data-name="{escape(column.name)}"{title}{_make_class(kinds[column.name])}'
        headers.append(f'  <th scope="col" {attributes}>{escape(column.header)}</th>')
    lines = [
        '<section>',
        f'<h2>{escape(table.name)}{job}</h2>',
        # With the keyboard, only what has the focus can be scrolled
        f'<div class="scroll" role="region" aria-label="{escape(table.name)}" tabindex="0">',
        f'<table style="--width: {_get_width(names)}ch">',
        '<thead>',
        '<tr>',
        *headers,
        '</tr>',
        '</thead>',
        '<tbody>',
    ]
    for row in table.rows:
        cells = []
        for column in table.columns:
            value = row[column.name]
            if column.name == 'directory':
                cells.append(_make_run_cell(value, base))
            else:
                # Equal values have the same rank
                rank = best[column.name].index(value) + 1 if value in best[column.name] else None
                cells.append(_make_cell(column, value, kinds[column.name], rank))
        lines += ['<tr>', *(f'  {cell}' for cell in cells), '</tr>']
    return '\n'.join([*lines, '</tbody>', '</table>', '</div>', '</section>'])


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _get_kind(name: str, values: list[Any]) -> str:
    """What is in a column, as the class of its cells. Empty for text."""
    if name in ('directory', 'status'):
        return {'directory': 'run', 'status': 'status'}[name]
    if any(_is_number(value) for value in values):
        return 'number'
    return 'time' if any(isinstance(value, datetime) for value in values) else ''


def _get_best(values: list[Any], better: str | None) -> list[Any]:
    """The best values of a column, the very best first. None if all are the same, or if neither is better."""
    different = {value for value in values if _is_number(value)}
    if better is None or len(different) < 2:
        return []
    return sorted(different, reverse=better == 'higher')[:_MAX_BEST]


def _get_run_name(directory: Path, base: Path | None) -> str:
    """Its path in the directory that all runs are in. Problems can also be with that directory, or outside of it."""
    return str(directory if base in (None, directory) else shorten_path(directory, base))


def _get_width(names: list[str]) -> int:
    """How many characters of the names are shown: enough to tell them apart, if that isn't too wide."""
    ordered = sorted(set(names))
    # Names that start the same are next to each other then
    shared = [len(os.path.commonprefix(pair)) for pair in zip(ordered, ordered[1:])]
    return min(max([_MIN_WIDTH, *(n + 1 for n in shared)]), _MAX_WIDTH)


def _make_class(*names: str) -> str:
    """The attribute with those that aren't empty, and a space before it."""
    used = ' '.join(filter(None, names))
    return f' class="{used}"' if used else ''


def _make_run_cell(directory: Path, base: Path | None) -> str:
    """The header of a row. The whole path is shown when the mouse is over it."""
    name = escape(_get_run_name(directory, base))
    return f'<th scope="row" class="run path" title="{escape(str(directory))}"><span class="long">{name}</span></th>'


def _make_cell(column: Column, value: Any, kind: str, rank: int | None) -> str:
    plain = column.format_value(value)
    text = escape(plain)
    if kind == 'status' and f'square-{value}' in _read_icons():
        # The word is there for screen readers, and if the table is copied
        text = f'<span class="icon square-{text}" title="{text}"><span class="hidden">{text}</span></span>'
    elif not kind and len(plain) > _MAX_TEXT:
        text = f'<span class="long" title="{text}">{text}</span>'
    return f'<td{_make_class(kind, f"best{rank}" if rank else "")}>{text}</td>'
