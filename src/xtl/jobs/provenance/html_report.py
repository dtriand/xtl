"""
A :class:`~xtl.jobs.provenance.reports.Report` as a web page in one file, which needs no other files and no internet.
"""

from __future__ import annotations

from base64 import b64encode
from datetime import datetime
from functools import lru_cache
from html import escape
import json
import os
from pathlib import Path
from string import Template
from typing import Any

from xtl.assets import ASSETS
from xtl.jobs.provenance.reports import Column, Problem, Report, ReportTable
from xtl_core.utils.paths import shorten_path
from xtl_core.utils.strings import count_noun

__all__ = ['make_html']

_FONTS = (
    ('Silkscreen', 400, 'Silkscreen-Regular.woff2'),
    ('Inter', 400, 'Inter-Regular.woff2'),
    ('Inter', 600, 'Inter-SemiBold.woff2'),
    ('JetBrains Mono', 400, 'JetBrainsMono-Regular.woff2'),
)
"""The name and weight that ``report.css`` uses for each font, and its file"""

_MAX_BEST = 3
"""How many of the best values in a column are shaded"""

_MAX_PROBLEMS = 3
"""How many directories with the same problem are shown. The others are folded, so the tables aren't too far down"""

_MIN_WIDTH, _MAX_WIDTH = 32, 60
"""How many characters of the names of runs are shown, if they are longer"""

_MAX_TEXT = 48
"""The same for other text, *e.g.* messages. ``report.css`` has this number too"""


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
        summary=' <span class="dot">·</span> '.join(summary),
        created=escape(Column('').format_value(report.created)),
        version=escape(str(__version__)),
        problems=_make_problems(report.problems, base),
        tables='\n'.join(_make_table(table, base, has_job=len(jobs) > 1) for table in report.tables),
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
        if name.startswith('square-') or name in ('arrow', 'heart', 'xtl'):
            size = f'width: {icon["width"]}px; height: {icon["height"]}px;'
            light.append(f'.{name} {{ {size} background-image: {_read_picture(name, "light")}; }}')
            dark.append(f'.{name} {{ background-image: {_read_picture(name, "dark")}; }}')
    return '\n'.join([*light, '@media (prefers-color-scheme: dark) {', *dark, '}'])


@lru_cache(maxsize=1)
def _read_icons() -> dict[str, dict[str, Any]]:
    """The label and size of each icon, by its name."""
    return json.loads(_read_text('icons/icons.json'))


def _read_picture(name: str, theme: str) -> str:
    data = b64encode((ASSETS / 'web' / 'icons' / f'{name}.{theme}.png').read_bytes()).decode()
    return f'url(data:image/png;base64,{data})'


def _make_problems(problems: list[Problem], base: Path | None) -> str:
    """A section that can be folded, with each message once and its directories below it. Empty without problems."""
    if not problems:
        return ''
    directories: dict[str, list[Path]] = {}
    for problem in problems:
        directories.setdefault(problem.message, []).append(problem.directory)
    arrow = '<span class="icon arrow" aria-hidden="true"></span>'
    lines = ['<details open>', f'<summary><h2>problems{arrow}</h2></summary>']
    for message, paths in directories.items():
        count = f' <span class="dim">{len(paths)} directories</span>' if len(paths) > 1 else ''
        items = [
            f'  <li class="path" title="{escape(str(path))}">{escape(_get_run_name(path, base))}</li>' for path in paths
        ]
        lines += [f'<h3>{escape(message)}{count}</h3>', '<ul>', *items[:_MAX_PROBLEMS], '</ul>']
        if more := items[_MAX_PROBLEMS:]:
            lines += ['<details>', f'<summary>{arrow}{len(more)} more</summary>', '<ul>', *more, '</ul>', '</details>']
    return '\n'.join([*lines, '</details>'])


def _make_table(table: ReportTable, base: Path | None, has_job: bool) -> str:
    """A table with its name above it, and with its job if ``has_job``."""
    job = f' <span class="job">{escape(table.job)}</span>' if has_job else ''
    values = {column.name: [row[column.name] for row in table.rows] for column in table.columns}
    kinds = {name: _get_kind(name, column) for name, column in values.items()}
    best = {column.name: _get_best(values[column.name], column.better) for column in table.columns}
    names = [_get_run_name(directory, base) for directory in values.get('directory', [])]
    headers = [
        f'  <th scope="col" data-name="{escape(c.name)}"{_make_class(kinds[c.name])}>{escape(c.header)}</th>'
        for c in table.columns
    ]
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
