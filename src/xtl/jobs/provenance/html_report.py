"""
A :class:`~xtl.jobs.provenance.reports.Report` as a web page in one file, which needs no other files and no internet.
"""

from __future__ import annotations

from base64 import b64encode
from datetime import datetime
from html import escape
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
        styles=f'<style>\n{_make_fonts()}\n{_read_text("report.css")}</style>',
        summary=' · '.join(summary),
        created=escape(Column('').format_value(report.created)),
        version=escape(str(__version__)),
        problems=_make_problems(report.problems),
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


def _make_problems(problems: list[Problem]) -> str:
    if not problems:
        return ''
    items = [
        f'  <li><span class="path">{escape(str(problem.directory))}</span>: {escape(problem.message)}</li>'
        for problem in problems
    ]
    return '\n'.join(
        [
            '<details class="problems">',
            f'<summary>{count_noun(len(problems), "problem")}</summary>',
            '<ul>',
            *items,
            '</ul>',
            '</details>',
        ]
    )


def _make_table(table: ReportTable, base: Path | None, has_job: bool) -> str:
    """A table with its name above it, and with its job if ``has_job``."""
    job = f' <span class="job">{escape(table.job)}</span>' if has_job else ''
    classes = {column.name: _get_class([row[column.name] for row in table.rows]) for column in table.columns}
    headers = [f'  <th scope="col"{classes[c.name]}>{escape(c.header)}</th>' for c in table.columns]
    lines = [
        '<section>',
        f'<h2>{escape(table.name)}{job}</h2>',
        '<table>',
        '<thead>',
        '<tr>',
        *headers,
        '</tr>',
        '</thead>',
        '<tbody>',
    ]
    for row in table.rows:
        cells = [f'  {_make_cell(column, row[column.name], classes[column.name], base)}' for column in table.columns]
        lines += ['<tr>', *cells, '</tr>']
    return '\n'.join([*lines, '</tbody>', '</table>', '</section>'])


def _get_class(values: list[Any]) -> str:
    """The attribute that says what is in a column, with a space before it. Empty for text."""
    if any(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        return ' class="number"'
    return ' class="time"' if any(isinstance(value, datetime) for value in values) else ''


def _make_cell(column: Column, value: Any, class_: str, base: Path | None) -> str:
    text = escape(column.format_value(value))
    if column.name == 'directory':
        # The header of its row. The whole path is shown when the mouse is over it
        short = escape(str(value if base is None else shorten_path(value, base)))
        return f'<th scope="row" class="path" title="{text}">{short}</th>'
    if column.name == 'status':
        return f'<td><span class="status {text}">{text}</span></td>'
    return f'<td{class_}>{text}</td>'
