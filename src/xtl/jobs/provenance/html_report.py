"""
A :class:`~xtl.jobs.provenance.reports.Report` as a web page in one file, which needs no other files and no internet.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from string import Template
from typing import Any

from xtl.assets import ASSETS
from xtl.jobs.provenance.reports import Column, Problem, Report, ReportTable
from xtl_core.utils.paths import shorten_path
from xtl_core.utils.strings import count_noun

__all__ = ['make_html']


def make_html(report: Report) -> str:
    """
    Make the web page of a report.

    :param report: The report.
    """
    from xtl import __version__

    base = report.get_base()
    runs = {row['directory'] for table in report.tables for row in table.rows}
    title = count_noun(len(runs), 'run') + (f' in {base}' if base is not None else '')
    template = Template((ASSETS / 'web' / 'report.html').read_text(encoding='utf-8'))
    # NB: The template takes everything as it is, so all text has to be escaped before
    return template.substitute(
        title=escape(title),
        created=escape(Column('').format_value(report.created)),
        version=escape(str(__version__)),
        problems=_make_problems(report.problems),
        tables='\n'.join(_make_table(table, base) for table in report.tables),
    )


def _make_problems(problems: list[Problem]) -> str:
    if not problems:
        return ''
    items = [f'  <li>{escape(str(problem.directory))}: {escape(problem.message)}</li>' for problem in problems]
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


def _make_table(table: ReportTable, base: Path | None) -> str:
    numbers = {column.name for column in table.columns if any(_is_number(row[column.name]) for row in table.rows)}
    headers = [f'  <th scope="col"{_make_class(c, numbers)}>{escape(c.header)}</th>' for c in table.columns]
    lines = [
        '<section>',
        f'<h2>{escape(table.job)}: {escape(table.name)}</h2>',
        '<table>',
        '<thead>',
        '<tr>',
        *headers,
        '</tr>',
        '</thead>',
        '<tbody>',
    ]
    for row in table.rows:
        cells = [f'  {_make_cell(column, row[column.name], numbers, base)}' for column in table.columns]
        lines += ['<tr>', *cells, '</tr>']
    return '\n'.join([*lines, '</tbody>', '</table>', '</section>'])


def _make_cell(column: Column, value: Any, numbers: set[str], base: Path | None) -> str:
    text = escape(column.format_value(value))
    if column.name == 'directory':
        # The header of its row. The whole path is shown when the mouse is over it
        short = escape(str(value if base is None else shorten_path(value, base)))
        return f'<th scope="row" title="{text}">{short}</th>'
    if column.name == 'status':
        return f'<td><span class="status {text}">{text}</span></td>'
    return f'<td{_make_class(column, numbers)}>{text}</td>'


def _make_class(column: Column, numbers: set[str]) -> str:
    return ' class="number"' if column.name in numbers else ''


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
