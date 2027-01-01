"""
Shows and writes reports of recorded runs.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from xtl.jobs.provenance import Report
from xtl.jobs.provenance.html_report import make_html
from xtl.jobs.provenance.reports import ReportTable
from xtl.jobs.provenance.runs import RUNS
from xtl.tui.console import ConsoleIO
from xtl_core.utils.paths import shorten_path

STATUS_STYLES = {
    'completed': 'success',
    'partial': 'warning',
    'failed': 'error',
    'cancelled': 'warning',
    'unfinished': 'warning',
}


def to_csv(table: ReportTable) -> str:
    """A table as CSV, with the values as they are."""
    return str(table.to_table().to_csv())


FORMATS: dict[str, Callable[[Report], str]] = {
    '.json': lambda report: report.to_json() + '\n',
    '.html': make_html,
}
"""What makes the text of a file that has the whole report, by its extension"""

EXTENSIONS = ('.csv', *FORMATS)
"""The extensions of all files that can be written"""


def make_files(report: Report, paths: Sequence[Path]) -> dict[Path, str]:
    """
    The text of each file to write. CSV has only one table in a file, so the table of the runs gets the name that was
    given, and the others have their own name at the end, *e.g.* ``summary_sweeps.csv``.

    :param report: The report. For CSV, only of one type of job.
    :param paths: The files. Their extensions are the formats.
    :raises ValueError: If two tables would go to the same file.
    """
    files: dict[Path, str] = {}
    for path in dict.fromkeys(paths):
        if path.suffix.lower() in FORMATS:
            new = {path: FORMATS[path.suffix.lower()](report)}
        else:
            # A single table that was picked has the name that was given, too
            is_first = [table.name == RUNS or len(report.tables) == 1 for table in report.tables]
            new = {
                path if first else path.with_stem(f'{path.stem}_{table.name}'): to_csv(table)
                for table, first in zip(report.tables, is_first)
            }
        if clashes := files.keys() & new.keys():
            raise ValueError(f'Several tables would go to the same file: {min(clashes)}')
        files |= new
    return files


def print_table(console: ConsoleIO, table: ReportTable, base: Path | None) -> None:
    """
    Print the most important columns of a table, and the errors of the runs below it.

    :param console: The console.
    :param table: The table.
    :param base: The directory that the paths of the runs are relative to, None to show all of them.
    """
    from rich.table import Table
    from rich.text import Text

    def shorten(directory: Path) -> str:
        return str(directory if base is None else shorten_path(directory, base))

    columns = [column for column in table.columns if column.is_key] or table.columns
    grid = Table(box=None, pad_edge=False)
    for column in columns:
        is_number = any(isinstance(row[column.name], (int, float)) for row in table.rows)
        grid.add_column(
            Text(column.header),
            justify='right' if is_number else 'left',
            # Only paths can be broken into lines anywhere
            overflow='fold' if column.name == 'directory' else 'ellipsis',
            no_wrap=column.name in ('status', 'started', 'duration'),
        )
    for row in table.rows:
        cells = []
        for column in columns:
            value = row[column.name]
            if column.name == 'directory':
                cells.append(Text(shorten(value)))
            else:
                style = STATUS_STYLES.get(value, '') if column.name == 'status' else ''
                cells.append(Text(column.format_value(value), style=style))
        grid.add_row(*cells)
    console.print_table(grid)

    if messages := [(row['directory'], row['message'], row['status']) for row in table.rows if row.get('message')]:
        console.print()
        for directory, message, status in messages:
            # Only the first line, since some errors have the output of a program
            line = message.strip().partition('\n')[0]
            console.print_plain(f'{shorten(directory)}: {line}', style=STATUS_STYLES.get(status))
