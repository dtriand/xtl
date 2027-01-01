"""
Finds recorded runs from what the user typed: paths, or the command that started them.
"""

from collections.abc import Sequence
import contextlib
from pathlib import Path
import re

from xtl.jobs.provenance import RECORD_NAME, JobRun
from xtl.shared.cli import Caller
from xtl.shared.directories import XTL_STATE_DIR
from xtl.tui.pools.runs import RunList
from xtl_core.containers.tables import Table
from xtl_core.utils.paths import absolute_path, has_extension, path_exists

# See `xtl.tui.pools.runs.RunList`. The first number is that of commands that started in the same second, the second one
#  that of lists with the same name, e.g. from several computers
_FILE_NAME = re.compile(r'(?P<slug>.+)_(?P<time>\d{8}-\d{6})(?:_(?P<number>\d+))?_runs(?:_(?P<copy>\d+))?\.csv')


class InputError(Exception):
    """A file or directory that runs can't be read from."""


def find_run_lists(*words: str) -> list[Path]:
    """
    The lists of runs that commands wrote, the newest first.

    :param words: The program and the command, as they are typed, *e.g.* ``'xtl.autoproc', 'process'`` (default: all).
    """
    found = []
    for directory in XTL_STATE_DIR.contents():
        if words and directory.name != words[0]:
            continue
        with contextlib.suppress(OSError):  # not a directory, or not readable
            for path in directory.iterdir():
                match = _FILE_NAME.fullmatch(path.name)
                if match and (len(words) < 2 or match['slug'] == Caller(words[0], tuple(words[1:])).slug):
                    found.append((match['time'], int(match['number'] or 1), int(match['copy'] or 1), path))
    return [path for *_, path in sorted(found, reverse=True)]


def read_run_list(file: Path) -> list[Path]:
    """
    The job directories in a list of runs, each once, in their order. Only the column ``job_dir`` is read.

    :param file: The CSV file. Its header may start with ``#``.
    :raises InputError: If it isn't such a list.
    """
    try:
        # The first line may also have a byte order mark, from Excel
        table = Table.from_csv(file, header_line=0, encoding='utf-8-sig')
        headers = [header.strip().lstrip('#').strip() for header in table.headers]
        if RunList.COLUMN not in headers:
            raise InputError(f'Not a list of runs, since it has no column {RunList.COLUMN}: {file}')
        directories = table.get_col(headers.index(RunList.COLUMN)) if table.no_rows else []
    except (OSError, ValueError) as e:
        raise InputError(f'Could not read the list of runs {file}: {e}') from e
    return list(dict.fromkeys(absolute_path(directory) for directory in directories if directory.strip()))


def find_runs(paths: Sequence[Path]) -> list[Path]:
    """
    The job directories of the runs in some paths, each once. Those from lists of runs may not exist anymore.

    :param paths: Run directories, directories that have some at any depth, lists of runs, or records.
    :raises InputError: If a path doesn't exist, or is something else.
    """
    found: list[Path] = []
    for path in paths:
        if not path_exists(path):
            raise InputError(f'No such file or directory: {path}')
        if path.is_dir():
            found += JobRun.find(path)
        elif path.name == RECORD_NAME:
            found.append(absolute_path(path).parent)
        elif has_extension(path, '.csv'):
            found += read_run_list(path)
        else:
            raise InputError(f'Neither a directory nor a list of runs (.csv): {path}')
    return list(dict.fromkeys(found))
