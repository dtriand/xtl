"""
With one or more names, it asks before it deletes anything, unless ``--yes`` is given.

Temporary files and logs are only deleted if they weren't changed for a day, so that those of running commands and of
today's problems stay. ``--older-than`` changes that, also for the cache, *e.g.* ``30min``, ``12h``, ``7d`` or ``2w``. A
directory is as new as the newest file in it. Don't use ``--all`` while other XTL commands are running, since it also
deletes their logs and temporary files.

Nothing in a directory from ``XTL_TEMP_DIR`` that isn't from XTL is deleted. See :doc:`/configuration/directories` for
where all of these are.
"""

from collections.abc import Iterable
from pathlib import Path
import shutil
import stat
import time
from typing import NamedTuple

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared import environment
from xtl.shared.cli import ExitCode
from xtl.shared.cli.log_files import find_logs
from xtl.shared.cli.logging import LAST_LOG, current_log
from xtl.shared.directories import XTL_CACHE_DIR, XTL_CONFIG_DIR, XTL_STATE_DIR, XTL_TEMP_DIR, create_temp_dir
from xtl.tui.console import ConsoleIO
from xtl_core.system.compatibility.py310 import StrEnum
from xtl_core.system.os import is_owned_by_user
from xtl_core.utils.paths import directory_size, last_changed
from xtl_core.utils.strings import count_noun, parse_duration


app = typer.Typer()


class Target(StrEnum):
    """
    What can be deleted.
    """

    CACHE = 'cache'
    TEMP = 'temp'
    LOGS = 'logs'


DEFAULT_AGES = {Target.CACHE: '0s', Target.TEMP: '1d', Target.LOGS: '1d'}
"""How old something has to be without ``--older-than``. What is newer may still be in use, except for the cache"""


class Item(NamedTuple):
    """
    A file or directory to delete.
    """

    path: Path
    size: int


@app.command(name='clean', short_help='Delete old logs, temporary files and the cache')
@examples(
    Example('', desc='Show what can be deleted'),
    Example('temp', 'cache temp logs', desc='Delete it, after a question'),
    Example('logs --older-than 7d --yes', desc='Keep the logs of the last week, without a question'),
    Example('temp --all', desc='Delete all temporary files, also those of today'),
)
@exit_codes(
    {
        ExitCode.OUTPUT: [
            'Some files or directories could not be deleted (all others were)',
            'Nothing was deleted, because the settings or logs are in the same directory as the cache or temporary '
            'files',
            'Nothing was deleted, because other users have access to the directory with the temporary files',
        ]
    }
)
@attach_console(yes=True, highlight=False)
def cli_admin_clean(
    targets: list[Target] | None = typer.Argument(
        None, metavar='[cache|temp|logs]...', help='What to delete. Without it, nothing is deleted'
    ),
    older_than: str | None = typer.Option(
        None,
        '--older-than',
        metavar='AGE',
        show_default=', '.join(f'{age} for {target}' for target, age in DEFAULT_AGES.items()),
        help='Only what was not changed for this long, e.g. [b]12h[/b] or [b]7d[/b]',
    ),
    any_age: bool = typer.Option(
        False, '--all', help='Also what may still be in use, the same as [b]--older-than 0s[/b]'
    ),
    *,
    console: ConsoleIO,
):
    """
    Clean up XTL's cache, temporary files and logs. It shows how much space they take up, and asks before it deletes
    anything. With [b]--all[/b], it deletes everything, even files (like logs) that may be still in use.

    Settings ([b]xtl.toml[/b]) and job directories outside XTL's temporary directory are never deleted.
    """
    if console.assume_yes and not targets:
        raise typer.BadParameter(f'What should be deleted? Name at least one of {", ".join(Target)}')
    if any_age and older_than is not None:
        raise typer.BadParameter('Use only one of --all and --older-than')
    ages = dict(DEFAULT_AGES)
    if any_age:
        ages = dict.fromkeys(Target, '0s')
    elif older_than is not None:
        try:
            parse_duration(older_than)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint='--older-than') from e
        ages = dict.fromkeys(Target, older_than)

    try:
        # In the same order, each once
        found = {
            target: _find_items(target, parse_duration(ages[target]))
            for target in Target
            if not targets or target in targets
        }
    except PermissionError as e:
        console.print_plain(f'Error: {e}', style='error', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e

    _print_items(found, ages, console)
    items = [item for items in found.values() for item in items]
    if not items:
        console.print_plain('Nothing to delete')
        return
    if not targets:
        words = [str(console.caller), *(target.value for target in found if found[target])]
        if any_age:
            words.append('--all')
        elif older_than is not None:
            words += ['--older-than', older_than.replace(' ', '')]
        console.print_plain(f'To delete: {" ".join(words)}', style='muted')
        return

    console.confirm_or_exit(f'Delete {_describe(items)}?')
    deleted = []
    for item in items:
        try:
            _delete(item.path)
            deleted.append(item)
        except OSError as e:
            console.print_plain(f'Error: Could not delete {item.path}: {e}', style='error', stderr=True)
    if Target.LOGS in found:
        _forget_last_log()
    console.print_plain(f'Deleted {_describe(deleted)}')
    if len(deleted) < len(items):
        raise typer.Exit(ExitCode.OUTPUT)


def _find_items(target: Target, age: float) -> list[Item]:
    """
    What there is to delete.

    :param target: What to look for.
    :param age: How long it must not have been changed, in seconds.
    :raises PermissionError: If its directory isn't safe to delete from.
    """
    items = []
    for path in _find_paths(target):
        try:
            # On a network drive, the clock can be ahead, so any age includes what is from the future
            if not age or time.time() - last_changed(path) >= age:
                info = path.lstat()
                items.append(Item(path, directory_size(path) if stat.S_ISDIR(info.st_mode) else info.st_size))
        except OSError:
            continue  # e.g. deleted in the meantime
    return items


def _find_paths(target: Target) -> Iterable[Path]:
    if target is Target.LOGS:
        # Only what has the name of a log, since programs also save results next to them
        running = current_log()
        return [log.path for log in find_logs() if running is None or log.path != running.path]

    directory = XTL_CACHE_DIR if target is Target.CACHE else XTL_TEMP_DIR
    if not directory.path.is_dir():
        return []
    # Variables such as XDG_CACHE_HOME can put several directories in one place
    kept = {XTL_CONFIG_DIR.path.resolve(), XTL_STATE_DIR.path.resolve()}
    if directory.path.resolve() in kept:
        raise PermissionError(f'{directory.path} also has the settings or logs, so nothing is deleted there')
    if target is Target.TEMP and not environment.XTL_TEMP_DIR.is_set:
        # Refuses one that another user has made, e.g. as a link to somewhere else
        create_temp_dir()
    paths = [path for path in directory.contents() if not any(path.resolve() in (d, *d.parents) for d in kept)]
    return [path for path in paths if is_owned_by_user(path)] if target is Target.TEMP else paths


def _print_items(found: dict[Target, list[Item]], ages: dict[Target, str], console: ConsoleIO) -> None:
    from rich.markup import escape
    from rich.table import Table

    directories = {Target.CACHE: XTL_CACHE_DIR, Target.TEMP: XTL_TEMP_DIR, Target.LOGS: XTL_STATE_DIR}
    table = Table(box=None, pad_edge=False)
    table.add_column('Name', no_wrap=True)
    table.add_column('Older than', no_wrap=True)
    table.add_column('Number', justify='right', no_wrap=True)
    table.add_column('Size', justify='right', no_wrap=True)
    table.add_column('Directory', overflow='fold')
    for target, items in found.items():
        age = ages[target] if parse_duration(ages[target]) else '[muted]any age[/]'
        size = _format_size(sum(item.size for item in items))
        table.add_row(target.value, age, str(len(items)), size, escape(str(directories[target].path)))
    console.print_table(table)
    if console.verbose:
        for items in found.values():
            for item in items:
                console.print_plain(str(item.path), style='muted')


def _describe(items: list[Item]) -> str:
    """How many items there are and their size, *e.g.* ``3 items (1.2 MB)``."""
    return f'{count_noun(len(items), "item")} ({_format_size(sum(item.size for item in items))})'


def _format_size(size: int) -> str:
    from xtl.math import si_units

    return si_units(size, suffix='B', base=1024, digits=1)


def _delete(path: Path) -> None:
    """
    Delete a file, or a directory with all that is in it. Of a link, only the link itself.
    """
    if stat.S_ISDIR(path.lstat().st_mode):
        shutil.rmtree(path)
    else:
        path.unlink()


def _forget_last_log() -> None:
    """
    Delete the file with the path of the last log, if that log isn't there anymore.
    """
    last = XTL_STATE_DIR.subdir(LAST_LOG)
    try:
        if not Path(last.read_text(encoding='utf-8').removesuffix('\n')).exists():
            last.unlink()
    except OSError:
        pass  # There is none
