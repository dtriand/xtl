"""
A backup goes next to the file, as ``xtl.toml.bak``, or ``xtl.toml.bak.1`` and so on if there already is one. To undo the
command, rename it back to ``xtl.toml``. No other files or directories are deleted.

If no config file is left, XTL creates one with the default settings the next time it needs them (see
:ref:`config-locations`).
"""

import itertools
from pathlib import Path

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.utils.strings import count_noun


app = typer.Typer()


def _free_backup_path(file: Path) -> Path:
    """
    Where a backup of a file can go without replacing an older one.
    """
    names = itertools.chain([f'{file.name}.bak'], (f'{file.name}.bak.{i}' for i in itertools.count(1)))
    # Also not a broken link
    return next(path for path in map(file.with_name, names) if not path.exists() and not path.is_symlink())


@app.command(name='delete', short_help='Delete config files')
@examples(
    Example('--local', desc='The config file in the current directory'),
    Example('--user --global --yes', desc='Several at once, without a question'),
    Example('--all', desc='All config files that XTL looks for'),
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'No location was given (at least one of ``--env``, ``--local``, ``--user`` and ``--global`` is needed, or '
            '``--all``)',
            '``--env`` was given, but ``XTL_CONFIG`` is not set or is a directory',
        ],
        ExitCode.OUTPUT: 'At least one of the config files could not be deleted',
    }
)
@attach_console(verbose=False, yes=True, highlight=False)
def cli_config_delete(
    env: bool = typer.Option(False, '--env', help='Delete the config file that XTL_CONFIG points to'),
    local: bool = typer.Option(False, '--local', help='Delete the config file in the current directory'),
    user: bool = typer.Option(False, '--user', help='Delete your own config file, for all your projects'),
    global_: bool = typer.Option(False, '--global', help='Delete the config file for all users of this installation'),
    all_: bool = typer.Option(False, '--all', help='Delete the config files in all of these locations'),
    backup: bool = typer.Option(True, '--backup/--no-backup', help='Keep a copy next to the file, as <name>.bak'),
    *,
    console: ConsoleIO,
):
    """
    Delete the config files in one or more locations. It shows which files they are, asks before it deletes them, and
    keeps a backup of each.
    """
    from xtl.cli.config.create import _target_path
    from xtl.config.files import get_active, get_locations

    flags = {'env': env, 'local': local, 'user': user, 'global': global_}
    paths = {name: _target_path(name) for name, is_given in flags.items() if is_given}
    if all_:
        paths = {location.name: location.path for location in get_locations()}
    elif not paths:
        raise typer.BadParameter('Which config file? Use at least one of --env, --local, --user and --global, or --all')

    # XTL_CONFIG can point to one of the others. Not resolved, so that a link is deleted instead of its target
    files: dict[Path, str] = {}
    for name, path in paths.items():
        path = path.absolute()
        if not path.is_file():
            if flags[name]:
                console.print_plain(f'There is no {name} config: {path}')
        elif not any(path.samefile(other) for other in files):
            files[path] = name
    if not files:
        console.print_plain('Nothing to delete')
        return

    active = get_active()
    for path, name in files.items():
        is_active = active is not None and path.samefile(active.path)
        console.print_plain(f'{name}: {path}{" (active)" if is_active else ""}')
    question = f'Delete {count_noun(len(files), "config file")}'
    console.confirm_or_exit(f'{question}?' if backup else f'{question} without a backup?')

    failed = False
    for path, name in files.items():
        try:
            if backup:
                copy = _free_backup_path(path)
                path.rename(copy)
                console.print_plain(f'Deleted the {name} config, its backup is: {copy}')
            else:
                path.unlink()
                console.print_plain(f'Deleted the {name} config: {path}')
        except OSError as e:
            failed = True
            console.print_plain(f'Error: Could not delete the {name} config: {e}', style='red', stderr=True)

    # What is used from now on
    active = get_active()
    if active is None:
        console.print_plain('No config file is left, XTL will create one with the default settings when it needs it')
    else:
        console.print_plain(f'The active config is the {active.name} one: {active.path}')
    if failed:
        raise typer.Exit(ExitCode.OUTPUT)
