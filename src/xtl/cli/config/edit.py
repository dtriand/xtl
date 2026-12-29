"""
The file is opened in the program from the environment variable ``VISUAL`` or ``EDITOR``, or else in Notepad on Windows,
and in the first of ``nano``, ``vim`` and ``vi`` that is installed on other systems. An editor with a window of its own
has to be told to wait until the file is closed:

.. set-env:: EDITOR "code --wait"
   :windows: code --wait

See :ref:`env-editor` for the values for other editors, and how to set them permanently.

The editor gets a copy, so the file itself always stays valid. Once the editor is closed, the copy is checked: if it has
errors, you can go back to fix them. The command then shows what changed and asks whether to save it. The old file is
kept as ``xtl.toml.bak``, or ``xtl.toml.bak.1`` and so on if there already is one.

A file from an older version of XTL is upgraded first, as with ``xtl.config upgrade``. This is also only saved with your
changes.
"""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING
import uuid

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.system.compatibility import OS_WINDOWS

if TYPE_CHECKING:
    from xtl.config.editing import ConfigFile


app = typer.Typer()


@app.command(name='edit', short_help='Edit a config file')
@examples(
    Example('', desc='The active config file'),
    Example('--user', desc='Your own config file, for all your projects'),
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'More than one location was given',
            'There is no config file to edit (use ``xtl.config create`` to make one)',
            'The command does not run in an interactive terminal',
        ],
        ExitCode.INPUT: 'The config file could not be read',
        ExitCode.OUTPUT: [
            'The config file could not be written',
            'Something else changed the config file while you edited it',
        ],
        ExitCode.REQUIREMENTS: 'The editor could not be started, or ended with an error',
        ExitCode.STOPPED: 'You discarded the changes',
    }
)
@attach_console(verbose=False, highlight=False)
def cli_config_edit(
    env: bool = typer.Option(False, '--env', help='Edit the config file that XTL_CONFIG points to'),
    local: bool = typer.Option(False, '--local', help='Edit the config file in the current directory'),
    user: bool = typer.Option(False, '--user', help='Edit your own config file, for all your projects'),
    global_: bool = typer.Option(False, '--global', help='Edit the config file for all users of this installation'),
    *,
    console: ConsoleIO,
):
    """
    Edit the active config file, or that of a location, in your text editor. It is checked before it is saved, and a
    backup of the old one is kept.
    """
    name, path = _find_file({'env': env, 'local': local, 'user': user, 'global': global_}, console)
    if not sys.stdin.isatty():
        console.print_plain('Error: Not an interactive terminal, so nothing can be edited', style='red', stderr=True)
        raise typer.Exit(ExitCode.USAGE)

    from xtl.config.editing import ConfigFile

    try:
        file = ConfigFile(path)
    except (OSError, ValueError) as e:
        console.print_plain(f'Error: Could not read the {name} config: {e}', style='red', stderr=True)
        raise typer.Exit(ExitCode.INPUT) from e
    try:
        file.check_writable()
    except PermissionError as e:
        console.print_plain(f'Error: {e}', style='red', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e

    console.print_plain(f'Editing the {name} config: {file.path}')
    _edit_text(file, console)


def _find_file(flags: dict[str, bool], console: ConsoleIO) -> tuple[str, Path]:
    """
    The name of the location to edit, and the file there.
    """
    from xtl.cli.config.create import _target_path
    from xtl.config.files import get_active

    names = [name for name, is_given in flags.items() if is_given]
    if len(names) > 1:
        raise typer.BadParameter('Use only one of --env, --local, --user and --global')
    if names:
        name, path = names[0], _target_path(names[0]).absolute()
        if path.is_file():
            return name, path
        message = f'There is no {name} config: {path}\nCreate one with: xtl.config create --{name}'
    else:
        active = get_active()
        if active is not None:
            return active.name, active.path
        message = 'No config file found\nCreate one with: xtl.config create'
    console.print_plain(f'Error: {message}', style='red', stderr=True)
    raise typer.Exit(ExitCode.USAGE)


def _find_editor() -> str:
    """
    The command that opens the user's editor.
    """
    if editor := os.environ.get('VISUAL') or os.environ.get('EDITOR'):
        return editor
    if OS_WINDOWS:
        return 'notepad'
    return next((editor for editor in ('nano', 'vim') if shutil.which(editor)), 'vi')


def _split_command(command: str) -> list[str]:
    """
    Split the command of an editor into its program, with the full path, and its arguments.

    :raises ValueError: If the program isn't found, or a quote isn't closed.
    """
    if program := shutil.which(command):
        # A path without quotes, which may have spaces
        return [program]
    if OS_WINDOWS:
        # Otherwise, the backslashes of a path would be removed
        parts = [
            part[1:-1] if len(part) > 1 and part[0] == part[-1] and part[0] in '"\'' else part
            for part in shlex.split(command, posix=False)
        ]
    else:
        parts = shlex.split(command)
    # On Windows, only the full path starts programs that are scripts, e.g. code.cmd
    program = shutil.which(parts[0]) if parts else None
    if program is None:
        raise ValueError('Program not found')
    return [program, *parts[1:]]


def _open_editor(path: Path, console: ConsoleIO) -> None:
    """
    Open a file in the user's editor, and wait until it is closed.
    """
    editor = _find_editor()
    try:
        return_code = subprocess.call([*_split_command(editor), str(path)])
        problem = f'It ended with exit code {return_code}' if return_code else None
    except (OSError, ValueError) as e:
        problem = str(e)
    if problem:
        message = (
            f'Error: Could not edit the file with {editor}: {problem}\n'
            f'Set the environment variable EDITOR to use another editor'
        )
        console.print_plain(message, style='red', stderr=True)
        raise typer.Exit(ExitCode.REQUIREMENTS)


def _edit_text(file: 'ConfigFile', console: ConsoleIO) -> None:
    """
    Edit a copy of a file in the user's editor until it is valid, and save it.
    """
    from xtl.shared.directories import create_temp_dir

    # The name of a job directory, which `xtl.admin clean` knows; only the current user has access to it
    directory = create_temp_dir() / f'xtl_config_edit_{uuid.uuid4().hex}'
    directory.mkdir(mode=0o700)
    draft = directory / 'xtl.toml'
    text = file.upgrade(file.text)
    if text != file.text:
        console.print_plain('It is from an older version of XTL and was upgraded in the copy that you edit')
    draft.write_bytes(text.encode('utf-8'))
    is_done = False
    try:
        while True:
            _open_editor(draft, console)
            is_valid, text = _read_draft(draft, text, console)
            if is_valid:
                break
            if not console.confirm('Edit it again? Otherwise, the changes are discarded', default=True):
                is_done = True
                raise typer.Exit(ExitCode.STOPPED)

        text = file.upgrade(text)
        changes = file.diff(text)
        if text == file.text:
            console.print_plain('Nothing was changed')
            if os.environ.get('VISUAL') or os.environ.get('EDITOR'):
                hint = 'If the editor is still open, it needs a flag to wait, e.g. code --wait'
                console.print_plain(hint, style='dim')
            is_done = True
            return
        _print_diff(changes, console)
        if not console.confirm('Save the changes?', default=True):
            is_done = True
            raise typer.Exit(ExitCode.STOPPED)
        _save(file, text, console)
        is_done = True
    finally:
        # Whatever went wrong, what the user wrote isn't lost
        if is_done or not draft.is_file() or draft.read_bytes() == file.text.encode('utf-8'):
            shutil.rmtree(directory, ignore_errors=True)
        else:
            console.print_plain(f'Your changes are in: {draft}', stderr=True)


def _read_draft(draft: Path, text: str, console: ConsoleIO) -> tuple[bool, str]:
    """
    Read what the editor has saved, and print what is wrong with it.

    :param draft: The copy.
    :param text: What was in it before.
    :return: Whether it is valid, and its text.
    """
    from xtl.config.settings import XTLSettings

    try:
        # Some editors on Windows add a mark at the start, which isn't valid in TOML
        text = draft.read_bytes().decode('utf-8-sig')
    except (OSError, ValueError) as e:
        errors, warnings = [f'Could not read what the editor saved: {e}'], []
    else:
        errors, warnings = XTLSettings.check_text(text)
    for error in errors:
        console.print_plain(f'Error: {error}', style='red', stderr=True)
    for warning in warnings:
        console.print_plain(f'Warning: {warning}', style='yellow', stderr=True)
    return not errors, text


def _print_diff(lines: list[str], console: ConsoleIO) -> None:
    for line in lines:
        is_header = line.startswith(('---', '+++'))
        style = 'bold' if is_header else {'+': 'green', '-': 'red', '@': 'cyan'}.get(line[:1])
        console.print_plain(line, style=style)


def _save(file: 'ConfigFile', text: str, console: ConsoleIO) -> None:
    """
    Save the text, or say why it isn't possible.
    """
    from xtl.config.editing import ConfigChangedError

    try:
        backup = file.save(text)
    except (OSError, ConfigChangedError) as e:
        console.print_plain(f'Error: Could not save the config: {e}', style='red', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e
    console.print_plain(f'Saved: {file.path}\nBackup: {backup}')
