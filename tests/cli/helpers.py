from collections.abc import Sequence
import glob
import inspect
from pathlib import Path
import shlex
from typing import Any, NamedTuple, get_args

from click import unstyle
import typer
from typer.main import get_command
from typer.testing import CliRunner


class Run(NamedTuple):
    """What a run of a command gives, with its output as plain text."""

    exit_code: int
    output: str


def invoke(app: typer.Typer, *args: object) -> Run:
    """
    Run a command in a terminal that is wide enough not to break its help and messages into lines.

    Typer styles its output whenever ``GITHUB_ACTIONS`` is set, even if it is captured, so the styling is removed here.
    """
    result = CliRunner().invoke(app, [str(arg) for arg in args], env={'COLUMNS': '300', 'TERMINAL_WIDTH': '300'})
    return Run(result.exit_code, unstyle(result.output))


def find_mistake(app: typer.Typer, words: Sequence[str], args: str) -> str | None:
    """
    Parse a command line as typer does, with its checks of the values, but don't run the command. The paths in it are
    created in the current directory, so call it in a temporary one. Absolute paths are taken as
    relative to it.

    :param words: What calls the command, from ``walk_commands()``.
    :param args: The rest of the command line, as typed in a shell.
    :return: What typer would say is wrong with it. None if the command accepts it.
    """
    try:
        parse(app, words, args)
    except Exception as e:
        # Those that typer prints; their class is in its private copy of click
        if not hasattr(e, 'format_message'):
            raise
        return e.format_message()
    return None


def parse(app: typer.Typer, words: Sequence[str], args: str) -> None:
    command, parent = get_command(app), None
    for word in words[1:]:
        parent = typer.Context(command, info_name=words[0] if parent is None else command.name, parent=parent)
        command = command.commands[word]

    # First only which value belongs to which argument, to find the paths
    parser = command.make_parser(typer.Context(command, info_name=words[-1], parent=parent))
    typed = shlex.split(args)
    values, _, _ = parser.parse_args(list(typed))
    # From the signature, since typer's own types aren't the same in all of its versions
    for name, param in inspect.signature(command.callback, eval_str=True).parameters.items():
        if has_path(param.annotation):
            value = values.get(name)
            for path in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(path, str):
                    local = to_local(path)
                    create_path(local, is_file=getattr(param.default, 'file_okay', True))
                    typed = [replace_value(word, path, local) for word in typed]

    # A shell replaces patterns with the files, on Windows typer does
    expanded = [name for word in typed for name in sorted(glob.glob(word)) or [word]]
    command.make_context(words[-1], expanded, parent=parent)


def to_local(path: str) -> str:
    """An absolute path as one in the current directory, e.g. ``home/me`` for ``/home/me``. Others stay the same."""
    # NB: Not `is_absolute()`: on Windows, `/home/me` isn't, since it has no drive
    anchor = Path(path).anchor
    return Path(path).relative_to(anchor).as_posix() if anchor else path


def replace_value(word: str, old: str, new: str) -> str:
    """A word of a command line with another value, which can follow a flag, e.g. ``--output=/data``."""
    flag = word.removesuffix(old)
    return flag + new if word.endswith(old) and (not flag or flag.startswith('-')) else word


def has_path(annotation: Any) -> bool:
    """Whether a type is a path or made of them, e.g. ``list[Path]``."""
    return annotation is Path or any(has_path(arg) for arg in get_args(annotation))


def create_path(path: str, is_file: bool) -> None:
    created = Path(path.replace('*', '1'))
    assert not created.anchor and '..' not in created.parts, f'Not in the current directory: {path}'
    created.parent.mkdir(parents=True, exist_ok=True)
    if is_file and not created.is_dir():
        created.touch()
    else:
        created.mkdir(exist_ok=True)
