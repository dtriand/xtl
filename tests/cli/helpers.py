from collections.abc import Sequence
import glob
import inspect
from pathlib import Path
import re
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
    So are the links, which have other ids each time.
    """
    result = CliRunner().invoke(app, [str(arg) for arg in args], env={'COLUMNS': '300', 'TERMINAL_WIDTH': '300'})
    return Run(result.exit_code, to_plain(result.output))


def to_plain(output: str) -> str:
    """Output without colors, and with only the text of links."""
    return unstyle(re.sub(r'\x1b\]8;.*?\x1b\\', '', output))


def find_mistake(app: typer.Typer, words: Sequence[str], args: str) -> str | None:
    """
    Parse a command line as typer does, with its checks of the values, but don't run the command. The paths in it are
    created in the current directory, so call it in a temporary one.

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
    values, _, _ = parser.parse_args(shlex.split(args))
    # From the signature, since typer's own types aren't the same in all of its versions
    for name, param in inspect.signature(command.callback, eval_str=True).parameters.items():
        if has_path(param.annotation):
            value = values.get(name)
            for path in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(path, str):
                    create_path(path, is_file=getattr(param.default, 'file_okay', True))

    # A shell replaces patterns with the files, on Windows typer does
    expanded = [name for word in shlex.split(args) for name in sorted(glob.glob(word)) or [word]]
    command.make_context(words[-1], expanded, parent=parent)


def has_path(annotation: Any) -> bool:
    """Whether a type is a path or made of them, e.g. ``list[Path]``."""
    return annotation is Path or any(has_path(arg) for arg in get_args(annotation))


def create_path(path: str, is_file: bool) -> None:
    created = Path(path.replace('*', '1'))
    assert not created.is_absolute() and '..' not in created.parts, f'Not in the current directory: {path}'
    created.parent.mkdir(parents=True, exist_ok=True)
    if is_file and not created.is_dir():
        created.touch()
    else:
        created.mkdir(exist_ok=True)
