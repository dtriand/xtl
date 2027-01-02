"""
How the program that runs was started.
"""

from collections.abc import Iterable
from pathlib import Path
import re
import sys

from xtl_core.system.compatibility import OS_WINDOWS

__all__ = ['get_command', 'get_current_directory', 'join_command']

_NOT_COMMANDS = ('', '-c', 'ipykernel_launcher.py')
"""What Python has as the name of the program when it's interactive, runs a piece of code, or is in a notebook"""


def get_command() -> list[str] | None:
    """
    The command that started the program: its name, without its directory, and its arguments. Worker processes of
    :mod:`multiprocessing` have that of the program that started them. None if there is no such command, *e.g.* in a
    notebook.
    """
    # NB: If Python is embedded in another program, there may be no `argv`
    program, *args = getattr(sys, 'argv', None) or ['']
    path = Path(program)
    if path.name in _NOT_COMMANDS:
        return None
    # With `python -m`, it's a file in the directory of the package
    name = path.parent.name if path.name == '__main__.py' else path.name
    return [re.sub(r'\.exe$', '', name, flags=re.IGNORECASE), *args]


def join_command(words: Iterable[str]) -> str:
    """
    A command as it can be typed in a shell of this system, with quotes where they are needed. If a flag and its value are
    one word, they are only around the value, as most people type it: ``--name="a b"``.

    :param words: The name of the program and its arguments, *e.g.* from :func:`get_command`.
    """
    return ' '.join(map(_quote, words))


def _quote(word: str) -> str:
    if match := re.fullmatch(r'(--?[a-zA-Z][\w-]*=)(.+)', word, flags=re.ASCII | re.DOTALL):
        flag, value = match.groups()
        return flag + _quote(value)
    if OS_WINDOWS:
        import subprocess

        return subprocess.list2cmdline([word])
    import shlex

    return shlex.quote(word)


def get_current_directory() -> Path | None:
    """
    The current directory, or None if there is none: on Linux and macOS, it can be deleted while a program is in it.
    """
    try:
        return Path.cwd()
    except OSError:
        return None
