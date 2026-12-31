"""
What runs xtl's programs: each is a :class:`Script` in :mod:`xtl.cli.entry_points`. It finishes the help of its
commands, opens their logs, and in an installation without the extra that a program needs, it says what to install
instead of ending in a traceback. This module must not import any of the optional packages itself.
"""

from collections.abc import Callable, Iterator, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime
import errno
from importlib.metadata import requires
import inspect
import os
import re
import sys
from typing import Any, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from typer import Typer
    from typer.models import CommandInfo, TyperInfo

from xtl.cli.utilities import epilog
from xtl.cli.utilities.examples import get_examples
from xtl.cli.utilities.help import set_help_option
from xtl.shared.cli import Caller, ExitCode
from xtl.shared.cli.logging import CommandLog
from xtl.shared.dependencies import MissingDependencyError, missing_dependency_message
from xtl.shared.links import LINKS
from xtl_core.system.compatibility import OS_WINDOWS
from xtl_core.utils.encoding import replace_missing_characters
from xtl_core.utils.imports import import_object

# Import names of the optional packages that differ from their names on PyPI
_IMPORT_NAMES = {'python-dateutil': ['dateutil'], 'matplotlib': ['matplotlib', 'mpl_toolkits'], 'pyfai': ['pyFAI']}

HELP_OPTIONS = ('--help', '-h')
"""What prints the help of any command. No command may have another option with one of these names. Usage errors suggest
the first one"""


def _optional_packages() -> set[str]:
    """
    Import names of the packages that xtl's extras install.
    """
    packages = set()
    for requirement in requires('xtl') or []:
        if 'extra ==' in requirement:
            name = re.match(r'[\w.-]+', requirement)[0].lower()
            packages.update(_IMPORT_NAMES.get(name, [name]))
    return packages


def _group_name(group: 'TyperInfo') -> str | None:
    """
    The name of a group of commands: that given to ``add_typer()``, or else that of its own app. None if it has none.
    """
    # NB: A name that isn't set is a placeholder of typer's, which is false
    return group.name or group.typer_instance.info.name or None


def walk_commands(app: 'Typer', program: str) -> Iterator[tuple[tuple[str, ...], 'CommandInfo']]:
    """
    All commands of a program, also those in groups.

    :param app: The program's app.
    :param program: The program's name.
    :return: For each command, the words that call it, *e.g.* ``('xtl.diffraction', 'plot', '2d')``, and what typer
        knows about it.
    """
    from typer.main import get_command_name

    def walk(app: 'Typer', words: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], 'CommandInfo']]:
        for command in app.registered_commands:
            yield (*words, command.name or get_command_name(command.callback.__name__)), command
        for group in app.registered_groups:
            # Typer puts the commands of a group without a name in its parent
            name = _group_name(group)
            yield from walk(group.typer_instance, (*words, name) if name else words)

    if len(app.registered_commands) == 1 and not (
        app.registered_groups or app.registered_callback or app.info.callback
    ):
        # The program is the command
        yield (program,), app.registered_commands[0]
    else:
        yield from walk(app, (program,))


def find_command(app: Any, program: str, args: Sequence[str]) -> tuple[str, ...] | None:
    """
    Which command of a program runs with these arguments, before typer parses them.

    :param app: The program's app. One that isn't typer's, or None, has no commands that are known here.
    :param program: The program's name.
    :param args: What was typed after the program.
    :return: The words of the command after the program, *e.g.* ``('plot', '2d')``, as far as they are known: fewer if
        a word is wrong, and none if the program is the command. None if no command runs, but the program only prints
        its help or what the shell asks for when it completes a command.
    """
    options = args[: args.index('--')] if '--' in args else args
    if any(option in options for option in HELP_OPTIONS) or any(
        re.fullmatch(r'_.*_COMPLETE', name) for name in os.environ
    ):
        return None

    commands: set[tuple[str, ...]] = {()}
    if app is not None and _is_typer(app):
        commands = {words[1:] for words, _ in walk_commands(app, program)}

    found: tuple[str, ...] = ()
    for arg in args:
        if found in commands:
            return found
        longer = (*found, arg)
        if any(words[: len(longer)] == longer for words in commands):
            found = longer
        else:
            # A flag of the program or a group, or a mistake
            return found
    # Without a command, the program or group only prints its help
    return found if found in commands else None


def _is_typer(app: Any) -> bool:
    """
    Whether an app is typer's. `pdbapi` is made with click alone.
    """
    from typer import Typer

    return isinstance(app, Typer)


def _add_epilog(app: 'Typer') -> None:
    """
    End the help of an app, its groups and all its commands with xtl's epilog, except where they have their own.
    """
    app.info.epilog = app.info.epilog or epilog
    for command in app.registered_commands:
        command.epilog = command.epilog or epilog
    for group in app.registered_groups:
        _add_epilog(group.typer_instance)


def _add_short_help(app: 'Typer') -> None:
    """
    Let all commands of a program print their help with ``-h`` too. Typer only has ``--help``.
    """
    # Groups and commands take the names from the program that they are in. If the program is a single command, typer
    #  leaves out the program, so that the command needs them itself
    for info in (app.info, *(app.registered_commands if len(app.registered_commands) == 1 else ())):
        # NB: Settings that aren't set are a placeholder of typer's, with the default in its `value`
        settings = getattr(info.context_settings, 'value', info.context_settings) or {}
        info.context_settings = {'help_option_names': list(HELP_OPTIONS), **settings}


def _fill_links(text: str) -> str:
    """
    Replace the names of links in braces, *e.g.* ``{atsas:datcmp}``, with the links. Unknown names stay as they are.
    """

    def fill(match: re.Match) -> str:
        link = LINKS.get(match[1])
        return f'[magenta]{link.to_rich()}[/]' if link else match[0]

    return re.sub(r'\{([\w:.-]+)\}', fill, text)


def _finish_help(app: 'Typer', program: str) -> None:
    """
    Fill in the links in the help of all commands of a program, and write their examples below the description.
    """
    for words, command in walk_commands(app, program):
        text = command.help or inspect.getdoc(command.callback) or ''
        # Typer doesn't show what is after a form feed
        text = _fill_links(text.partition('\f')[0].rstrip())
        if command_examples := get_examples(command.callback):
            examples = _fill_links(command_examples.to_markup(' '.join(words)))
            if not text.endswith(examples):  # not twice, if the program is loaded again
                # NB: Typer joins the lines of the first paragraph, unless that starts with a backspace
                text = f'{text or chr(8)}\n\n{examples}'
        command.help = text or None


@dataclass(frozen=True)
class Script:
    """
    A program that is only imported when it runs.
    """

    name: str
    """Name of the program, as typed in the shell"""

    target: str
    """Import path of its app"""

    summary: str = ''
    """What it is for, in a few words, as in its own help. The help of ``xtl`` shows it without importing the program"""

    extra: Literal['extra', 'all'] | None = None
    """The extra of xtl that installs everything the program needs. None if it needs no extra."""

    becomes_last: bool = True
    """Whether the log of a command counts as the last one. Not for a program that is used to look at the others"""

    has_logs: bool = True
    """Whether its commands have logs. Not for a program that only prints something about xtl"""

    def load(self) -> Callable[..., Any]:
        """
        Import the program's app, and finish the help of its commands.
        """
        app = import_object(self.target)
        if _is_typer(app):
            _add_epilog(app)
            _finish_help(app, self.name)
            _add_short_help(app)
            set_help_option(app)
        return app

    def __call__(self) -> Any:
        """
        Run the program. If an optional package is missing, either when the program is imported or while it runs, print
        how to install it. Each command has a log (see :mod:`xtl.shared.cli.logging`), unless :attr:`has_logs` is off.

        :return: The exit code, for :func:`sys.exit`
        """
        replace_missing_characters()
        started, args = datetime.now().astimezone(), sys.argv[1:]
        app, error = None, None
        try:
            app = self.load()
        except Exception as e:
            error = e  # raised below, so that it is in the log

        command = find_command(app, self.name, args)
        if command is None or not self.has_logs:
            # Only prints something about the program
            return self._run(app, error)
        with CommandLog(Caller(self.name, command), args, started, becomes_last=self.becomes_last) as log:
            log.exit_code = self._run(app, error, log) or 0
            return log.exit_code

    def _run(self, app: Callable[..., Any] | None, error: Exception | None, log: CommandLog | None = None) -> Any:
        """
        Run the app.

        :param app: The app. None if it couldn't be imported.
        :param error: Why it couldn't be imported.
        :param log: The log of the command, if it has one.
        """
        try:
            if app is None:
                assert error is not None
                raise error
            # The program keeps its name if its file was renamed
            return app(prog_name=self.name)
        except ModuleNotFoundError as e:
            # The program's own extra: that of the missing package may not be enough for the rest of the program
            extra = self.extra or getattr(e, 'extra', None)
            # Any other missing module is a bug, which keeps its traceback
            if extra is None or not isinstance(e, MissingDependencyError) and e.name not in _optional_packages():
                raise
            message = missing_dependency_message(self.name, e.name, extra)
            print(message, file=sys.stderr)
            if log is not None:
                log.write(f'{message}\n')
            return ExitCode.REQUIREMENTS
        except (OSError, SystemExit) as e:
            if not _is_pipe_closed(e):
                raise
            _drop_output()
            if log is not None:
                log.stopped = 'the program that read the output has closed the pipe'
            return ExitCode.STOPPED


def _is_pipe_closed(error: BaseException) -> bool:
    """
    Whether a command ended because the program that its output is piped to has stopped reading, *e.g.* ``head``.

    :param error: What the command raised.
    """
    if isinstance(error, SystemExit):
        # On Linux and macOS, rich and typer have dealt with it already
        error = error.__context__
    if isinstance(error, BrokenPipeError):
        return True
    # On Windows it can be `Invalid argument`, which has many other causes: then what is left can't be written either
    if not OS_WINDOWS or not isinstance(error, OSError) or error.errno != errno.EINVAL or error.filename is not None:
        return False
    return any(not _can_flush(stream) for stream in (sys.stdout, sys.stderr))


def _can_flush(stream: Any) -> bool:
    try:
        stream.flush()
    except OSError:
        return False
    return True


def _drop_output() -> None:
    """
    Send what is still to be printed nowhere, if its pipe is closed. Otherwise Python tries again when it exits, and
    complains.
    """
    for stream in (sys.stdout, sys.stderr):
        if not _can_flush(stream):
            with contextlib.suppress(OSError, ValueError):  # not a real file, e.g. in tests
                os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())
