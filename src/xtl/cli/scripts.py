"""
Entry points of xtl's programs, each a :class:`Script`. They finish the help of their commands, and in an installation
without the extra that a program needs, they say what to install instead of ending in a traceback. This module must not
import any of the optional packages itself.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.metadata import requires
import inspect
import re
import sys
from typing import Any, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from typer import Typer
    from typer.models import CommandInfo, TyperInfo

from xtl.cli.utilities import epilog
from xtl.cli.utilities.examples import get_examples
from xtl.shared.dependencies import MissingDependencyError, missing_dependency_message
from xtl.shared.links import LINKS
from xtl_core.utils.imports import import_object

# Import names of the optional packages that differ from their names on PyPI
_IMPORT_NAMES = {'python-dateutil': ['dateutil'], 'matplotlib': ['matplotlib', 'mpl_toolkits'], 'pyfai': ['pyFAI']}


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


def _add_epilog(app: 'Typer') -> None:
    """
    End the help of an app, its groups and all its commands with xtl's epilog, except where they have their own.
    """
    app.info.epilog = app.info.epilog or epilog
    for command in app.registered_commands:
        command.epilog = command.epilog or epilog
    for group in app.registered_groups:
        _add_epilog(group.typer_instance)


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

    extra: Literal['extra', 'all'] | None = None
    """The extra of xtl that installs everything the program needs. None if it needs no extra."""

    def load(self) -> Callable[..., Any]:
        """
        Import the program's app, and finish the help of its commands.
        """
        app = import_object(self.target)
        from typer import Typer

        # `pdbapi` is made with click alone
        if isinstance(app, Typer):
            _add_epilog(app)
            _finish_help(app, self.name)
        return app

    def __call__(self) -> Any:
        """
        Run the program. If an optional package is missing, either when the program is imported or while it runs, print
        how to install it.

        :return: The exit code, for :func:`sys.exit`
        """
        try:
            # The program keeps its name if its file was renamed
            return self.load()(prog_name=self.name)
        except ModuleNotFoundError as e:
            # The program's own extra: that of the missing package may not be enough for the rest of the program
            extra = self.extra or getattr(e, 'extra', None)
            # Any other missing module is a bug, which keeps its traceback
            if extra is None or not isinstance(e, MissingDependencyError) and e.name not in _optional_packages():
                raise
            print(missing_dependency_message(self.name, e.name, extra), file=sys.stderr)
            return 1


autoproc = Script('xtl.autoproc', 'xtl.cli.autoproc.app', extra='extra')
config = Script('xtl.config', 'xtl.cli.config.app')
diffplot = Script('diffplot', 'xtl.cli.cli_diffplot.app', extra='all')
diffraction = Script('xtl.diffraction', 'xtl.cli.diffraction.app', extra='all')
difftegrate = Script('difftegrate', 'xtl.cli.cli_difftegrate.app', extra='all')
h5peek = Script('h5peek', 'xtl.cli.cli_h5peek.app', extra='all')
math = Script('xtl.math', 'xtl.cli.math.app')
nanobragg = Script('xtl.nanobragg', 'xtl.cli.nanobragg.app')
pdbapi = Script('pdbapi', 'xtl.cli.cli_pdbapi.cli_pdbapi', extra='extra')
saxs = Script('xtl.saxs', 'xtl.cli.saxs.app')
