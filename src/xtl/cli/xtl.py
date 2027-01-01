"""
The ``xtl`` command, whose help lists all of xtl's programs. It imports none of them, so that it is quick, and works
without the extras that some of them need.
"""

from copy import copy
from typing import Annotated, Any

import typer
from typer.core import TyperCommand, TyperGroup

from xtl import __version__
from xtl.cli import entry_points
from xtl.cli.utilities.scripts import Script
from xtl.cli.utilities.typer_internals import has_own_look
from xtl.shared.cli import CLIGroup


def get_programs() -> dict[str, str]:
    """
    The names of all programs except ``xtl`` itself, and what each is for. Sorted by name, without the ``xtl.`` that only
    some of them start with.
    """
    programs = {script.name: script.summary for script in vars(entry_points).values() if isinstance(script, Script)}
    del programs[entry_points.xtl.name]
    # Not a script, since all its arguments are for Python
    programs['xtl-python'] = 'The Python that XTL is installed with'
    return dict(sorted(programs.items(), key=lambda program: program[0].removeprefix('xtl.')))


class ProgramList(TyperGroup):
    """
    A group without commands, whose help lists xtl's programs in their place.
    """

    def format_help(self, ctx: Any, formatter: Any) -> None:
        # In a copy, so that the programs can't be called as commands of this group
        listed = copy(self)
        listed.commands = {
            name: TyperCommand(name, help=summary, rich_help_panel='Programs')
            for name, summary in get_programs().items()
        }
        if listed.help and not has_own_look():
            # Otherwise the version is above it already
            listed.help = listed.help.replace('\n', f' (v{__version__})\n', 1)
        TyperGroup.format_help(listed, ctx, formatter)


app = typer.Typer(
    name='xtl',
    cls=ProgramList,
    help=f'{entry_points.xtl.summary}\n\n'
    'Each program has its own help, [i]e.g.[/i] [bold][primary]xtl.config --help[/][/]',
    subcommand_metavar='',  # there are none to call
    add_completion=False,
    rich_markup_mode='rich',
    no_args_is_help=True,
)


def _print_version(is_given: bool) -> None:
    if is_given:
        typer.echo(f'XTL {__version__}')
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            '--version',
            help='Show the version and exit',
            callback=_print_version,
            is_eager=True,
            show_default=False,
            rich_help_panel=CLIGroup.HELP,
        ),
    ] = False,
) -> None:
    # Typer needs a function for the options of a group
    pass
