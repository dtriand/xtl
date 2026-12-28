"""
The apps of programs and of groups of commands.
"""

import typer


def make_app(name: str, *apps: typer.Typer, help: str) -> typer.Typer:
    """
    An app for a program or a group of commands, with the options that all of them share: without arguments it prints its
    help, which may have rich's markup, and it doesn't offer to install the completion of commands.

    .. code-block:: python

        app = make_app('xtl.saxs', compare_app, subtract_app, help='Utilities for scattering data')

    :param name: The name, as typed in the shell.
    :param apps: The apps of its commands and groups, in the order of the help.
    :param help: What it is for.
    """
    app = typer.Typer(name=name, help=help, add_completion=False, rich_markup_mode='rich', no_args_is_help=True)
    for other in apps:
        app.add_typer(other)
    return app
