"""
How the help of xtl's programs looks, where typer has no setting for it.
"""

from collections.abc import Callable
from functools import cache
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from typer import Typer

from xtl.shared.cli import CLIGroup

HELP_TEXT = 'Show this message and exit'
"""What the help says about ``--help``."""


def set_help_option(app: 'Typer') -> None:
    """
    Show ``--help`` with :data:`HELP_TEXT` and in a group of its own, for a program, its groups and all its commands.

    Typer prints the groups of flags in the order of their first flags, and adds ``--help`` after all others. So the
    group is the last one, unless a command has a flag in it too.

    :param app: The program's app.
    """
    _set_classes(app, _change_help_option)


def _set_classes(app: 'Typer', change: Callable[[type], type]) -> None:
    """
    Change the classes that typer makes the groups and commands of an app from.

    :param app: The app.
    :param change: Makes the new class from the one before, which can be an app's own.
    """
    from typer.core import TyperCommand, TyperGroup

    # NB: A class that isn't set is None, or a placeholder of typer's with the default in its `value`
    app.info.cls = change(getattr(app.info.cls, 'value', app.info.cls) or TyperGroup)
    for command in app.registered_commands:
        command.cls = change(getattr(command.cls, 'value', command.cls) or TyperCommand)
    for group in app.registered_groups:
        _set_classes(group.typer_instance, change)


@cache
def _change_help_option(base: type) -> type:
    """
    A class of groups or commands with xtl's ``--help``.

    :param base: The class to change.
    """
    if hasattr(base, 'has_own_help_option'):
        return base  # the program was loaded before

    class WithHelpOption(base):
        has_own_help_option = True

        def get_help_option(self, ctx: Any) -> Any:
            # None for a command without this option
            if (option := super().get_help_option(ctx)) is not None:
                option.help = HELP_TEXT
                option.rich_help_panel = CLIGroup.HELP
            return option

    return WithHelpOption
