"""
How the help and the usage errors of xtl's programs look, where typer has no setting for it.

Typer prints them itself, with colors that are constants of ``typer.rich_utils``. So that they have xtl's styles too,
:func:`style_typer` changes that module, but only once there is something to print, since it takes time to load. By
default, they look as typer makes them; with ``cli.terminal.style = "xtl"``, they have xtl's colors, and titles instead
of frames.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from functools import cache
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console, RenderableType
    from typer import Typer

from xtl.shared.cli import CLIGroup
from xtl.tui.styles import Styles, fit_styles, make_theme
from xtl.tui.terminal import get_look

HELP_TEXT = 'Show this message and exit'
"""What the help says about ``--help``."""


def set_up_help(app: 'Typer') -> None:
    """
    Print the help and the usage errors of a program, its groups and all its commands in xtl's way.

    :param app: The program's app.
    """
    from typer.core import TyperCommand, TyperGroup

    # NB: A class that isn't set is None, or a placeholder of typer's with the default in its `value`
    app.info.cls = _add_help(getattr(app.info.cls, 'value', app.info.cls) or TyperGroup)
    for command in app.registered_commands:
        command.cls = _add_help(getattr(command.cls, 'value', command.cls) or TyperCommand)
    for group in app.registered_groups:
        set_up_help(group.typer_instance)


@cache
def _add_help(base: type) -> type:
    """
    A class of groups or commands with xtl's help.

    :param base: The class before, which can be an app's own.
    """
    if hasattr(base, 'has_xtl_help'):
        return base  # the program was loaded before

    class WithHelp(base):
        has_xtl_help = True

        def get_help_option(self, ctx: Any) -> Any:
            """
            ``--help`` with :data:`HELP_TEXT`, and in a group of its own.

            Typer prints the groups of flags in the order of their first flags, and adds ``--help`` after all others. So
            the group is the last one, unless a command has a flag in it too.
            """
            # None for a command without this option
            if (option := super().get_help_option(ctx)) is not None:
                option.help = HELP_TEXT
                option.rich_help_panel = CLIGroup.HELP
            return option

        def get_usage(self, ctx: Any) -> str:
            usage = super().get_usage(ctx)
            if get_look().style != 'xtl':
                return usage
            # With a title, like all else in the help
            lines = usage.removeprefix('Usage: ').splitlines()
            return '\n'.join(['USAGE', *(f'  {line.strip()}' for line in lines)])

        def format_help(self, ctx: Any, formatter: Any) -> None:
            style_typer()
            if get_look().style != 'xtl':
                return super().format_help(ctx, formatter)
            if ctx.parent is None:
                _print_banner()
            # Typer prints the usage first, and then all of the text
            rest = copy(self)
            rest.help = _print_description(self)
            super(WithHelp, rest).format_help(ctx, formatter)

        # Typer prints the errors of these two after they were raised

        def make_context(self, *args: Any, **kwargs: Any) -> Any:
            with _style_errors():
                return super().make_context(*args, **kwargs)

        def invoke(self, *args: Any, **kwargs: Any) -> Any:
            with _style_errors():
                return super().invoke(*args, **kwargs)

    return WithHelp


@contextmanager
def _style_errors() -> Iterator[None]:
    """
    Prepare typer for the errors that it prints itself: wrong usage, and that a command was stopped.
    """
    from typer import Abort

    try:
        yield
    except BaseException as e:
        # NB: The class of usage errors is in typer's private copy of click
        if isinstance(e, (Abort, KeyboardInterrupt)) or hasattr(e, 'format_message'):
            style_typer()
        raise


def style_typer() -> None:
    """
    Let typer print in the look that is set in ``xtl.toml``, for the rest of the process. Its console then knows xtl's
    styles by their names, *e.g.* for ``[link]`` in the text of a help.

    None of this is public in typer. What a version of it doesn't have is left out, so that no command fails because of
    its colors; the tests check that nothing is.
    """
    from rich.style import Style
    from typer import rich_utils

    get_console = getattr(rich_utils, '_get_rich_console', None)
    if get_console is None or hasattr(get_console, 'has_xtl_styles'):
        return

    # Typer makes a console for each help or error, before it uses any of its constants
    def get_styled_console(*args: Any, **kwargs: Any) -> 'Console':
        console, look = get_console(*args, **kwargs), get_look()
        styles = fit_styles(look.styles, console)
        if look.style == 'xtl':
            _change_typer(styles)
            # Again, since it has some of the constants in its theme
            console = get_console(*args, **kwargs)
        theme = make_theme(styles)
        # Only for the highlighter in `_change_typer`
        theme.styles['plain'] = Style.parse('not bold default')
        console.push_theme(theme)
        return console

    get_styled_console.has_xtl_styles = True  # pyright: ignore[reportFunctionMemberAccess]
    rich_utils._get_rich_console = get_styled_console


_OLD_NAMES = {'STYLE_TYPES': 'STYLE_METAVAR', 'STYLE_TYPES_SEPARATOR': 'STYLE_METAVAR_SEPARATOR'}
"""Constants with another name before typer 0.27"""


def _get_constants(styles: Styles) -> dict[str, str]:
    """
    The colors in ``typer.rich_utils``, in xtl's styles.
    """
    return {
        'STYLE_OPTION': f'bold {styles.primary}',
        'STYLE_SWITCH': f'bold {styles.primary}',
        'STYLE_NEGATIVE_OPTION': styles.muted,
        'STYLE_NEGATIVE_SWITCH': styles.muted,
        'STYLE_TYPES': styles.muted,
        'STYLE_TYPES_SEPARATOR': styles.muted,
        'STYLE_DEPRECATED': styles.error,
        'STYLE_DEPRECATED_COMMAND': styles.muted,
        'STYLE_HELPTEXT': '',
        'STYLE_OPTION_DEFAULT': styles.muted,
        'STYLE_OPTION_ENVVAR': styles.muted,
        'STYLE_REQUIRED_SHORT': styles.error,
        'STYLE_REQUIRED_LONG': styles.error,
        'STYLE_COMMANDS_TABLE_FIRST_COLUMN': f'bold {styles.primary}',
        'STYLE_ERRORS_PANEL_BORDER': styles.error,
        'STYLE_ERRORS_SUGGESTION': styles.muted,
        'STYLE_ABORTED': styles.error,
        'RICH_HELP': "\nTry [bold][primary]'{command_path} {help_option}'[/][/] for help.",
    }


def _change_typer(styles: Styles) -> None:
    """
    Change what typer prints with to xtl's own look.
    """
    from typer import rich_utils

    for name, value in {**_get_constants(styles), 'Panel': _make_section}.items():
        if not hasattr(rich_utils, name):
            name = _OLD_NAMES.get(name, name)
        if hasattr(rich_utils, name):
            setattr(rich_utils, name, value)

    if (highlighter := getattr(rich_utils, 'highlighter', None)) is not None:
        highlighter.highlights = [
            *type(highlighter).highlights,
            # The names of the groups are those of the styles
            r'(?m)^(?P<secondary>USAGE|EXAMPLES)$',
            # The epilog. By default, it is yellow and purple already
            r'^(?P<secondary></>) with <3 by (?P<primary>\w+)$',
            # Command lines in examples, up to a comment, are easier to read without the colors of their options
            r'(?m)^> (?P<plain>.+?)(  # .*)?$',
        ]


def _make_section(renderable: 'RenderableType', *, title: str = '', border_style: str = '', **_: Any) -> Any:
    """
    A title and what is below it, indented and without a frame. It has the arguments of rich's ``Panel``.
    """
    from rich.console import Group
    from rich.padding import Padding
    from rich.text import Text
    from typer import rich_utils

    if title == rich_utils.ERRORS_PANEL_TITLE:
        # Typer prints what is above it without a margin
        return Group(Text(f'\n{title.upper()}', style=f'bold {border_style}'), Padding(renderable, (0, 1, 1, 2)))
    return Group(Text(f' {title.upper()}', style='secondary'), Padding(renderable, (0, 1, 1, 3)))


def _print_description(command: Any) -> str | None:
    """
    Print the text of a help up to its examples.

    :param command: The command or group, as typer made it.
    :return: What is left of the text. None if nothing is.
    """
    from rich.padding import Padding
    from typer import rich_utils

    if not hasattr(rich_utils, '_get_help_text') or not hasattr(rich_utils, '_get_rich_console'):
        return command.help
    text, title, examples = (command.help or '').partition('\n\nEXAMPLES\n')
    if text.strip('\b\n '):
        described = copy(command)
        described.help = text
        content = rich_utils._get_help_text(obj=described, markup_mode=command.rich_markup_mode)
        rich_utils._get_rich_console().print(Padding(content, (1, 1, 0, 1)))
    # NB: Typer joins the lines of the first paragraph, unless that starts with a backspace
    return f'\b{title.lstrip()}{examples}' if examples else None


def _print_banner() -> None:
    from typer import rich_utils

    from xtl import __version__

    if hasattr(rich_utils, '_get_rich_console'):
        console = rich_utils._get_rich_console()
        # Without typer's highlighter, for which a part of the version can be an option
        console.print(f'\n [bold][primary]◆ XTL[/][/]  [muted]{__version__}[/]', highlight=False)
