"""
How the help and the usage errors of xtl's programs look.

By default, they look as typer makes them; with ``cli.terminal.style = "xtl"``, they have xtl's colors, and titles instead
of frames. Typer has no settings for that, so :mod:`xtl.cli.utilities.typer_internals` changes it, but only once there is
something to print, since it takes time to load.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from functools import cache, partial
import re
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import RenderableType
    from rich.text import Text
    from typer import Typer

    from xtl.cli.utilities.art.column import PictureColumn

from xtl.cli.utilities.art import can_show, draw, draw_for_command, to_text
from xtl.cli.utilities.examples import COMMAND_TAG
from xtl.cli.utilities.typer_internals import (
    TyperLook,
    add_render_hook,
    change_classes,
    get_console,
    get_description,
    has_own_look,
    is_printed_by_typer,
    print_safely,
    style_typer,
)
from xtl.shared.cli import CLIGroup
from xtl.tui.styles import Styles
from xtl.tui.terminal import get_look, has_braille

HELP_TEXT = 'Show this message and exit'
"""What the help says about ``--help``."""

PICTURE_WIDTH = 100
"""How many columns a terminal needs for a picture next to a help. In narrower ones, programs have the small logo"""


def set_up_help(app: 'Typer') -> None:
    """
    Print the help and the usage errors of a program, its groups and all its commands in xtl's way.

    :param app: The program's app.
    """
    change_classes(app, _add_help)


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
            if not has_own_look():
                return usage
            # With a title, like all else in the help
            lines = usage.removeprefix('Usage: ').splitlines()
            return '\n'.join(['USAGE', *(f'  {line.strip()}' for line in lines)])

        def format_help(self, ctx: Any, formatter: Any) -> None:
            style_typer(_make_look)
            print_default = partial(super().format_help, ctx, formatter)

            def print_own() -> None:
                if (picture := _get_picture(ctx.command_path)) is not None:
                    add_render_hook(picture)
                if ctx.parent is None:
                    _print_banner(ctx.command_path, has_logo=picture is None)
                # Typer prints the usage first, and then all of the text
                rest = copy(self)
                rest.help = _print_description(self)
                super(WithHelp, rest).format_help(ctx, formatter)
                if picture is not None:
                    picture.finish(get_console())

            print_safely(print_own if has_own_look() else print_default, print_default)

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
    Prepare typer for the errors that it prints itself.
    """
    try:
        yield
    except BaseException as e:
        if is_printed_by_typer(e):
            style_typer(_make_look)
        raise


def _make_look(styles: Styles) -> TyperLook:
    """
    Xtl's own look.
    """
    return TyperLook(
        constants={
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
        },
        highlight=_highlight,
        make_section=partial(_make_section, styles),
    )


def _highlight(text: 'Text') -> None:
    """
    Add styles to a text in a help or an error.
    """
    # The names of the groups are those of the styles
    text.highlight_regex(r'(?m)^(?P<secondary>USAGE|EXAMPLES)$')
    # What follows the command, which starts with `[OPTIONS]` or the name of an argument
    text.highlight_regex(r'\AUSAGE\n  [\w.-]+( [a-z\d][\w-]*)*(?P<muted>\s[\s\S]*)')
    # The epilog. By default, it is yellow and purple already
    text.highlight_regex(r'^(?P<secondary></>) with <3 by (?P<primary>\w+)$')

    # Command lines in examples, up to a comment: typer's bold flags would hide where the command ends
    for line in re.finditer(r'(?m)^> (.+?)(  # .*)?$', text.plain):
        text.stylize('not bold default', *line.span(1))
        for flag in re.finditer(r'(?<=\s)--?[A-Za-z][\w-]*', line[1]):
            text.stylize('primary', line.start(1) + flag.start(), line.start(1) + flag.end())
    for span in [span for span in text.spans if span.style == COMMAND_TAG]:
        text.stylize('bold', span.start, span.end)


def _make_section(styles: Styles, content: 'RenderableType', title: str, is_error: bool) -> 'RenderableType':
    """
    A title and what is below it, indented and without a frame.
    """
    from rich.console import Group
    from rich.padding import Padding
    from rich.text import Text

    if is_error:
        # Typer prints what is above it without a margin
        return Group(Text(f'\n{title.upper()}', style=f'bold {styles.error}'), Padding(content, (0, 1, 1, 2)))
    return Group(Text(f' {title.upper()}', style='secondary'), Padding(content, (0, 1, 1, 3)))


def _print_description(command: Any) -> str | None:
    """
    Print the text of a help up to its examples.

    :param command: The command or group, as typer made it.
    :return: What is left of the text. None if nothing is.
    """
    from rich.padding import Padding

    text, title, examples = (command.help or '').partition('\n\nEXAMPLES\n')
    if text.strip('\b\n '):
        get_console().print(Padding(get_description(command, text), (1, 1, 0, 1)))
    # NB: Typer joins the lines of the first paragraph, unless that starts with a backspace
    return f'\b{title.lstrip()}{examples}' if examples else None


def _get_picture(command: str) -> 'PictureColumn | None':
    """
    The picture for the left of a help. None if there is none, or if the terminal can't show it.

    :param command: The words that call the program, group or command.
    """
    from rich.text import Text

    from xtl.cli.utilities.art.column import PictureColumn

    console = get_console()
    if console.width < PICTURE_WIDTH or not has_braille(console):
        return None
    background = get_look().background
    drawing = draw_for_command(command, background=background)
    if drawing is None or not can_show(drawing, console):
        return None
    # Below the empty line at the top
    return PictureColumn([Text(), *to_text(drawing, background)])


def _print_banner(program: str, has_logo: bool) -> None:
    """
    Print the name of a program and xtl's version.

    :param program: The name of the program.
    :param has_logo: Whether the small logo is next to them, if the terminal can show it.
    """
    from rich.text import Text

    from xtl import __version__

    console = get_console()
    lines = [Text(program, 'bold'), Text(__version__, 'muted')]
    if has_logo and can_show(logo := draw('logo-small'), console):
        lines = [Text.assemble(part, '   ', line) for part, line in zip(to_text(logo, get_look().background), lines)]
    console.print()
    for line in lines:
        # Without typer's highlighter, for which a part of the version can be an option
        console.print(Text.assemble(' ', line), highlight=False)
