"""
All that xtl changes or uses in typer that isn't public, so that a new version of typer can only break this module.

Typer has no settings for how the help and the usage errors look: it prints them with the functions and constants of its
module ``typer.rich_utils``. :func:`style_typer` replaces some of them, and :mod:`xtl.cli.utilities.help` says with what.
No other module of xtl's programs should use ``typer.rich_utils``.

If a version of typer doesn't fit:

- A color with another name keeps typer's own value, see :data:`_OLD_NAMES`.
- Without one of the names in :data:`_REQUIRED`, typer isn't changed at all.
- If something fails while a help or an error is printed, :func:`print_safely` undoes all changes, and prints it as typer
  does.

So a program always prints its help, at worst without xtl's look. The tests check that none of this is needed with the
installed version.
"""

from collections.abc import Callable
from copy import copy
import logging
from typing import Any, NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console, RenderableType, RenderHook
    from rich.text import Text
    from typer import Typer

from xtl.tui.styles import Styles, fit_styles, make_theme
from xtl.tui.terminal import get_look

logger = logging.getLogger(__name__)

_REQUIRED = (
    '_get_rich_console',
    '_get_help_text',
    'rich_format_error',
    'rich_abort_error',
    'Panel',
    'highlighter',
    'ERRORS_PANEL_TITLE',
)
"""What ``typer.rich_utils`` must have, besides the colors"""

_OLD_NAMES = {'STYLE_TYPES': 'STYLE_METAVAR', 'STYLE_TYPES_SEPARATOR': 'STYLE_METAVAR_SEPARATOR'}
"""Constants with another name before typer 0.27"""


class TyperLook(NamedTuple):
    """
    What typer prints with, in place of its own.
    """

    constants: dict[str, str]
    """Constants of ``typer.rich_utils``, which are mostly styles"""

    highlight: 'Callable[[Text], None]'
    """Adds styles to any text, after typer has added those of flags"""

    make_section: 'Callable[[RenderableType, str, bool], RenderableType]'
    """Makes what is printed in place of a frame, from its content, its title, and whether it is an error"""


# State of this process, since typer's module is changed for all of it

_changes: dict[str, tuple[Any, Any]] = {}
"""For each name that was changed in ``typer.rich_utils``, the value before, and the one in its place"""

_waiting: 'list[Console] | None' = None
"""The consoles that were made during :func:`print_safely`, which keep what they print until it is done"""

_hooks: 'list[RenderHook]' = []
"""The hooks for these consoles, see :func:`add_render_hook`"""

_has_failed = False
"""Whether something couldn't be printed with the changes"""


# Apps


def get_setting(value: Any) -> Any:
    """
    The value of a setting of an app, a group or a command. In one that wasn't set, typer has a placeholder, with the
    default inside.
    """
    return getattr(value, 'value', value)


def change_classes(app: 'Typer', change: Callable[[type], type]) -> None:
    """
    Change the classes that typer makes a program, its groups and all its commands with.

    :param app: The program's app.
    :param change: Returns the new class for the one before, which can be an app's own.
    """
    from typer.core import TyperCommand, TyperGroup

    app.info.cls = change(get_setting(app.info.cls) or TyperGroup)
    for command in app.registered_commands:
        command.cls = change(get_setting(command.cls) or TyperCommand)
    for group in app.registered_groups:
        change_classes(group.typer_instance, change)


def is_printed_by_typer(error: BaseException) -> bool:
    """
    Whether typer prints an error itself: wrong usage, or that a command was stopped.
    """
    from typer import Abort

    # NB: The class of usage errors is in typer's private copy of click
    return isinstance(error, (Abort, KeyboardInterrupt)) or hasattr(error, 'format_message')


# Looks


def _can_be_changed() -> bool:
    from typer import rich_utils

    return not _has_failed and all(hasattr(rich_utils, name) for name in _REQUIRED)


def has_own_look() -> bool:
    """
    Whether the help and the usage errors have xtl's own look: if it is set in ``xtl.toml``, and works with this version
    of typer.
    """
    return get_look().style == 'xtl' and _can_be_changed()


def style_typer(make_look: Callable[[Styles], TyperLook]) -> None:
    """
    Let typer print in the look that is set in ``xtl.toml``, for the rest of the process. Its console then knows xtl's
    styles by their names, *e.g.* for ``[link]`` in the text of a help.

    :param make_look: Returns xtl's own look with the styles for a terminal. Not called for typer's look.
    """
    from typer import rich_utils

    if not _can_be_changed() or _is_changed('_get_rich_console'):
        return
    get_console = rich_utils._get_rich_console

    # Typer makes a console for each help or error, before it uses any of its constants
    def get_styled_console(*args: Any, **kwargs: Any) -> 'Console':
        console = get_console(*args, **kwargs)
        styles = fit_styles(get_look().styles, console)
        if has_own_look():
            _apply(make_look(styles))
            # Again, since it has some of the constants in its theme
            console = get_console(*args, **kwargs)
        console.push_theme(make_theme(styles))
        if _waiting is not None:
            console.begin_capture()
            _waiting.append(console)
            for hook in _hooks:
                console.push_render_hook(hook)
        return console

    _change('_get_rich_console', get_styled_console)
    for name in ('rich_format_error', 'rich_abort_error'):
        if not _is_changed(name):
            _change(name, _make_safe(getattr(rich_utils, name)))


def _apply(look: TyperLook) -> None:
    """
    Put a look in the place of typer's.
    """
    from typer import rich_utils

    for name, value in look.constants.items():
        if not hasattr(rich_utils, name):
            name = _OLD_NAMES.get(name, name)
        if hasattr(rich_utils, name):
            _change(name, value)

    highlighter = copy(rich_utils.highlighter)
    highlight = type(highlighter).highlight

    def highlight_both(text: 'Text') -> None:
        highlight(highlighter, text)
        look.highlight(text)

    highlighter.highlight = highlight_both
    _change('highlighter', highlighter)

    # With the arguments of rich's `Panel`
    def make_panel(renderable: 'RenderableType', *_: Any, title: Any = '', **__: Any) -> 'RenderableType':
        return look.make_section(renderable, str(title), title == rich_utils.ERRORS_PANEL_TITLE)

    _change('Panel', make_panel)


def _is_changed(name: str) -> bool:
    """
    Whether a name in ``typer.rich_utils`` has xtl's value now. Others can change it too, *e.g.* the docs.
    """
    from typer import rich_utils

    return name in _changes and getattr(rich_utils, name) is _changes[name][1]


def _change(name: str, value: Any) -> None:
    from typer import rich_utils

    before = _changes[name][0] if _is_changed(name) else getattr(rich_utils, name)
    _changes[name] = before, value
    setattr(rich_utils, name, value)


def restore_typer() -> None:
    """
    Undo all changes, until :func:`style_typer` is called again.
    """
    from typer import rich_utils

    for name, (before, _) in _changes.items():
        if _is_changed(name):
            setattr(rich_utils, name, before)
    _changes.clear()


# Printing


def get_console() -> 'Console':
    """
    A console like the one that typer prints a help with.
    """
    from typer import rich_utils

    return rich_utils._get_rich_console()


def add_render_hook(hook: 'RenderHook') -> None:
    """
    Change what is printed by all consoles that are made from now on, until the end of :func:`print_safely`. Typer makes
    its own, so that it can't be given to them directly.

    :param hook: A hook of rich's.
    """
    _hooks.append(hook)


def get_description(command: Any, text: str) -> 'RenderableType':
    """
    The text of a help as typer prints it.

    :param command: The command or group, as typer made it.
    :param text: The text, in place of the command's own.
    """
    from typer import rich_utils

    described = copy(command)
    described.help = text
    return rich_utils._get_help_text(obj=described, markup_mode=command.rich_markup_mode)


def print_safely(print_changed: Callable[[], Any], print_default: Callable[[], Any]) -> None:
    """
    Print something with the changes in typer. If that fails, undo them for the rest of the process, and print it as
    typer does. Nothing is sent to the terminal before all of it has worked, so that no part of it is there twice.

    :param print_changed: Prints it with consoles of typer's.
    :param print_default: Prints it without using anything of this module.
    """
    global _has_failed, _waiting

    consoles = _waiting = []
    try:
        if not _has_failed:
            print_changed()
    except Exception:
        logger.debug('Typer is used without the look of xtl', exc_info=True)
        for console in consoles:
            console.end_capture()  # drops what it has
        _has_failed = True
        restore_typer()
    finally:
        _waiting = None
        _hooks.clear()

    if _has_failed:
        print_default()
        return
    # NB: Not in the `try`, since an error here is about the terminal, e.g. a closed pipe
    for console in consoles:
        console.__exit__(None, None, None)


def _make_safe(print_error: Callable[..., Any]) -> Callable[..., None]:
    """
    Let a function of typer's print with :func:`print_safely`.
    """

    def print_error_safely(*args: Any, **kwargs: Any) -> None:
        def print_it() -> None:
            print_error(*args, **kwargs)

        print_safely(print_it, print_it)

    return print_error_safely
