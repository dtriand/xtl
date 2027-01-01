"""
How the commands look in a terminal, as set under ``[cli.terminal]`` in ``xtl.toml``. Nothing here asks the terminal
itself, since the answer can take long or never come.
"""

from dataclasses import dataclass
import os
import sys
from typing import Any, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console

from xtl.config.files import get_choice, read_active_values
from xtl.shared.environment import XTL_CLI_THEME
from xtl.tui.styles import TERMINAL, XTL, Styles

STYLES = ('default', 'xtl')
THEMES = ('auto', 'dark', 'light')

_WINDOWS_11 = 22000
"""The first build of Windows 11"""

_WINDOWS_TERMINALS = ('WT_SESSION', 'TERM_PROGRAM', 'ConEmuANSI', 'TERM')
"""At least one of these is set by Windows Terminal, VS Code, ConEmu or Git Bash"""


@dataclass(frozen=True)
class Look:
    """
    How the commands look, from the settings.
    """

    style: str = 'default'
    theme: str = 'auto'

    @property
    def background(self) -> Literal['dark', 'light']:
        """The background that colors are chosen for."""
        if self.theme == 'dark' or self.theme == 'light':
            return self.theme
        # Most terminals don't say what their background is, and most of them are dark
        return get_background() or 'dark'

    @property
    def styles(self) -> Styles:
        """The styles of what is printed: xtl's own ones for the background, or by default those of the terminal."""
        return XTL[self.background] if self.style == 'xtl' else TERMINAL


def get_look(values: dict[str, Any] | None = None) -> Look:
    """
    The look that is set in ``xtl.toml``, with the theme in ``XTL_CLI_THEME`` if there is one. What isn't valid counts as
    not set.

    :param values: The values in the config file (default: read from the one that is used).
    """
    if values is None:
        values = read_active_values()
    theme = get_choice(values, lambda settings: settings.cli.terminal.theme, THEMES, default='auto')
    if XTL_CLI_THEME.value in THEMES:
        theme = XTL_CLI_THEME.value
    return Look(
        style=get_choice(values, lambda settings: settings.cli.terminal.style, STYLES, default='default'),
        theme=theme,
    )


def has_braille(console: 'Console') -> bool:
    """
    Whether a terminal is likely to have braille characters. Its font isn't known, so this can be wrong.
    """
    if os.environ.get('TERM') == 'linux':
        # The console of a computer without a desktop
        return False
    if sys.platform == 'win32' and not any(os.environ.get(name) for name in _WINDOWS_TERMINALS):
        # The console of Windows 11 has them, even with its default font
        return not console.legacy_windows and sys.getwindowsversion().build >= _WINDOWS_11
    return True


def get_background() -> Literal['dark', 'light'] | None:
    """
    The background of the terminal, if it is in ``COLORFGBG``, *e.g.* ``15;0``. None if it isn't known.
    """
    color = os.environ.get('COLORFGBG', '').rpartition(';')[2]
    if not color.isdecimal():
        return None
    # White, and the bright colors except for black
    return 'light' if int(color) == 7 or int(color) > 8 else 'dark'
