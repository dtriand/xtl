"""
The styles of what commands print. A command names them by their meaning, and the console knows how they look:

.. code-block:: python

    console.print('[success]found[/]')
    console.print('missing', style='error')

By default, they have the colors of the terminal; with ``cli.terminal.style = "xtl"``, those of xtl.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.style import Style
    from rich.theme import Theme


@dataclass(frozen=True)
class Styles:
    """
    How each style looks, as rich writes it, *e.g.* ``bold red`` or ``#ff9a93``. The names of the fields are those that
    commands use.

    Rich can't combine them with others in one style, such as ``bold error``. In markup, ``[bold][error]`` does that.
    """

    primary: str
    """What stands out, *e.g.* commands, options and numbers"""

    primary_muted: str
    """A quieter :attr:`primary`, for what is repeated often, *e.g.* the names of jobs before their messages"""

    secondary: str
    """What stands out next to that, *e.g.* titles and the headers of tables"""

    secondary_muted: str
    """A quieter :attr:`secondary`, *e.g.* for the names of pools before the messages of their jobs"""

    info: str
    """What is going on, *e.g.* how many jobs are running"""

    link: str
    """What leads somewhere else, *e.g.* paths, file names and other programs. In markup, ``[link]`` is this style, but
    ``[link=https://...]`` is rich's own tag for a link that can be clicked"""

    muted: str
    """What is less important, *e.g.* default values"""

    error: str
    warning: str
    success: str


# fmt: off
TERMINAL = Styles(
    primary='cyan', primary_muted='blue', secondary='bold', secondary_muted='magenta',
    info='blue', link='magenta', muted='dim', error='red', warning='yellow', success='green',
)
"""In the colors of the terminal, which are different in each. The default, and also what terminals with only 16 colors
get instead of :data:`XTL`"""

XTL: Mapping[str, Styles] = {
    'dark': Styles(
        primary='#bdaeff', primary_muted='#a690e0', secondary='bold #ffd166', secondary_muted='#bfae72',
        info='#80b8ff', link='#e0a0f0', muted='#a9a3c2', error='#ff9a93', warning='#ffb86b', success='#8fd694',
    ),
    'light': Styles(
        primary='#5a3fc0', primary_muted='#7048c0', secondary='bold #966200', secondary_muted='#876620',
        info='#1e5ca8', link='#8a2fb0', muted='#5f5a73', error='#cc1f4f', warning='#b84c00', success='#1f6b2c',
    ),
}
# fmt: on
"""In xtl's own colors, by the background of the terminal. They have a contrast of at least 4.5 to it, so that they are
easy to read"""


def make_theme(styles: Styles) -> 'Theme':
    """
    A theme of rich with the styles, to be added to that of a console with ``console.push_theme()``.

    With xtl's own colors, it also has the styles that rich uses by itself, *e.g.* for numbers and paths, so that they
    match. The names of colors aren't changed: what is printed in ``red`` has the terminal's red.

    :param styles: The styles.
    """
    from rich.theme import Theme

    own = asdict(styles)
    return Theme(own if styles == TERMINAL else {**_match_rich(styles), **own}, inherit=False)


def _match_rich(styles: Styles) -> 'dict[str, str | Style]':
    """
    The styles that rich uses by itself, in our colors instead of those of the terminal.
    """
    from rich.default_styles import DEFAULT_STYLES
    from rich.style import Style

    colors = {
        'red': styles.error,
        'yellow': styles.warning,
        'green': styles.success,
        'cyan': styles.primary,
        'blue': styles.info,
        'magenta': styles.link,
    }
    matched = {}
    for name, style in DEFAULT_STYLES.items():
        if '.' not in name:
            # A color or an attribute, e.g. `red` or `dim`
            continue
        if style.dim:
            # A dimmed color can be too faint to read
            matched[name] = style + Style(dim=False) + Style.parse(styles.muted)
        elif style.color is not None and (color := colors.get(style.color.name.removeprefix('bright_'))):
            matched[name] = style + Style.parse(color)

    return {
        **matched,
        'table.header': styles.secondary,
        'prompt': f'bold {styles.primary}',
        'prompt.default': styles.muted,
    }
