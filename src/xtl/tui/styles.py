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
    from rich.console import Console
    from rich.style import Style
    from rich.theme import Theme


@dataclass(frozen=True)
class BarStyles:
    """
    The parts of the progress bars of pools. In xtl's own colors, they are stronger than the styles of the same name for
    text: those would look almost black in a thin line on a light background, and pale on a dark one.
    """

    success: str
    """Jobs that are done"""

    error: str
    """Jobs that have failed"""

    primary: str
    """Jobs that are running"""

    warning: str
    """Jobs that are being cancelled"""

    fade: str
    """What the waves in the last two fade to: a color as ``#rrggbb``, close to the background"""

    peak: str
    """What the waves peak in: a color as ``#rrggbb``, far from the background"""


@dataclass(frozen=True)
class Styles:
    """
    How each style looks, as rich writes it, *e.g.* ``bold red`` or ``#ff857d``. The names of the fields are those that
    commands use, and ``status.success`` and so on for those in :attr:`status`.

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

    status: BarStyles
    """The parts of progress bars, only for these"""

    def by_name(self) -> dict[str, str]:
        """
        All styles by the names that the consoles know them by, *e.g.* ``error`` and ``status.error``.
        """
        styles = asdict(self)
        return {**{f'status.{name}': style for name, style in styles.pop('status').items()}, **styles}


# fmt: off
TERMINAL = Styles(
    primary='cyan', primary_muted='blue', secondary='bold', secondary_muted='magenta',
    info='blue', link='magenta', muted='dim', error='red', warning='yellow', success='green',
    status=BarStyles(
        success='green', error='red', primary='cyan', warning='yellow', fade='#464646', peak='#ffffff',
    ),
)
"""In the colors of the terminal, which are different in each. The default, and also what terminals with only 16 colors
get instead of :data:`XTL`"""

XTL: Mapping[str, Styles] = {
    'dark': Styles(
        primary='#bdaeff', primary_muted='#a690e0', secondary='bold #ffd166', secondary_muted='#bfae72',
        info='#80b8ff', link='#e0a0f0', muted='#a9a3c2', error='#ff857d', warning='#ffb86b', success='#8fd694',
        status=BarStyles(
            success='#6ccb78', error='#ff6b66', primary='#a78fff', warning='#ffa74a', fade='#464646', peak='#ffffff',
        ),
    ),
    'light': Styles(
        primary='#5a3fc0', primary_muted='#7048c0', secondary='bold #966200', secondary_muted='#876620',
        info='#1e5ca8', link='#8a2fb0', muted='#5f5a73', error='#cc1f4f', warning='#b84c00', success='#1f6b2c',
        status=BarStyles(
            # The waves fade to the color of `bar.back`
            success='#2b9348', error='#e0315f', primary='#7a5ce0', warning='#d96200', fade='#cfcdd5', peak='#000000',
        ),
    ),
}
# fmt: on
"""In xtl's own colors, by the background of the terminal. Those for text have a contrast of at least 4.5 to it, so that
they are easy to read, and the parts of progress bars at least 3"""


def fit_styles(styles: Styles, console: 'Console') -> Styles:
    """
    The styles that a console can show: with only 16 colors :data:`TERMINAL`, since the nearest of them can be another
    color, *e.g.* white for errors.

    :param styles: The styles to use if it can.
    :param console: The console.
    """
    return styles if console.color_system in ('256', 'truecolor') else TERMINAL


def make_theme(styles: Styles) -> 'Theme':
    """
    A theme of rich with the styles, to be added to that of a console with ``console.push_theme()``.

    With xtl's own colors, it also has the styles that rich uses by itself, *e.g.* for numbers and paths, so that they
    match. The names of colors aren't changed: what is printed in ``red`` has the terminal's red.

    :param styles: The styles.
    """
    from rich.theme import Theme

    own = styles.by_name()
    return Theme(own if styles == TERMINAL else {**_match_rich(styles), **own}, inherit=False)


def _match_rich(styles: Styles) -> 'dict[str, str | Style]':
    """
    The styles that rich uses by itself, in our colors instead of those of the terminal.
    """
    from rich.color import blend_rgb, parse_rgb_hex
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

    # What is left of a progress bar is almost like the background, which is the opposite of the text
    muted = parse_rgb_hex(styles.muted.removeprefix('#'))
    background = parse_rgb_hex('000000' if sum(muted) > 3 * 128 else 'ffffff')

    return {
        **matched,
        'bar.back': blend_rgb(muted, background, 0.7).hex,
        'bar.complete': styles.primary,
        'bar.pulse': styles.primary,
        'bar.finished': styles.success,
        'progress.elapsed': styles.muted,
        'table.header': styles.secondary,
        'prompt': f'bold {styles.primary}',
        'prompt.default': styles.muted,
    }
