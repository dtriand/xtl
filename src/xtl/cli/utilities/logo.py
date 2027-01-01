"""
Xtl's logo, small enough for two lines: a strand next to a helix.
"""

from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console
    from rich.text import Text

# Each row is half a line: `b` for the strand, `r` and `R` for the back and the front of the helix
_ROWS = (
    '.b.rr.',
    '.b..RR',
    'bbbrr.',
    '.b..RR',
)

# The colors, by the background of the terminal
# fmt: off
_STRAND = {
    #         top        bottom
    'dark':  ('#3f7fd6', '#80b8ff'),
    'light': ('#1e5ca8', '#4b8ed6'),
}
_HELIX = {
    #         back       front
    'dark':  ('#c23b3b', '#ff6f66'),
    'light': ('#990000', '#d00000'),
}
# fmt: on


def can_show_logo(console: 'Console') -> bool:
    """
    Whether a console has the characters and enough colors for :func:`draw_logo`.
    """
    try:
        '▀▄'.encode(console.encoding)
    except UnicodeEncodeError:
        return False
    return console.color_system in ('256', 'truecolor') and not console.no_color


def draw_logo(background: Literal['dark', 'light']) -> 'list[Text]':
    """
    The two lines of the logo.

    :param background: The background of the terminal.
    """
    from rich.color import Color, blend_rgb
    from rich.text import Text

    first, last = (Color.parse(color).get_truecolor() for color in _STRAND[background])
    back, front = _HELIX[background]

    def get_color(x: int, y: int) -> str | None:
        strand = blend_rgb(first, last, y / (len(_ROWS) - 1)).hex
        return {'b': strand, 'r': back, 'R': front}.get(_ROWS[y][x])

    lines = []
    for y in range(0, len(_ROWS), 2):
        line = Text()
        for x in range(len(_ROWS[y])):
            top, bottom = get_color(x, y), get_color(x, y + 1)
            if top and bottom:
                line.append('▀', f'{top} on {bottom}')
            else:
                line.append('▀' if top else '▄' if bottom else ' ', top or bottom or '')
        lines.append(line)
    return lines
