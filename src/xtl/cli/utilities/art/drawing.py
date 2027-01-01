"""
What all pictures are in the end, however they were made: characters with colors.
"""

from itertools import groupby
from typing import Literal, NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console
    from rich.text import Text

# fmt: off
COLORS = {
    #                        weak       strong
    'dark':  {'pattern':   ('#9d8aec', '#ffd166'),
              'blue':      ('#3f7fd6', '#80b8ff'),
              'red':       ('#c23b3b', '#ff6f66')},
    'light': {'pattern':   ('#8069d2', '#855600'),
              'blue':      ('#1e5ca8', '#4b8ed6'),
              'red':       ('#990000', '#d00000')},
}
# fmt: on
"""The colors of pictures, by the background of the terminal. Each is a range, from weak to strong"""


class Ink(NamedTuple):
    """
    What a dot is drawn with.
    """

    color: str
    """One of the names in :data:`COLORS`"""

    strength: float
    """From 0 (weak) to 1 (strong)"""


class Cell(NamedTuple):
    """
    A character of a picture.
    """

    character: str
    ink: Ink | None = None
    """None if it is empty"""

    behind: Ink | None = None
    """What is behind the character, if anything"""

    link: str | None = None
    """The address that opens with a click, if any"""


class Drawing(NamedTuple):
    """
    A picture that is ready to be printed.
    """

    lines: list[list[Cell]]

    caption: str = ''
    """What it shows"""

    seed: str | None = None
    """What it was generated with. None for static pictures"""


def to_text(drawing: Drawing, background: Literal['dark', 'light']) -> 'list[Text]':
    """
    The lines of a picture in color, without its caption.

    :param drawing: The picture.
    :param background: The background of the terminal.
    """
    from rich.color import Color, blend_rgb
    from rich.style import Style
    from rich.text import Text

    ranges = {
        name: [Color.parse(color).get_truecolor() for color in colors] for name, colors in COLORS[background].items()
    }

    def get_color(ink: Ink | None) -> Color | None:
        return Color.from_triplet(blend_rgb(*ranges[ink.color], ink.strength)) if ink else None

    lines = []
    for cells in drawing.lines:
        line = Text()
        # NB: One by one, each letter of a link would be a link of its own
        for (ink, behind, link), run in groupby(cells, key=lambda cell: cell[1:]):
            style = Style(color=get_color(ink), bgcolor=get_color(behind), link=link)
            line.append(''.join(cell.character for cell in run), style)
        lines.append(line)
    return lines


def can_show(drawing: Drawing, console: 'Console') -> bool:
    """
    Whether a console has the characters of a picture, and enough colors.
    """
    try:
        ''.join(cell.character for line in drawing.lines for cell in line).encode(console.encoding)
    except UnicodeEncodeError:
        return False
    return console.color_system in ('256', 'truecolor') and not console.no_color
