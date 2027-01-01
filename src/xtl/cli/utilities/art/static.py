"""
Pictures that are always the same: text files in the folder ``drawings``, which are made by hand. The name of a file is
the name of its picture, so a new one only needs a new file. For example, ``heart.txt``::

    # Anything about the picture
    caption: a heart
    characters: blocks

    .aa.aa.
    ajjjjja
    .ajjja.
    ..aja..
    ...a...

After the first empty line, each character is a dot:

- ``.``: nothing
- ``0`` to ``9``: blue, from weak to strong
- ``a`` to ``j``: red, from weak to strong
- ``A`` to ``J``: the color of the patterns, from weak (purple) to strong (yellow)

With ``characters: braille``, which is the default, 2 x 4 dots are in one character of the terminal, and have one color.
With ``blocks``, a character has only two dots, one above the other, but both keep their own color. The dots of both are
about square. Lines may be shorter than others.
"""

from functools import cache
from pathlib import Path

from xtl.cli.utilities.art.canvas import BITS, to_braille
from xtl.cli.utilities.art.drawing import Cell, Drawing, Ink

DIRECTORY = Path(__file__).parent / 'drawings'

_INKS = {
    letter: Ink(color, i / 9)
    for color, letters in (('blue', '0123456789'), ('red', 'abcdefghij'), ('pattern', 'ABCDEFGHIJ'))
    for i, letter in enumerate(letters)
}

Dots = list[list[Ink | None]]
"""The dots of a picture, by row and column"""


@cache
def get_static_names() -> tuple[str, ...]:
    """
    The names of all pictures that have a file.
    """
    return tuple(sorted(file.stem for file in DIRECTORY.glob('*.txt')))


def read_drawing(name: str) -> Drawing:
    """
    Read a picture from its file.

    :param name: One of :func:`get_static_names`.
    :raises ValueError: If there is a mistake in the file.
    """
    return parse_drawing((DIRECTORY / f'{name}.txt').read_text(encoding='utf-8'), f'{name}.txt')


def parse_drawing(text: str, source: str = 'drawing') -> Drawing:
    """
    Make a picture from the text of its file.

    :param text: The text, as in the example above.
    :param source: Where it is from, for the messages of errors.
    :raises ValueError: If there is a mistake in it.
    """
    lines = text.splitlines()
    start = lines.index('') if '' in lines else len(lines)
    settings = {'caption': '', 'characters': 'braille'}
    for number, line in enumerate(lines[:start], 1):
        if line.startswith('#'):
            continue
        key, colon, value = line.partition(':')
        if not colon or key not in settings:
            raise ValueError(f'{source}, line {number}: expected one of {", ".join(settings)}, or an empty line')
        settings[key] = value.strip()
    if settings['characters'] not in _DRAW:
        raise ValueError(f'{source}: characters must be one of {", ".join(_DRAW)}')

    rows = [line.rstrip() for line in lines[start + 1 :]]
    while rows and not rows[-1]:
        rows.pop()
    if not rows:
        raise ValueError(f'{source}: no dots after an empty line')
    for number, row in enumerate(rows, start + 2):
        if unknown := set(row) - {*_INKS, '.'}:
            raise ValueError(f'{source}, line {number}: unknown dots {"".join(sorted(unknown))!r}')
    width = max(map(len, rows))
    dots: Dots = [[_INKS.get(letter) for letter in row.ljust(width, '.')] for row in rows]
    return Drawing(_DRAW[settings['characters']](dots), settings['caption'])


def _draw_braille(dots: Dots) -> list[list[Cell]]:
    """
    Two by four dots in each character, which has the color of most of them, and their average strength.
    """
    lines = []
    for top in range(0, len(dots), 4):
        line = []
        for left in range(0, len(dots[0]), 2):
            bits, inks = 0, []
            for y, row in enumerate(dots[top : top + 4]):
                for x, ink in enumerate(row[left : left + 2]):
                    if ink:
                        bits |= BITS[y][x]
                        inks.append(ink)
            colors = [ink.color for ink in inks]
            color = max(colors, key=colors.count, default=None)
            strengths = [ink.strength for ink in inks if ink.color == color]
            line.append(Cell(to_braille(bits), Ink(color, sum(strengths) / len(strengths)) if color else None))
        lines.append(line)
    return lines


def _draw_blocks(dots: Dots) -> list[list[Cell]]:
    """
    Two dots in each character, one above the other.
    """
    lines = []
    for top in range(0, len(dots), 2):
        above = dots[top]
        below = dots[top + 1] if top + 1 < len(dots) else [None] * len(above)
        lines.append([Cell('▀', a, b) if a else Cell('▄', b) if b else Cell(' ') for a, b in zip(above, below)])
    return lines


_DRAW = {'braille': _draw_braille, 'blocks': _draw_blocks}
