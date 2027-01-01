"""
What the pictures are drawn on: dots in braille characters.
"""

from collections.abc import Callable, Iterable, Iterator
from itertools import accumulate
import math
from random import Random

from xtl.cli.utilities.art.drawing import Cell, Ink

COLUMNS, ROWS = 24, 11
"""Size of a picture, in characters"""

WIDTH, HEIGHT = COLUMNS * 2, ROWS * 4
"""Size of a picture, in dots"""

RADIUS = HEIGHT / 2

Line = list[Cell]

Picture = tuple[str, list[Line]]
"""The name of a picture, and its lines"""

Point = tuple[float, float]

Dots = list[list[Ink | None]]
"""The dots of a picture, by row and column"""

BITS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
"""The bit of each dot in a braille character, by row and column"""


def to_braille(bits: int) -> str:
    """
    The braille character with some dots, or a space without any.
    """
    return chr(0x2800 + bits) if bits else ' '


def draw_braille(dots: Dots, combine: Callable[[list[float]], float]) -> list[Line]:
    """
    Two by four dots in each character, which has the color of most of them.

    :param dots: The dots, with rows of the same length.
    :param combine: Makes the strength of a character from those of its dots with this color, *e.g.* ``max``.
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
            line.append(Cell(to_braille(bits), Ink(color, combine(strengths)) if color else None))
        lines.append(line)
    return lines


class Canvas:
    """
    Dots with a strength from 0 to 1 and a color, which is one of :data:`~xtl.cli.utilities.art.drawing.COLORS`. Where
    dots are on top of each other, the strongest is seen, but another color replaces what is below it.
    """

    def __init__(self, columns: int = COLUMNS, rows: int = ROWS) -> None:
        self.width, self.height = columns * 2, rows * 4
        self._dots: dict[tuple[int, int], Ink] = {}

    def dot(self, x: float, y: float, strength: float = 1.0, color: str = 'pattern') -> None:
        """Draw a dot, if it is on the canvas."""
        key = math.floor(x), math.floor(y)
        if 0 <= key[0] < self.width and 0 <= key[1] < self.height:
            below = self._dots.get(key)
            if below is None or below.color != color or below.strength < strength:
                self._dots[key] = Ink(color, strength)

    def disc(self, x: float, y: float, radius: float, strength: float = 1.0, color: str = 'pattern') -> None:
        """Draw a filled circle."""
        n = math.ceil(radius)
        for dx in range(-n, n + 1):
            for dy in range(-n, n + 1):
                if math.hypot(dx, dy) <= radius:
                    self.dot(x + dx, y + dy, strength, color)

    def line(
        self,
        start: Point,
        end: Point,
        strength: float = 1.0,
        step: float = 1,
        radius: float = 0,
        color: str = 'pattern',
    ) -> None:
        """Draw a line, dotted if the step is longer than one dot, and thick with a radius."""
        (x0, y0), (x1, y1) = start, end
        n = max(1, int(math.dist(start, end) / step))
        for i in range(n + 1):
            self.disc(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, radius, strength, color)

    def erase(self, x: float, y: float, radius: float) -> None:
        """Remove all dots in a circle."""
        for i in range(math.floor(x - radius), math.ceil(x + radius)):
            for j in range(math.floor(y - radius), math.ceil(y + radius)):
                if math.dist((x, y), (i + 0.5, j + 0.5)) <= radius:
                    self._dots.pop((i, j), None)

    def to_lines(self) -> list[Line]:
        """The characters, which are as strong as their strongest dot."""
        return draw_braille([[self._dots.get((x, y)) for x in range(self.width)] for y in range(self.height)], max)


def iter_pixels(first: float = 0.0, last: float = 1.0, half: bool = False) -> Iterator[tuple[int, int, float, float]]:
    """
    The dots of a round detector.

    :param first: The radius of the beamstop, relative to that of the detector.
    :param last: The largest radius.
    :param half: Only the upper half, for an image that is the same on opposite sides.
    :return: For each, its place (x, y) and its position relative to the center (qx, qy), where the detector ends at 1.
    """
    for y in range(HEIGHT // 2 if half else HEIGHT):
        qy = (y + 0.5 - RADIUS) / RADIUS
        for x in range(WIDTH):
            qx = (x + 0.5 - WIDTH / 2) / RADIUS
            if first < math.hypot(qx, qy) < last:
                yield x, y, qx, qy


def _find_gain(values: Iterable[float], photons: float) -> float:
    """
    By what to multiply the intensities to expect a number of photons, if no dot can have more than one.
    """
    ordered = sorted(values)
    sums = [0.0, *accumulate(ordered)]
    n = len(ordered)
    # With the k strongest dots at their maximum, the others share the rest
    for k in range(n):
        gain = (photons - k) / sums[n - k] if sums[n - k] > 0 else 0.0
        if gain * ordered[n - k - 1] <= 1:
            return gain
    return 1.0


def expose(
    rng: Random, intensity: Callable[[float, float], float], photons: float, beamstop: float = 0.13
) -> list[Line]:
    """
    An image as single photons: the higher the intensity at a dot, the more likely it is there.

    :param rng: Where the photons hit.
    :param intensity: The intensity at a position (qx, qy). It has to be the same on opposite sides.
    :param photons: About how many there are.
    :param beamstop: The radius of the beamstop, relative to that of the detector.
    """
    image = {(x, y): intensity(qx, qy) for x, y, qx, qy in iter_pixels(beamstop, half=True)}
    gain = _find_gain(image.values(), photons / 2)
    canvas = Canvas()
    for (x, y), value in image.items():
        chance = min(1.0, gain * value)
        if rng.random() < chance:
            canvas.dot(x, y, chance)
        if rng.random() < chance:
            canvas.dot(WIDTH - 1 - x, HEIGHT - 1 - y, chance)
    return canvas.to_lines()
