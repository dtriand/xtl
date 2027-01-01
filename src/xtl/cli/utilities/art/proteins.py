"""
Surfaces of well-known proteins. ``assets/art/molecules/proteins.json`` has a few hundred points for each, which
:mod:`xtl.cli.utilities.art.tools.proteins` makes from entries of the PDB. They are only good for drawing.
"""

from base64 import b85decode
from collections.abc import Iterator
from functools import cache
import json
import math
from random import Random
from typing import Any, Literal, NamedTuple

from xtl.assets import ASSETS
from xtl.cli.utilities.art.canvas import HEIGHT, WIDTH, Canvas, Picture
from xtl.cli.utilities.art.physics import Vector as Point, choose, turn

# Points are in Å: to the right, down, and towards the viewer

DATA = ASSETS / 'art' / 'molecules' / 'proteins.json'

WEAK, STRONG = 0.02, 1.0

BEAD_RADIUS = 4.2
"""Of a residue, in Å"""

LIGAND_RADIUS = 1.7
LIGAND_LIFT = 1.5
"""How much closer ligands are drawn, in Å, so that they don't disappear in their pocket"""

_PATTERN = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))
"""Bayer's matrix: the order in which dots appear when an area gets brighter"""

_SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))
_AROUND = [(x, y) for x in range(-3, 4) for y in range(-3, 4) if 0 < x * x + y * y <= 10]


class Protein(NamedTuple):
    """
    A protein as beads, in the view that shows the most of it.
    """

    name: str
    pdb_id: str
    beads: list[Point]
    strengths: list[float]
    """For each bead, its place in the range of colors"""

    ligand: list[Point]
    turn: float = 30
    """How far it can be turned away from the view, in degrees"""

    min_radius: float = 3.3
    """Of a bead, in dots. Large proteins would be noisy with smaller ones"""

    smoothness: float = 1.5
    """How much the gaps between beads are filled, in Å"""


class Surface(NamedTuple):
    """
    What is seen of a protein, by dot.
    """

    heights: dict[tuple[int, int], float]
    """In dots"""

    beads: dict[tuple[int, int], int]
    """Which bead is at the top"""

    ligand: set[tuple[int, int]]


def read_points(text: str, step: float) -> list[Point]:
    """
    Points from a text with one byte for each coordinate.
    """
    values = [(value - 128) * step for value in b85decode(text)]
    return list(zip(values[::3], values[1::3], values[2::3]))


@cache
def get_proteins() -> dict[str, Protein]:
    """
    All proteins that can be drawn, by their PDB ID.
    """
    entries: list[dict[str, Any]] = json.loads(DATA.read_text(encoding='utf-8'))
    proteins = {}
    for entry in entries:
        step, weak = entry.pop('step'), entry.pop('weak')
        beads, ligand = (read_points(entry.pop(key), step) for key in ('beads', 'ligand'))
        # The beads with the weak color are the first ones
        strengths = [WEAK] * weak + [STRONG] * (len(beads) - weak)
        proteins[entry['pdb_id']] = Protein(beads=beads, ligand=ligand, strengths=strengths, **entry)
    return proteins


def _iter_sphere(x: float, y: float, z: float, radius: float) -> Iterator[tuple[tuple[int, int], float]]:
    """The dots of a sphere on the picture, and its height at each."""
    for column in range(max(0, math.ceil(x - radius)), min(WIDTH - 1, math.floor(x + radius)) + 1):
        for row in range(max(0, math.ceil(y - radius)), min(HEIGHT - 1, math.floor(y + radius)) + 1):
            if (rest := radius**2 - (column - x) ** 2 - (row - y) ** 2) >= 0:
                yield (column, row), z + math.sqrt(rest)


def make_surface(protein: Protein, beads: list[Point], ligand: list[Point]) -> Surface:
    """
    The surface of a protein, as large as the picture.

    :param protein: The protein.
    :param beads: Its beads, which may be turned.
    :param ligand: The atoms of its ligand, turned in the same way.
    """
    (left, right), (top, bottom) = ((min(values), max(values)) for values in list(zip(*beads))[:2])
    radius = BEAD_RADIUS
    for _ in range(3):  # the radius depends on the scale, and the scale on the radius
        scale = min((WIDTH - 1.2) / (right - left + 2 * radius), (HEIGHT - 1.2) / (bottom - top + 2 * radius))
        radius = max(BEAD_RADIUS, protein.min_radius / scale)
    x0, y0 = (WIDTH - 1 - scale * (left + right)) / 2, (HEIGHT - 1 - scale * (top + bottom)) / 2
    smoothness = max(protein.smoothness * scale, 0.9)

    # A soft maximum of spheres fills the gaps between them: k * log(sum(exp(z / k)))
    heights: dict[tuple[int, int], float] = {}
    highest: dict[tuple[int, int], tuple[float, int]] = {}
    for i, (x, y, z) in enumerate(beads):
        for dot, height in _iter_sphere(x0 + scale * x, y0 + scale * y, scale * z, scale * radius):
            if dot not in heights:
                heights[dot], highest[dot] = height, (height, i)
                continue
            upper, lower = max(heights[dot], height), min(heights[dot], height)
            heights[dot] = upper + smoothness * math.log1p(math.exp((lower - upper) / smoothness))
            highest[dot] = max(highest[dot], (height, i))

    seen = set()
    for x, y, z in ligand:
        place = x0 + scale * x, y0 + scale * y, scale * (z + LIGAND_LIFT)
        for dot, height in _iter_sphere(*place, max(LIGAND_RADIUS * scale, 1.3)):
            if height > heights.get(dot, -math.inf) - smoothness:
                seen.add(dot)
    return Surface(heights, {dot: i for dot, (_, i) in highest.items()}, seen)


def draw_surface(surface: Surface, strengths: list[float], background: Literal['dark', 'light']) -> Canvas:
    """
    Draw a surface with its outline, and with light from the upper left.

    :param surface: The surface.
    :param strengths: The strength for each bead.
    :param background: Where it is dark, dots are light, and the other way around.
    """
    canvas, heights = Canvas(), surface.heights
    for (x, y), z in heights.items():
        if (x, y) in surface.ligand:
            canvas.dot(x, y, STRONG)
            continue
        sides = [(x + dx, y + dy) for dx, dy in _SIDES]
        if any(side in surface.ligand for side in sides):
            continue
        strength = strengths[surface.beads[x, y]]
        if any(side not in heights and 0 <= side[0] < WIDTH and 0 <= side[1] < HEIGHT for side in sides):
            canvas.dot(x, y, strength)
            continue
        # A gap where something else is in front
        if any(
            heights.get(side, -math.inf) > z and (strengths[surface.beads[side]] != strength or heights[side] - z > 3.2)
            for side in sides
        ):
            continue
        right, left, below, above = (heights.get(side, z - 3) for side in sides)
        slope_x, slope_y = (right - left) / 2, (below - above) / 2
        light = (0.45 * slope_x + 0.6 * slope_y + 0.66) / math.sqrt(slope_x**2 + slope_y**2 + 1)
        # Pockets are darker: what is around them is higher
        depth = sum(max(-1.5, min(1.5, heights.get((x + dx, y + dy), z) - z)) for dx, dy in _AROUND) / len(_AROUND)
        brightness = 0.2 + 0.85 * max(0, light) ** 1.3 - 0.55 * depth
        if background == 'light':
            brightness = 1.02 - brightness
        if (_PATTERN[y % 4][x % 4] + 0.5) / 16 < brightness:
            canvas.dot(x, y, strength)
    return canvas


def draw_protein(rng: Random, background: Literal['dark', 'light'] = 'dark', pdb_id: str | None = None) -> Picture:
    """
    The surface of a protein, turned a little.

    :param background: The background of the terminal, since the shadows depend on it.
    :param pdb_id: One of :func:`get_proteins` (default: any).
    """
    protein = get_proteins()[choose(rng, get_proteins(), pdb_id)]
    angles = math.radians(rng.uniform(0, protein.turn)), rng.uniform(0, math.tau), math.radians(rng.uniform(-20, 20))
    surface = make_surface(protein, turn(protein.beads, *angles), turn(protein.ligand, *angles))
    return f'{protein.name} ({protein.pdb_id})', draw_surface(surface, protein.strengths, background).to_lines()
