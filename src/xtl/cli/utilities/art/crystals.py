"""
Single crystals, powders and unit cells of the 14 Bravais lattices. The same seed gives the same crystal in all of them.
"""

from collections.abc import Callable
import math
from random import Random
from typing import NamedTuple

from xtl.cli.utilities.art.canvas import HEIGHT, RADIUS, WIDTH, Canvas, Picture, expose

Vector = tuple[float, float, float]

BRAVAIS = ('aP', 'mP', 'mC', 'oP', 'oC', 'oI', 'oF', 'tP', 'tI', 'hR', 'hP', 'cP', 'cI', 'cF')
"""The lattices, by their Pearson symbols"""

_FAMILIES = {'a': 'triclinic', 'm': 'monoclinic', 'o': 'orthorhombic', 't': 'tetragonal', 'c': 'cubic'}

_PRESENT: dict[str, Callable[[int, int, int], bool]] = {
    'P': lambda h, k, l: True,  # noqa: E741
    'R': lambda h, k, l: True,  # noqa: E741  # in the primitive, rhombohedral cell
    'C': lambda h, k, l: (h + k) % 2 == 0,  # noqa: E741
    'I': lambda h, k, l: (h + k + l) % 2 == 0,  # noqa: E741
    'F': lambda h, k, l: h % 2 == k % 2 == l % 2,  # noqa: E741
}
"""Which reflections a centering leaves"""

_POINTS: dict[str, tuple[Vector, ...]] = {
    'P': ((0, 0, 0),),
    'R': ((0, 0, 0),),
    'C': ((0, 0, 0), (0.5, 0.5, 0)),
    'I': ((0, 0, 0), (0.5, 0.5, 0.5)),
    'F': ((0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)),
}
"""The lattice points in a cell"""


class Reflection(NamedTuple):
    """
    A reflection, with its position in reciprocal space, where the edge of the detector is at 1.
    """

    hkl: tuple[int, int, int]
    position: Vector
    intensity: float


class Crystal(NamedTuple):
    """
    A crystal with a random cell.
    """

    bravais: str
    cell: tuple[Vector, Vector, Vector]
    reflections: list[Reflection]

    @property
    def name(self) -> str:
        """The kind of lattice, *e.g.* ``cubic``."""
        return {'hP': 'hexagonal', 'hR': 'rhombohedral'}.get(self.bravais) or _FAMILIES[self.bravais[0]]


def _cross(a: Vector, b: Vector) -> Vector:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _add(*terms: tuple[float, Vector]) -> Vector:
    """The sum of vectors, each with a factor."""
    return (
        sum(factor * vector[0] for factor, vector in terms),
        sum(factor * vector[1] for factor, vector in terms),
        sum(factor * vector[2] for factor, vector in terms),
    )


def _unit(a: Vector) -> Vector:
    return _add((1 / math.sqrt(_dot(a, a)), a))


def get_equivalent(bravais: str, h: int, k: int, l: int) -> tuple[int, ...]:  # noqa: E741
    """
    The same for all reflections that are equivalent by the symmetry of the lattice.
    """
    family = bravais[0]
    if family == 'c':
        return tuple(sorted((abs(h), abs(k), abs(l))))
    if family == 't':
        return (*sorted((abs(h), abs(k))), abs(l))
    if family == 'o':
        return abs(h), abs(k), abs(l)
    if family == 'm':
        return max((h, abs(k), l), (-h, abs(k), -l))
    if bravais == 'hP':
        return (*sorted((abs(h), abs(k), abs(h + k))), abs(l))
    if bravais == 'hR':
        return max(tuple(sorted((h, k, l))), tuple(sorted((-h, -k, -l))))
    return max((h, k, l), (-h, -k, -l))


def _make_cell(rng: Random, bravais: str) -> tuple[Vector, Vector, Vector]:
    """
    The axes of a random cell. The volume for each lattice point is about the same for all, and so is the number of
    reflections.
    """
    a, b, c = 1.0, 1.0, 1.0
    alpha = beta = gamma = 90.0
    family = bravais[0]
    if family in 'ot' or bravais == 'hP':
        c = rng.choice((rng.uniform(0.65, 0.85), rng.uniform(1.2, 1.6)))
    if family == 'o':
        b = rng.uniform(1.15, 1.5)
    elif family == 'm':
        b, c, beta = rng.uniform(0.7, 1.4), rng.uniform(0.8, 1.4), rng.uniform(97, 115)
    elif family == 'a':
        b, c = rng.uniform(1.1, 1.3), rng.uniform(1.35, 1.6)
        alpha, beta, gamma = (rng.uniform(75, 86) for _ in range(3))
    elif bravais == 'hP':
        gamma = 120.0
    elif bravais == 'hR':
        alpha = beta = gamma = rng.choice((rng.uniform(65, 82), rng.uniform(97, 108)))

    cos_a, cos_b, cos_g = (math.cos(math.radians(angle)) for angle in (alpha, beta, gamma))
    sin_g = math.sin(math.radians(gamma))
    y = (cos_a - cos_b * cos_g) / sin_g
    axes = (a, 0.0, 0.0), (b * cos_g, b * sin_g, 0.0), (c * cos_b, c * y, c * math.sqrt(1 - cos_b**2 - y**2))
    volume = _dot(axes[0], _cross(axes[1], axes[2])) / len(_POINTS[bravais[1]])
    scale = 1 / (volume ** (1 / 3) * rng.uniform(0.25, 0.29))
    return _add((scale, axes[0])), _add((scale, axes[1])), _add((scale, axes[2]))


def make_crystal(rng: Random, bravais: str | None = None) -> Crystal:
    """
    A crystal with a random lattice. Its intensities have the symmetry of the lattice and follow Wilson statistics, with
    a falloff.

    :param bravais: One of :data:`BRAVAIS` (default: any).
    """
    bravais = bravais or rng.choice(BRAVAIS)
    cell = _make_cell(rng, bravais)
    volume = _dot(cell[0], _cross(cell[1], cell[2]))
    a, b, c = (_add((1 / volume, _cross(cell[i - 2], cell[i - 1]))) for i in range(3))
    n = [int(math.sqrt(_dot(axis, axis)) * 1.02) for axis in cell]
    is_present = _PRESENT[bravais[1]]
    strengths: dict[tuple[int, ...], float] = {}
    reflections = []
    for h in range(-n[0], n[0] + 1):
        for k in range(-n[1], n[1] + 1):
            for l in range(-n[2], n[2] + 1):  # noqa: E741
                if not is_present(h, k, l) or h == k == l == 0:
                    continue
                q = h * a[0] + k * b[0] + l * c[0], h * a[1] + k * b[1] + l * c[1], h * a[2] + k * b[2] + l * c[2]
                q2 = _dot(q, q)
                if q2 > 1.04:
                    continue
                key = get_equivalent(bravais, h, k, l)
                if key not in strengths:
                    strengths[key] = -math.log(1 - rng.random())
                reflections.append(Reflection((h, k, l), q, strengths[key] * math.exp(-1.9 * q2)))
    return Crystal(bravais, cell, reflections)


def draw_diffraction(rng: Random, bravais: str | None = None) -> Picture:
    """
    A single crystal, less than 2° from a zone axis: the reflections that are close to the Ewald sphere.
    """
    crystal = make_crystal(rng, bravais)
    zones = [(0, 0, 1), (0, 0, 1), (1, 0, 0), (1, 1, 0)]
    if crystal.bravais[0] == 'c' or crystal.bravais == 'hR':
        zones += [(1, 1, 1), (1, 1, 1)]
    zone = rng.choice(zones)
    beam = _unit(_add(*zip(zone, crystal.cell)))
    x = _unit(_cross(beam, (0.31, 0.83, 0.46)))  # any other direction
    y = _cross(beam, x)
    turn, side, tilt = rng.uniform(0, math.tau), rng.uniform(0, math.tau), math.tan(math.radians(rng.uniform(0, 2)))
    beam = _unit(_add((1, beam), (tilt * math.cos(side), x), (tilt * math.sin(side), y)))
    x = _unit(_cross(beam, y))
    y = _cross(beam, x)
    x, y = _add((math.cos(turn), x), (math.sin(turn), y)), _add((-math.sin(turn), x), (math.cos(turn), y))

    radius = 6.0  # of the Ewald sphere
    spots = []
    for _, q, intensity in crystal.reflections:
        distance = radius - math.sqrt(_dot(q, q) + 2 * radius * _dot(q, beam) + radius**2)
        if abs(distance) < 0.2:
            spots.append((_dot(q, x), _dot(q, y), intensity * math.exp(-((distance / 0.075) ** 2))))
    canvas = Canvas()
    # The strongest spots are cut off, as on a detector
    top = sorted(intensity for *_, intensity in spots)[-min(3, len(spots))]
    for qx, qy, intensity in spots:
        size = min(1.0, intensity / top) ** 0.6
        if size >= 0.1 and math.hypot(qx, qy) <= 1:
            place = WIDTH / 2 + RADIUS * qx, RADIUS + RADIUS * qy
            canvas.disc(*place, 0.4 if size < 0.28 else 1 if size < 0.55 else 1.5, min(1.0, (size - 0.1) / 0.8))
    return f'{crystal.name} crystal', canvas.to_lines()


def draw_snowflake(rng: Random) -> Picture:
    """
    A hexagonal crystal for the holidays. Its lattice and symmetry are real, but the strongest reflections were chosen to
    look like a snowflake: arms, with branches at some orders.
    """
    orders, spacing = 5, 4.15
    turn = rng.choice((0, math.pi / 2))
    branches = {order: rng.randint(1, order // 2 + 1) for order in rng.sample((2, 3, 4, 5), 2)}
    canvas = Canvas()
    for h in range(-orders, orders + 1):
        for k in range(-orders, orders + 1):
            x = spacing * (h * math.cos(turn) + k * math.cos(turn + math.pi / 3))
            y = spacing * (h * math.sin(turn) + k * math.sin(turn + math.pi / 3))
            q = math.hypot(x, y) / spacing
            if h == k == 0 or q > orders + 0.01:
                continue
            # The same for equivalent reflections: how far it is from an arm, and where its branch starts
            away, _, along = sorted((abs(h), abs(k), abs(h + k)))
            place = WIDTH / 2 + x, RADIUS + y
            if away == 0:
                canvas.disc(*place, 1.5 if along < orders else 1, 1 - 0.45 * (along - 1) / orders)
            elif away <= branches.get(along - away, 0):
                canvas.disc(*place, 1, 0.5 - 0.3 * q / orders)
            else:
                canvas.dot(*place, 0.0)
    return 'hexagonal crystal', canvas.to_lines()


def draw_powder(rng: Random, bravais: str | None = None) -> Picture:
    """
    The powder of a crystal. Equivalent reflections overlap, which gives their multiplicity.
    """
    crystal = make_crystal(rng, bravais)
    n, zoom, width = 200, 0.68, 0.02
    profile = [0.0] * (n + 1)
    for _, q, intensity in crystal.reflections:
        r = math.sqrt(_dot(q, q)) / zoom
        for i in range(max(0, int((r - 0.05) * n)), min(n, int((r + 0.05) * n)) + 1):
            # Each ring is spread over a sphere in reciprocal space
            profile[i] += intensity / r**2 * math.exp(-(((i / n - r) / width) ** 2))
    top = max(profile)
    values = [math.sqrt(value / top) + 0.007 for value in profile]
    return f'{crystal.name} powder', expose(
        rng, lambda qx, qy: values[round(math.hypot(qx, qy) * n)], photons=380, beamstop=0.1
    )


def draw_cell(rng: Random, bravais: str | None = None) -> Picture:
    """
    A unit cell with its lattice points.
    """
    crystal = make_crystal(rng, bravais)
    turn, lean = rng.choice((0.35, 0.5, 1.05)) + rng.uniform(-0.1, 0.1), rng.uniform(0.3, 0.45)

    def project(point: Vector) -> Vector:
        """The place on the picture (x, y) and the depth."""
        x, y, z = _add(*((part - 0.5, axis) for part, axis in zip(point, crystal.cell)))
        x, y = x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)
        return x, -(z * math.cos(lean) + y * math.sin(lean)), y * math.cos(lean) - z * math.sin(lean)

    corners = {(i, j, k): project((i, j, k)) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    size = max(max(abs(x) / (WIDTH / 2 - 3), abs(y) / (HEIGHT / 2 - 3)) for x, y, _ in corners.values())

    def place(point: Vector) -> tuple[float, float]:
        return WIDTH / 2 + point[0] / size, HEIGHT / 2 + point[1] / size

    canvas = Canvas()
    hidden = max(corners, key=lambda corner: corners[corner][2])
    for corner, point in corners.items():
        for axis in range(3):
            if corner[axis] == 0:
                other = (*corner[:axis], 1, *corner[axis + 1 :])
                step = 2.6 if hidden in (corner, other) else 0.7
                canvas.line(place(point), place(corners[other]), 0.25, step)
    for i, origin in enumerate(_POINTS[crystal.bravais[1]]):
        for corner in corners:
            point = origin[0] + corner[0], origin[1] + corner[1], origin[2] + corner[2]
            if max(point) <= 1:
                canvas.disc(*place(project(point)), 2 if i else 1.5, 1.0 if i else 0.7)
    return f'{crystal.name} unit cell', canvas.to_lines()
