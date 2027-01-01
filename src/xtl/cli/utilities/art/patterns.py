"""
Scattering patterns, as on a round detector.
"""

import math
from random import Random

from xtl.cli.utilities.art.canvas import COLUMNS, RADIUS, WIDTH, Canvas, Picture, expose
from xtl.cli.utilities.art.physics import (
    FOLDS,
    SHAPES,
    Intensity,
    average,
    choose,
    find_spots,
    make_cluster,
    make_crystal,
    make_powder,
    scatter,
)

CURVE_ROWS = 5
"""Size of the curve below a small-angle pattern, in characters"""

# Where the first spots of a cluster are on the detector, and how many photons it takes to see them, if not as for others
_FIRST_SPOTS = {7: 0.77}
_PHOTONS = {5: 240, 7: 270}

# The power of the intensity that is drawn, since only the center would be visible without it
_POWER = 0.45
_LOW_POWERS = {'spheres': 0.31, 'hollow shells': 0.31, 'aligned rods': 0.31, 'aligned ellipsoids': 0.31}


def draw_diffraction(rng: Random, bravais: str | None = None) -> Picture:
    """
    The spots of a single crystal.

    :param bravais: The lattice, one of :data:`~xtl.cli.utilities.art.physics.BRAVAIS` (default: any).
    """
    crystal = make_crystal(rng, bravais)
    spots = find_spots(rng, crystal)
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
    A hexagonal crystal. Its lattice and symmetry are real, but the strongest reflections were chosen to look like a
    snowflake: arms, with branches at some orders.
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
    The rings of a powder.

    :param bravais: The lattice, one of :data:`~xtl.cli.utilities.art.physics.BRAVAIS` (default: any).
    """
    crystal = make_crystal(rng, bravais)
    rings = make_powder(crystal)
    image = expose(rng, lambda qx, qy: math.sqrt(rings(qx, qy)) + 0.007, photons=380, beamstop=0.1)
    return f'{crystal.name} powder', image


def draw_clusters(rng: Random, fold: int | None = None) -> Picture:
    """
    The raw image of a single cluster with its axis along the beam, as it is before a correlation.

    :param fold: The symmetry, one of :data:`~xtl.cli.utilities.art.physics.FOLDS` (default: any).
    """
    fold = choose(rng, FOLDS, fold)
    particles = make_cluster(rng, fold)
    # The first spots are at |q| = 7.3 for neighbors at a distance of 1
    scale = 7.3 / _FIRST_SPOTS.get(fold, rng.uniform(0.54, 0.6))

    def intensity(qx: float, qy: float) -> float:
        q = math.hypot(qx, qy)
        peaks = scatter(particles, scale * qx, scale * qy) * math.exp(-0.8 * q * q)
        return peaks + 0.12 * math.exp(-5 * q) + 0.007

    return f'{fold}-fold cluster', expose(rng, intensity, _PHOTONS.get(fold, 200))


def draw_saxs(rng: Random, shape: str | None = None) -> Picture:
    """
    The small-angle scattering of a shape, with its curve below.

    :param shape: One of :data:`~xtl.cli.utilities.art.physics.SHAPES` (default: any).
    """
    shape = choose(rng, SHAPES, shape)
    intensity = SHAPES[shape](rng)
    power = _LOW_POWERS.get(shape, _POWER)
    image = expose(rng, lambda qx, qy: intensity(qx, qy) ** power, photons=340, beamstop=0.1)
    return shape, [*image, *_draw_curve(intensity).to_lines()]


def _draw_curve(intensity: Intensity) -> Canvas:
    """
    The logarithm of the intensity against q.
    """
    canvas = Canvas(COLUMNS, CURVE_ROWS)
    n = canvas.width * 3
    values = [math.log10(average(intensity, 0.04 + 0.96 * i / (n - 1))) for i in range(n)]
    top = max(values)
    span = min(5.0, max(2.0, top - min(values)))
    before = None
    for i, value in enumerate(values):
        y = min(canvas.height - 1, round((top - value) / span * (canvas.height - 1)))
        canvas.line((i // 3, y if before is None else before), (i // 3, y), 1.0)
        before = y
    return canvas
