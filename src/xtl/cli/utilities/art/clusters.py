"""
Raw images of single clusters with a 2- to 7-fold axis along the beam, as they are before a correlation.
"""

import cmath
import math
from operator import mul
from random import Random

from xtl.cli.utilities.art.canvas import HEIGHT, RADIUS, WIDTH, Picture, expose

FOLDS = range(2, 8)

# Rings of particles for the symmetries that no lattice has: their radii and angles (in degrees). Those for 5 are where
#  density waves with that symmetry add up, as in a quasicrystal, and those for 7 were found by a search for the clearest
#  spots
_RINGS = {
    5: ((2.76, 18.0), (2.76, 54.0), (1.72, 18.0), (1.72, 54.0), (0.92, 54.0), (2.28, 36.0)),
    7: ((3.2, 8.57), (3.2, -8.57), (1.15, 0.0), (1.7, 25.71), (2.25, 0.0), (2.75, 25.71)),
}

# The first spots are at |q| = 7.3 for neighbors at a distance of 1. Where that is on the detector, and how many photons
#  it takes to see them
_FIRST_SPOTS = {7: 0.77}
_PHOTONS = {5: 240, 7: 270}


def make_cluster(fold: int, rng: Random) -> list[complex]:
    """
    The positions of the particles, with a distance of about 1 between neighbors.
    """
    turn = rng.uniform(0, math.tau)
    if fold == 2:
        a, b = cmath.rect(1, turn), cmath.rect(rng.uniform(1.3, 1.6), turn + math.pi / 2)
        return [m * a + n * b for m in range(-2, 3) for n in range(-1, 2)]
    if fold in _RINGS:
        rings = [cmath.rect(radius, turn + math.radians(angle)) for radius, angle in _RINGS[fold]]
        return [0j] + [ring * cmath.rect(1, math.tau * i / fold) for ring in rings for i in range(fold)]
    # A piece of a lattice, in as many sectors
    arms = [cmath.rect(1, turn + math.tau * i / fold) for i in range(fold)]
    return [0j] + [m * arms[i] + n * arms[(i + 1) % fold] for i in range(fold) for m in (1, 2) for n in range(3 - m)]


def draw_clusters(rng: Random, fold: int | None = None) -> Picture:
    """
    The scattering of a cluster, ``|sum of exp(iqr)|^2``. It is the same on opposite sides, so odd symmetries have twice
    as many spots.

    :param fold: The symmetry (default: any of :data:`FOLDS`).
    """
    fold = fold or rng.choice(FOLDS)
    particles = make_cluster(fold, rng)
    scale = 7.3 / _FIRST_SPOTS.get(fold, rng.uniform(0.54, 0.6))
    # exp(iqr) is the product of a part for the column and one for the row
    columns = [
        [cmath.exp(1j * scale * (x + 0.5 - WIDTH / 2) / RADIUS * particle.real) for particle in particles]
        for x in range(WIDTH)
    ]
    rows = [
        [cmath.exp(1j * scale * (y + 0.5 - RADIUS) / RADIUS * particle.imag) for particle in particles]
        for y in range(HEIGHT)
    ]

    def scatter(qx: float, qy: float) -> float:
        waves = sum(map(mul, columns[int(qx * RADIUS + WIDTH / 2)], rows[int(qy * RADIUS + RADIUS)]))
        q = math.hypot(qx, qy)
        peaks = abs(waves / len(particles)) ** 2 * math.exp(-0.8 * q * q)
        return peaks + 0.12 * math.exp(-5 * q) + 0.007

    return f'{fold}-fold cluster', expose(rng, scatter, _PHOTONS.get(fold, 200))
