"""
The calculations behind the generated pictures: crystals, clusters, small-angle scattering, orbitals and electron
density. Nothing here draws or knows about dots, see :mod:`xtl.cli.utilities.art.patterns` and
:mod:`xtl.cli.utilities.art.sketches` for that.

They are for decorations: positions and symmetries are right, but units and scales are arbitrary.
"""

import cmath
from collections.abc import Callable, Iterable
from functools import cache
import json
import math
from random import Random
from typing import NamedTuple, TypeVar

from xtl.assets import ASSETS

Intensity = Callable[[float, float], float]
"""The intensity at a position (qx, qy)"""


Option = TypeVar('Option')


def choose(rng: Random, options: Iterable[Option], choice: Option | None = None) -> Option:
    """
    One of some options, either at random or the given one. All other random numbers are the same in both cases.
    """
    at_random = rng.choice(list(options))
    return at_random if choice is None else choice


# Vectors

Vector = tuple[float, float, float]


def combine(*terms: tuple[float, Vector]) -> Vector:
    """
    The sum of vectors, each with a factor.
    """
    return (
        sum(factor * vector[0] for factor, vector in terms),
        sum(factor * vector[1] for factor, vector in terms),
        sum(factor * vector[2] for factor, vector in terms),
    )


def _cross(a: Vector, b: Vector) -> Vector:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(a: Vector) -> Vector:
    return combine((1 / math.sqrt(_dot(a, a)), a))


def turn(points: list[Vector], tilt: float, direction: float, spin: float) -> list[Vector]:
    """
    Turn points around the origin.

    :param points: The points.
    :param tilt: By how much they are turned away from the viewer.
    :param direction: Around which axis in the plane of the picture, as its angle.
    :param spin: By how much they are turned in the plane after that.
    """
    ux, uy = math.cos(direction), math.sin(direction)
    cos, sin, cos_spin, sin_spin = math.cos(tilt), math.sin(tilt), math.cos(spin), math.sin(spin)
    turned = []
    for x, y, z in points:
        along = (ux * x + uy * y) * (1 - cos)
        x1, y1, z1 = x * cos + uy * z * sin + ux * along, y * cos - ux * z * sin + uy * along, z * cos
        z1 += (ux * y - uy * x) * sin
        turned.append((x1 * cos_spin - y1 * sin_spin, x1 * sin_spin + y1 * cos_spin, z1))
    return turned


# Crystals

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

    @property
    def points(self) -> tuple[Vector, ...]:
        """The lattice points in the cell, in fractions of its axes."""
        return _POINTS[self.bravais[1]]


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
    return combine((scale, axes[0])), combine((scale, axes[1])), combine((scale, axes[2]))


def make_crystal(rng: Random, bravais: str | None = None) -> Crystal:
    """
    A crystal with a random lattice. Its intensities have the symmetry of the lattice and follow Wilson statistics, with
    a falloff.

    :param bravais: One of :data:`BRAVAIS` (default: any).
    """
    bravais = choose(rng, BRAVAIS, bravais)
    cell = _make_cell(rng, bravais)
    volume = _dot(cell[0], _cross(cell[1], cell[2]))
    a, b, c = (combine((1 / volume, _cross(cell[i - 2], cell[i - 1]))) for i in range(3))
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


def find_spots(rng: Random, crystal: Crystal) -> list[tuple[float, float, float]]:
    """
    The reflections of a crystal that are close to the Ewald sphere, if the beam is less than 2° from a zone axis.

    :return: For each, its position (qx, qy) on the detector and its intensity.
    """
    zones = [(0, 0, 1), (0, 0, 1), (1, 0, 0), (1, 1, 0)]
    if crystal.bravais[0] == 'c' or crystal.bravais == 'hR':
        zones += [(1, 1, 1), (1, 1, 1)]
    zone = rng.choice(zones)
    beam = _unit(combine(*zip(zone, crystal.cell)))
    x = _unit(_cross(beam, (0.31, 0.83, 0.46)))  # any other direction
    y = _cross(beam, x)
    turn, side, tilt = rng.uniform(0, math.tau), rng.uniform(0, math.tau), math.tan(math.radians(rng.uniform(0, 2)))
    beam = _unit(combine((1, beam), (tilt * math.cos(side), x), (tilt * math.sin(side), y)))
    x = _unit(_cross(beam, y))
    y = _cross(beam, x)
    x, y = combine((math.cos(turn), x), (math.sin(turn), y)), combine((-math.sin(turn), x), (math.cos(turn), y))

    radius = 6.0  # of the Ewald sphere
    spots = []
    for _, q, intensity in crystal.reflections:
        distance = radius - math.sqrt(_dot(q, q) + 2 * radius * _dot(q, beam) + radius**2)
        if abs(distance) < 0.2:
            spots.append((_dot(q, x), _dot(q, y), intensity * math.exp(-((distance / 0.075) ** 2))))
    return spots


def make_powder(crystal: Crystal) -> Intensity:
    """
    The rings of a powder, up to 1 for the strongest. Equivalent reflections overlap, which gives their multiplicity.
    """
    n, zoom, width = 200, 0.68, 0.02
    profile = [0.0] * (n + 1)
    for _, q, intensity in crystal.reflections:
        r = math.sqrt(_dot(q, q)) / zoom
        for i in range(max(0, int((r - 0.05) * n)), min(n, int((r + 0.05) * n)) + 1):
            # Each ring is spread over a sphere in reciprocal space
            profile[i] += intensity / r**2 * math.exp(-(((i / n - r) / width) ** 2))
    top = max(profile)
    return lambda qx, qy: profile[round(math.hypot(qx, qy) * n)] / top


# Clusters

FOLDS = range(2, 8)
"""The symmetries of clusters"""

# Rings of particles for the symmetries that no lattice has: their radii and angles (in degrees). Those for 5 are where
#  density waves with that symmetry add up, as in a quasicrystal, and those for 7 were found by a search for the clearest
#  spots
_RINGS = {
    5: ((2.76, 18.0), (2.76, 54.0), (1.72, 18.0), (1.72, 54.0), (0.92, 54.0), (2.28, 36.0)),
    7: ((3.2, 8.57), (3.2, -8.57), (1.15, 0.0), (1.7, 25.71), (2.25, 0.0), (2.75, 25.71)),
}


def make_cluster(rng: Random, fold: int) -> list[complex]:
    """
    The positions of the particles in a cluster, with a distance of about 1 between neighbors.

    :param fold: The symmetry, one of :data:`FOLDS`.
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


def scatter(particles: list[complex], qx: float, qy: float) -> float:
    """
    The scattering of particles, ``|sum of exp(iqr)|^2``, up to 1. It is the same on opposite sides, so odd symmetries
    have twice as many spots.
    """
    waves = sum(cmath.exp(1j * (qx * particle.real + qy * particle.imag)) for particle in particles)
    return abs(waves / len(particles)) ** 2


# Small-angle scattering

_BACKGROUND = 2e-5

_DIRECTIONS = [(math.cos(i * math.pi / 24), math.sin(i * math.pi / 24)) for i in range(24)]


def _ball(u: float) -> float:
    """The form factor of a sphere, at u = qR."""
    return 3 * (math.sin(u) - u * math.cos(u)) / u**3 if u > 1e-3 else 1.0


def _bessel(u: float) -> float:
    """``2 J1(u) / u``, the form factor of a circle."""
    total = term = 1.0
    for k in range(1, 40):
        term *= -(u * u / 4) / (k * (k + 1))
        total += term
    return total


def get_bessel(order: int, u: float) -> float:
    """
    The Bessel function of the first kind, from its integral. Good for ``u`` up to about 40.
    """
    steps = 48
    angles = [math.pi * (i + 0.5) / steps for i in range(steps)]
    return sum(math.cos(order * angle - u * math.sin(angle)) for angle in angles) / steps


def _structure_factor(qd: float, fraction: float) -> float:
    """The structure factor of hard spheres (Percus-Yevick), at the distance of their centers d."""
    x, f = qd, fraction
    a = (1 + 2 * f) ** 2 / (1 - f) ** 4
    b = -6 * f * (1 + f / 2) ** 2 / (1 - f) ** 4
    c = f * a / 2
    sin, cos = math.sin(x), math.cos(x)
    g = a * (sin - x * cos) / x**2
    g += b * (2 * x * sin + (2 - x**2) * cos - 2) / x**3
    g += c * (-(x**4) * cos + 4 * ((3 * x**2 - 6) * cos + (x**3 - 6 * x) * sin + 6)) / x**5
    return 1 / (1 + 24 * f * g / x)


def _make_isotropic(profile: Callable[[float], float]) -> Intensity:
    """The same in all directions. The profile is only calculated once for each radius."""
    n = 240
    values = [profile(max(i, 1) / n) for i in range(n + 2)]
    return lambda qx, qy: values[round(math.hypot(qx, qy) * n)]


def _sphere(rng: Random) -> Intensity:
    size = rng.uniform(10, 11.5)
    return _make_isotropic(lambda q: _ball(size * q) ** 2 + _BACKGROUND)


def _hollow_shell(rng: Random) -> Intensity:
    size, inside = rng.uniform(15, 18), 0.82
    volume = inside**3
    return _make_isotropic(
        lambda q: ((_ball(size * q) - volume * _ball(size * inside * q)) / (1 - volume)) ** 2 + _BACKGROUND
    )


def _flexible_chain(rng: Random) -> Intensity:
    size = rng.uniform(6, 8)

    def debye(q: float) -> float:
        x = (size * q) ** 2
        return 2 * (math.exp(-x) + x - 1) / x**2 if x > 1e-4 else 1.0

    return _make_isotropic(debye)


def _crowded_spheres(rng: Random) -> Intensity:
    size = rng.uniform(6.2, 7)
    return _make_isotropic(lambda q: _ball(size * q) ** 2 * _structure_factor(2 * size * max(q, 0.01), 0.4) + 1e-4)


def _make_peaks(first: float, positions: tuple[float, ...]) -> Intensity:
    """Sharp rings. Their positions are relative to the first."""

    def profile(q: float) -> float:
        peaks = sum(math.exp(-1.1 * (p - 1) - ((q - first * p) / 0.024) ** 2) for p in positions)
        return peaks + 0.012 * math.exp(-3 * q) + 0.001

    return _make_isotropic(profile)


def _lamellar_stack(rng: Random) -> Intensity:
    return _make_peaks(rng.uniform(0.29, 0.32), (1, 2, 3))


def _hexagonal_phase(rng: Random) -> Intensity:
    return _make_peaks(rng.uniform(0.33, 0.37), (1, math.sqrt(3), 2, math.sqrt(7)))


def _aligned_rods(rng: Random) -> Intensity:
    angle, size, length, spread = rng.uniform(0, math.pi), rng.uniform(7.5, 9), 45, 0.12
    x, y, width = math.cos(angle), math.sin(angle), 2 * math.sqrt(math.pi) / length
    across = [_bessel(i / 20) ** 2 for i in range(int(20 * size) + 2)]

    def intensity(qx: float, qy: float) -> float:
        # A streak across the rods, which is wider further out since not all have the same direction
        along = qx * x + qy * y
        total = width**2 + (spread * math.hypot(qx, qy)) ** 2
        streak = width / math.sqrt(total) * math.exp(-(along**2) / total)
        return across[round(20 * size * abs(qy * x - qx * y))] * streak + _BACKGROUND

    return intensity


def _aligned_ellipsoids(rng: Random) -> Intensity:
    angle, ratio, size = rng.uniform(0, math.pi), rng.uniform(1.9, 2.4), 10
    x, y = math.cos(angle), math.sin(angle)
    long, short = size * math.sqrt(ratio), size / math.sqrt(ratio)
    return lambda qx, qy: _ball(math.hypot(long * (qx * x + qy * y), short * (qy * x - qx * y))) ** 2 + _BACKGROUND


SHAPES: dict[str, Callable[[Random], Intensity]] = {
    'spheres': _sphere,
    'hollow shells': _hollow_shell,
    'flexible chains': _flexible_chain,
    'crowded spheres': _crowded_spheres,
    'lamellar phase': _lamellar_stack,
    'hexagonal phase': _hexagonal_phase,
    'aligned rods': _aligned_rods,
    'aligned ellipsoids': _aligned_ellipsoids,
}
"""Functions that make the intensity of a shape, with a random size"""


def average(intensity: Intensity, q: float) -> float:
    """
    The intensity at a distance q from the center, averaged over all directions.
    """
    return sum(intensity(q * x, q * y) for x, y in _DIRECTIONS) / len(_DIRECTIONS)


# Orbitals

ORBITALS: dict[str, tuple[Callable[[float, float, float], float], float]] = {
    '1s': (lambda x, z, r: math.exp(-r), 5),
    '2p z': (lambda x, z, r: z * math.exp(-r / 2), 9),
    '3p z': (lambda x, z, r: z * (6 - r) * math.exp(-r / 3), 18),
    '3d xz': (lambda x, z, r: x * z * math.exp(-r / 3), 16),
    '3d z²': (lambda x, z, r: (2 * z * z - x * x) * math.exp(-r / 3), 17),
    '4f z³': (lambda x, z, r: z * (2 * z * z - 3 * x * x) * math.exp(-r / 4), 25),
    '4f x³': (lambda x, z, r: x * (x * x - 3 * z * z) * math.exp(-r / 4), 25),
}
"""Orbitals of hydrogen in a plane through the nucleus, not normalized, and the radius up to which they are seen"""


# Electron density


class AminoAcid(NamedTuple):
    """
    The atoms of a residue without hydrogens, in the view that shows the most of it.
    """

    name: str
    """Its three letters, *e.g.* ``Phe``"""

    atoms: dict[str, Vector]
    """Their positions by name, in Å: to the right, down, and towards the viewer"""

    bonds: list[tuple[str, str]]


@cache
def get_amino_acids() -> dict[str, AminoAcid]:
    """
    The 20 standard amino acids by name, from ``assets/art/molecules/amino_acids.json``, which
    :mod:`xtl.cli.utilities.art.tools.amino_acids` makes.
    """
    entries = json.loads((ASSETS / 'art' / 'molecules' / 'amino_acids.json').read_text(encoding='utf-8'))
    return {name: AminoAcid(name, **entry) for name, entry in entries.items()}


def get_density(peaks: list[tuple[float, float, float, float]], x: float, y: float) -> float:
    """
    The electron density at a position.

    :param peaks: The position (x, y), height and width of each peak.
    """
    return sum(height * math.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * width**2)) for px, py, height, width in peaks)
