"""
Small-angle scattering of common shapes, with their curves.
"""

from collections.abc import Callable
import math
from random import Random

from xtl.cli.utilities.art.canvas import COLUMNS, Canvas, Picture, expose

Intensity = Callable[[float, float], float]
"""The intensity at a position (qx, qy)"""

CURVE_ROWS = 5
_BACKGROUND = 2e-5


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


SHAPES: dict[str, tuple[Callable[[Random], Intensity], float]] = {
    'spheres': (_sphere, 0.31),
    'hollow shells': (_hollow_shell, 0.31),
    'flexible chains': (_flexible_chain, 0.45),
    'crowded spheres': (_crowded_spheres, 0.45),
    'lamellar phase': (_lamellar_stack, 0.45),
    'hexagonal phase': (_hexagonal_phase, 0.45),
    'aligned rods': (_aligned_rods, 0.31),
    'aligned ellipsoids': (_aligned_ellipsoids, 0.31),
}
"""The shapes, and the power of their intensity that is drawn: without it, only the center would be visible"""


def _draw_curve(intensity: Intensity) -> Canvas:
    """
    The logarithm of the intensity against q, averaged over all directions.
    """
    canvas = Canvas(COLUMNS, CURVE_ROWS)
    directions = [(math.cos(i * math.pi / 24), math.sin(i * math.pi / 24)) for i in range(24)]
    n = canvas.width * 3
    values = []
    for i in range(n):
        q = 0.04 + 0.96 * i / (n - 1)
        values.append(math.log10(sum(intensity(q * x, q * y) for x, y in directions) / len(directions)))
    top = max(values)
    span = min(5.0, max(2.0, top - min(values)))
    before = None
    for i, value in enumerate(values):
        y = min(canvas.height - 1, round((top - value) / span * (canvas.height - 1)))
        canvas.line((i // 3, y if before is None else before), (i // 3, y), 1.0)
        before = y
    return canvas


def draw_saxs(rng: Random, shape: str | None = None) -> Picture:
    """
    An image, with its curve below.

    :param shape: One of :data:`SHAPES` (default: any).
    """
    shape = shape or rng.choice(list(SHAPES))
    make, power = SHAPES[shape]
    intensity = make(rng)
    image = expose(rng, lambda qx, qy: intensity(qx, qy) ** power, photons=340, beamstop=0.1)
    return shape, [*image, *_draw_curve(intensity).to_lines()]
