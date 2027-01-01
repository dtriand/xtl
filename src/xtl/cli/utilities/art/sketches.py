"""
Pictures of other things than scattering patterns.
"""

import math
from random import Random

from xtl.cli.utilities.art.canvas import HEIGHT, RADIUS, WIDTH, Canvas, Picture, iter_pixels
from xtl.cli.utilities.art.physics import (
    ORBITALS,
    Vector,
    choose,
    combine,
    get_amino_acids,
    get_density,
    make_crystal,
    turn,
)


def draw_log(rng: Random) -> Picture:
    """
    The rings of a log, for the program that looks after logs.
    """
    # The oldest ring isn't in the middle
    off = rng.uniform(-2, 2), rng.uniform(-2, 2)
    phases = [rng.uniform(0, math.tau) for _ in range(3)]
    rings, radius = [], 2.0
    while radius < 18.5:
        rings.append(radius)
        radius += rng.choice((2, 2.4, 3, 3.6))

    canvas = Canvas()
    bark = 21.2
    for radius, strength in [*((ring, 0.85 - 0.6 * ring / 19) for ring in rings), (20.3, 0.0), (bark, 0.0)]:
        share = 1 - radius / bark
        x, y = WIDTH / 2 + off[0] * share, RADIUS + off[1] * share
        for i in range(160):
            angle = math.tau * i / 160
            uneven = 0.05 * math.sin(2 * angle + phases[0]) + 0.03 * math.sin(3 * angle + phases[1])
            r = radius * (1 + uneven + 0.02 * math.sin(5 * angle + phases[2]))
            canvas.dot(x + r * math.cos(angle), y + r * math.sin(angle), strength)
    crack = rng.uniform(0, math.tau)
    for i in range(3, 20):
        canvas.erase(WIDTH / 2 + off[0] + i * math.cos(crack), RADIUS + off[1] + i * math.sin(crack), 0.4 + i / 20)
    return f'{len(rings)}-year-old log', canvas.to_lines()


def draw_experiment(rng: Random) -> Picture:
    """
    A beam that hits a crystal in front of a detector, from the side.
    """
    canvas, y = Canvas(), RADIUS
    crystal, detector = 14, rng.randint(38, 43)
    canvas.line((0, y), (crystal, y), 1.0)
    canvas.line((crystal, y), (detector - 2, y), 0.15, step=3)
    # A crystal with four or six faces
    faces, turn, size = rng.choice((4, 6)), rng.uniform(0, math.tau), rng.uniform(4, 5)
    normals = [(math.cos(turn + math.tau * i / faces), math.sin(turn + math.tau * i / faces)) for i in range(faces)]
    for dx in range(-7, 8):
        for dy in range(-7, 8):
            if all(dx * nx + dy * ny <= size * math.cos(math.pi / faces) for nx, ny in normals):
                canvas.dot(crystal + dx, y + dy, 1.0)
    for x in (detector, detector + 1):
        canvas.line((x, 1), (x, HEIGHT - 2), 0.1)
    for side in (-1, 1):
        height = rng.uniform(4, 7)
        while height < RADIUS - 3:
            strength = rng.uniform(0.35, 1)
            canvas.line((crystal + 6, y + side * 2), (detector - 1, y + side * height), 0.35 * strength, step=2.2)
            canvas.disc(detector + 1.5, y + side * height, 1.5, strength)
            height += rng.uniform(4.5, 8)
    return 'diffraction experiment', canvas.to_lines()


def draw_ewald(rng: Random) -> Picture:
    """
    The Ewald construction of a square or hexagonal lattice, with the reflections on the circle.
    """
    canvas, radius = Canvas(), 14
    x0, y0 = 18, RADIUS
    for i in range(110):
        angle = math.tau * i / 110
        canvas.dot(x0 + radius * math.cos(angle), y0 + radius * math.sin(angle), 0.3)
    canvas.line((0, y0), (x0 + radius, y0), 0.3, step=2)
    turn, spacing, angle = rng.uniform(0, 1.5), rng.uniform(5.2, 6.4), rng.choice((math.pi / 2, math.pi / 3))
    for h in range(-12, 13):
        for k in range(-12, 13):
            x = x0 + radius + spacing * (h * math.cos(turn) + k * math.cos(turn + angle))
            y = y0 + spacing * (h * math.sin(turn) + k * math.sin(turn + angle))
            if (h or k) and abs(math.dist((x, y), (x0, y0)) - radius) < 0.45:
                canvas.line((x0, y0), (x, y), 0.6, step=1.6)
                canvas.disc(x, y, 1.5, 1.0)
            else:
                canvas.dot(x, y, 0.0)
    canvas.disc(x0, y0, 1, 1.0)
    return 'Ewald construction', canvas.to_lines()


def draw_cell(rng: Random, bravais: str | None = None) -> Picture:
    """
    A unit cell with its lattice points.

    :param bravais: The lattice, one of :data:`~xtl.cli.utilities.art.physics.BRAVAIS` (default: any).
    """
    crystal = make_crystal(rng, bravais)
    turn, lean = rng.choice((0.35, 0.5, 1.05)) + rng.uniform(-0.1, 0.1), rng.uniform(0.3, 0.45)

    def project(point: Vector) -> Vector:
        """The place on the picture (x, y) and the depth."""
        x, y, z = combine(*((part - 0.5, axis) for part, axis in zip(point, crystal.cell)))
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
    for i, origin in enumerate(crystal.points):
        for corner in corners:
            point = origin[0] + corner[0], origin[1] + corner[1], origin[2] + corner[2]
            if max(point) <= 1:
                canvas.disc(*place(project(point)), 2 if i else 1.5, 1.0 if i else 0.7)
    return f'{crystal.name} unit cell', canvas.to_lines()


def draw_orbital(rng: Random, orbital: str | None = None) -> Picture:
    """
    An orbital, for the program about configurations. Both signs have their own color.

    :param orbital: One of :data:`~xtl.cli.utilities.art.physics.ORBITALS` (default: any).
    """
    orbital = choose(rng, ORBITALS, orbital)
    wave, size = ORBITALS[orbital]
    turn = rng.uniform(-0.5, 0.5)
    values = {}
    for x, y, u, v in iter_pixels(last=2):
        a, b = size * (u * math.cos(turn) + v * math.sin(turn)), size * (v * math.cos(turn) - u * math.sin(turn))
        values[x, y] = wave(a, b, math.hypot(a, b))
    top = max(map(abs, values.values()))
    canvas = Canvas()
    for (x, y), value in values.items():
        if rng.random() < 1.1 * (abs(value) / top) ** 1.25:
            canvas.dot(x, y, 1.0 if value > 0 else 0.0)
    return f'{orbital} orbital', canvas.to_lines()


def draw_density(rng: Random, residue: str | None = None) -> Picture:
    """
    An amino acid in the mesh of its electron density, as in a program for building models, with some noise around it.

    :param residue: One of :func:`~xtl.cli.utilities.art.physics.get_amino_acids` (default: any).
    """
    level, border = 0.42, 5
    amino_acid = get_amino_acids()[choose(rng, get_amino_acids(), residue)]
    # Half a turn around the horizontal axis shows the other side
    tilt, direction, spin = rng.uniform(0, 0.4), rng.uniform(0, math.tau), rng.uniform(-0.25, 0.25)
    points = turn(list(amino_acid.atoms.values()), rng.choice((0, math.pi)), 0, 0)
    points = turn(points, tilt, direction, spin)
    (left, right), (top, bottom) = ((min(values), max(values)) for values in list(zip(*points))[:2])
    # In dots per Å. Small ones don't fill the picture
    scale = min(6, (WIDTH - 1 - 2 * border) / (right - left), (HEIGHT - 1 - 2 * border) / (bottom - top))
    x0, y0 = (WIDTH - 1 - scale * (left + right)) / 2, (HEIGHT - 1 - scale * (top + bottom)) / 2
    places = {name: (x0 + scale * x, y0 + scale * y) for name, (x, y, _) in zip(amino_acid.atoms, points)}

    peaks = [(x, y, rng.uniform(0.75, 1.15), 3.1) for x, y in places.values()]
    # Noise, which is rarely above the contour
    peaks += [(rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT), rng.uniform(0.25, 0.5), 2.2) for _ in range(7)]
    inside = {(x, y) for y in range(HEIGHT) for x in range(WIDTH) if get_density(peaks, x, y) > level}

    canvas = Canvas()
    for x, y in inside:
        if any((x + dx, y + dy) not in inside for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            canvas.dot(x, y, 0.15)
        elif (x + y) % 2 == 0 and ((x + y) % 4 == 0 or (x - y) % 4 == 0):
            canvas.dot(x, y, 0.05)
    for first, second in amino_acid.bonds:
        canvas.line(places[first], places[second], 1.0)
    return f'{amino_acid.name} electron density', canvas.to_lines()


def draw_peek(rng: Random) -> Picture:
    """
    Two eyes above the tree of a file with groups and datasets, for the program that looks into files.
    """
    canvas = Canvas()
    look_x, look_y = rng.choice(((-3.4, 1.9), (3.4, 1.9), (0, 3.4), (-2.8, -1.5), (2.8, -1.5), (0, 0)))
    is_dizzy = rng.random() < 0.2
    for eye, x in enumerate((15, 32)):
        for i in range(60):
            angle = math.tau * i / 60
            canvas.dot(x + 0.5 + 7.2 * math.cos(angle), 8.5 + 7.2 * math.sin(angle), 1.0)
        side = -1 if is_dizzy and eye else 1
        canvas.disc(x + 0.5 + side * look_x, 8.5 + side * look_y, 2.5, 1.0)

    # How deep each row is in the tree. The first one is the file itself
    levels = [0]
    while len(levels) < 6:
        levels.append(min(3, max(1, levels[-1] + rng.choice((1, 1, 0, -1)))))
    if max(levels) == 1:
        levels[3] = 2
    rows = [round(20 + 4.4 * i) for i in range(6)]
    datasets = 0
    for i, (level, y) in enumerate(zip(levels, rows)):
        x = 5 + 7 * level
        if level:
            parent = max(k for k in range(i) if levels[k] == level - 1)
            canvas.line((x - 6, rows[parent] + 2), (x - 6, y), 0.05)
            canvas.line((x - 6, y), (x - 3, y), 0.05)
        if i < 5 and levels[i + 1] > level:
            canvas.disc(x, y, 1.5, 0.4)
            canvas.line((x + 4, y), (x + rng.randint(8, 14), y), 0.4)
        else:
            datasets += 1
            end = min(WIDTH - 2, x + rng.randint(6, 15))
            canvas.line((x, y), (end, y), 0.95)
            canvas.line((x, y + 1), (end, y + 1), 0.95)
    return f'{datasets} dataset{"s" if datasets > 1 else ""}', canvas.to_lines()
