"""
Pictures mostly in blue and red, the colors of the logo. They are a bit larger than the others.
"""

import math
from random import Random
from urllib.parse import quote, urlencode

from xtl.cli.utilities.art.canvas import Canvas, Picture, Point
from xtl.cli.utilities.art.drawing import Cell, Ink
from xtl.cli.utilities.art.physics import choose, get_bessel, get_density

COLUMNS, ROWS = 26, 15
"""Size of these pictures, in characters"""

WIDTH, HEIGHT = COLUMNS * 2, ROWS * 4
"""Their size in dots"""

STATES = ('alive', 'dead')
"""What the cat can be"""

_X, _Y = WIDTH / 2, HEIGHT / 2


def draw_fireworks(rng: Random) -> Picture:
    canvas = Canvas(COLUMNS, ROWS)
    for x, y, size, color in ((14, 19, 14, 'blue'), (38, 15, 13, 'red'), (34, 40, 11, 'blue'), (12, 43, 9, 'red')):
        n = rng.choice((14, 16, 18))
        for i in range(n):
            angle = math.tau * i / n + rng.uniform(-0.07, 0.07)
            length = size * rng.uniform(0.82, 1)
            for r in range(4, int(length) + 1):
                # Solid at the end, and falling a bit
                if r > length * 0.6 or r % 2:
                    place = x + r * math.cos(angle), y + r * math.sin(angle) + 0.015 * r * r
                    canvas.dot(*place, 1 - 0.8 * r / size, color)
        canvas.disc(x, y, 1.6, color=color)
        for i in range(0, 60, 3):
            canvas.dot(x + (_X - x) * i / 90, y + size + 4 + i, 0.1, color)
    return 'Happy new year!', canvas.to_lines()


_DICE = {
    '1': '... .#. ...',
    '2': '#.. ... ..#',
    '3': '#.. .#. ..#',
    '4': '#.# ... #.#',
    '5': '#.# .#. #.#',
    '6': '#.# #.# #.#',
    '7': '#.# ### #.#',
    '8': '### #.# ###',
    '9': '### ### ###',
}
"""Each digit as that many dots, in three rows"""


def draw_pi(rng: Random) -> Picture:
    canvas = Canvas(COLUMNS, ROWS)
    canvas.line((10, 17), (42, 17), radius=2.4, color='blue')
    canvas.line((10, 17.5), (7, 22), radius=1.8, color='blue')
    for i in range(90):
        t = i / 89
        canvas.disc(20 - 4 * t * t, 18 + t * 26, 2.2, 1 - t, 'blue')
        foot = (max(0, t - 0.75) * 4) ** 2 * 5, (max(0, t - 0.88) * 8) ** 2 * 3
        canvas.disc(33 + foot[0], 18 + t * 26 - foot[1], 2.2, 1 - t, 'blue')
    digits = '314159265358979323846264'
    for i, digit in enumerate(digits):
        angle = math.tau * i / len(digits) - math.pi / 2
        x, y = _X + 24.6 * math.cos(angle), _Y + 27.5 * math.sin(angle)
        for j, letter in enumerate(_DICE[digit].replace(' ', '')):
            if letter == '#':
                canvas.dot(x + j % 3 - 1, y + j // 3 - 1, int(digit) / 9, 'red')
    return 'π = 3.14159…', canvas.to_lines()


_ISSUE = """\
🎉 xtl is {age} today, but its cake only has space for ten candles 🕯️

- [ ] 🧁 Bake a bigger cake (📖 the recipe is `draw_cake()` in `xtl.cli.utilities.art.special`)
- [ ] 🤫 Or blow out the candle, and hope that nobody notices
"""


def draw_cake(rng: Random, age: int | None = None) -> Picture:
    """
    A cake with candles.

    :param age: How many candles, of which there is space for ten (default: any that fit).
    """
    canvas = Canvas(COLUMNS, ROWS)
    for x0, x1, y0, y1, strength in ((6, 46, 42, 54, 0.1), (11, 41, 30, 42, 0.75)):
        for x in range(x0, x1):
            for y in range(y0, y1):
                canvas.dot(x, y, strength, 'blue')
            for y in range(-1, 2 + round(1.6 + 1.5 * math.sin(x * 0.75))):
                canvas.dot(x, y0 + y, 0.9, 'red')
    for y in (55, 56):
        canvas.line((2, y), (49, y), color='blue')
    age = choose(rng, range(1, 11), age)
    if age > 10:
        # A single candle in the shape of a question mark
        for i in range(50):
            angle = math.pi * (1.5 * i / 49 - 1)
            canvas.disc(_X + 4 * math.cos(angle), 17 + 3.3 * math.sin(angle), 1, color='blue')
        for x in (_X - 1, _X):
            canvas.line((x, 9), (x, 11), color='red')
            canvas.line((x, 20), (x, 23), color='blue')
            canvas.line((x, 26), (x, 27), color='blue')
        issue = {'title': '🎂 Bake a bigger cake', 'body': _ISSUE.format(age=age)}
        link = f'https://github.com/dtriand/xtl/issues/new?{urlencode(issue, quote_via=quote)}'
        above = [Cell(letter, Ink('red', 1.0)) for letter in '# TODO: Bake a bigger cake']
        space = [Cell(' ')] * 8
        below = [*space, *(Cell(letter, Ink('blue', 1.0), link=link) for letter in 'Open issue'), *space]
        # The first two lines are empty
        return f'xtl is {age} today?', [above, *canvas.to_lines()[2:], below]
    gap = min(4.0, 26 / max(1, age - 1))
    is_wide = gap >= 3
    for i in range(age):
        x = round(_X - gap * (age - 1) / 2 + gap * i) - (1 if age > 1 else 0)
        for dx in (0, 1) if is_wide else (0,):
            canvas.line((x + dx, 28), (x + dx, 20), color='blue')
            canvas.line((x + dx, 17), (x + dx, 15), color='red')
        canvas.line((x + rng.choice((0, 1)) * is_wide, 14), (x, 14), color='red')
        canvas.dot(x + rng.choice((0, 1)) * is_wide, 13, color='red')
    return f'xtl is {age} today!', canvas.to_lines()


# Penicillin G, in bond lengths: to the right, and up
_ATOMS = {
    'S1': (0.95, 1.31), 'C2': (1.54, 0.5), 'C3': (0.95, -0.31), 'N4': (0, 0), 'C5': (0, 1), 'C6': (-1, 1), 'C7': (-1, 0),
    'O8': (-1.71, -0.71), 'C9': (2.41, 1), 'C10': (2.41, 0), 'C11': (1.26, -1.26), 'O12': (0.52, -1.93),
    'O13': (2.24, -1.47), 'N14': (-1.71, 1.71), 'C15': (-1.45, 2.67), 'O16': (-0.48, 2.93), 'C17': (-2.16, 3.38),
    'C18': (-3.13, 3.12), 'C19': (-3.83, 3.83), 'C20': (-4.8, 3.57), 'C21': (-5.06, 2.6), 'C22': (-4.35, 1.9),
    'C23': (-3.38, 2.16),
}  # fmt: skip
_BONDS = (
    'S1 C2', 'C2 C3', 'C3 N4', 'N4 C5', 'C5 S1', 'C5 C6', 'C6 C7', 'C7 N4', 'C7 O8', 'C2 C9', 'C2 C10', 'C3 C11',
    'C11 O12', 'C11 O13', 'C6 N14', 'N14 C15', 'C15 O16', 'C15 C17', 'C17 C18', 'C18 C19', 'C19 C20', 'C20 C21',
    'C21 C22', 'C22 C23', 'C23 C18',
)  # fmt: skip


def draw_penicillin(rng: Random) -> Picture:
    """
    Penicillin in the contours of its electron density.
    """
    canvas, scale = Canvas(COLUMNS, ROWS), 6.1
    # A quarter of a turn, since the picture is higher than wide
    places = {name: (_X + scale * (y - 0.95), _Y + scale * (x + 1.33)) for name, (x, y) in _ATOMS.items()}
    peaks = [(x, y, 1.0, 2.9) for x, y in places.values()]
    density = {(x, y): get_density(peaks, x, y) for x in range(WIDTH) for y in range(HEIGHT)}
    for level, strength in ((0.2, 0.6), (0.05, 0.0)):
        for (x, y), value in density.items():
            if value > level and any(
                density.get((x + dx, y + dy), 0) <= level for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ):
                canvas.dot(x, y, strength, 'blue')
    for bond in _BONDS:
        first, second = bond.split()
        canvas.line(places[first], places[second], step=0.5, color='red')
    for name, place in places.items():
        if name[0] != 'C':
            canvas.disc(*place, 1, color='red')
    return 'Dorothy Hodgkin, 1910', canvas.to_lines()


def draw_ribosome(rng: Random) -> Picture:
    """
    Both subunits of a ribosome with a messenger between them, and the protein that leaves through the large one.
    """
    canvas = Canvas(COLUMNS, ROWS)
    for color, y0, width, height in (('blue', 26, 22, 14), ('red', 52, 20, 8)):
        phases = [rng.uniform(0, math.tau) for _ in range(3)]
        for x in range(WIDTH):
            for y in range(HEIGHT):
                u, v = (x + 0.5 - _X) / width, (y + 0.5 - y0) / height
                angle = math.atan2(v, u)
                uneven = sum(0.035 * math.sin(n * angle + phase) for n, phase in zip((3, 5, 8), phases))
                if math.hypot(u, v) < 0.93 + uneven:
                    # With light from the upper left
                    canvas.dot(x, y, min(1.0, max(0.0, 0.5 - 0.45 * (u + v))), color)
        # Grooves between the helices of its RNA
        for _ in range(width * height // 14):
            x, y, angle = _X + rng.uniform(-width, width), y0 + rng.uniform(-height, height), rng.uniform(0, math.tau)
            for i in range(rng.randint(5, 9)):
                canvas.erase(x, y, 0.75)
                angle += rng.uniform(-0.1, 0.5)
                x, y = x + math.cos(angle), y + math.sin(angle)
    # The messenger has a row of characters for itself
    for x in range(WIDTH):
        canvas.erase(x, 41.5, 2.2)
    for x in range(WIDTH):
        canvas.dot(x, 41.5 + 1.4 * math.sin(x * 0.7), 1.0)
    # The protein, from where it is made to the exit
    path = [(_X + 2.2 * math.sin(i / 7), 35.5 - i / 2) for i in range(49)]
    path += [(_X + 1.5 + i * math.cos(i / 6) / 9, 11 - i / 8 - 3 * math.sin(i / 6)) for i in range(60)]
    for x, y in path:
        canvas.erase(x, y, 3.6)
    for x, y in path:
        canvas.dot(x, y, 0.7)
    return 'Ada Yonath, 1939', canvas.to_lines()


def draw_cat(rng: Random, state: str | None = None) -> Picture:
    """
    Schrödinger's cat in its box.

    :param state: One of :data:`STATES` (default: any, as in the original).
    """
    state = choose(rng, STATES, state)
    canvas = Canvas(COLUMNS, ROWS)
    # The box, with flaps and a wave function
    for x in range(8, 44):
        for y in range(36, 58):
            is_edge = x in (8, 9, 42, 43) or y in (36, 37, 56, 57)
            canvas.dot(x, y, 1.0 if is_edge else 0.1, 'blue')
    for side in (-1, 1):
        for i in range(2):
            canvas.line((_X + side * 18, 36 + i), (_X + side * 25, 41 + i), color='blue')
    for i in range(41):
        angle = math.pi * i / 40
        canvas.erase(_X + 6 * math.cos(angle), 43 + 5 * math.sin(angle), 1.1)
    for y in range(40, 55):
        canvas.erase(_X, y, 1.1)

    # Head and ears
    for x in range(WIDTH):
        for y in range(36):
            u, v = abs(x + 0.5 - _X), y + 0.5
            is_ear = 5 < v < 16 and abs(u - 9) < (v - 4) * 0.42
            if (u / 14) ** 2 + ((v - 22) / 11) ** 2 < 1 or is_ear:
                canvas.dot(x, y, 0.9 - v / 50, 'red')
    for side in (-1, 1):
        x = _X + side * 6
        if state == 'alive':
            canvas.erase(x, 20, 3.7)
            canvas.line((x - 0.5, 18), (x - 0.5, 21), color='red')
            canvas.disc(_X + side * 10 - 0.5, 34, 2, color='red')
        else:
            for i in range(-7, 8):
                canvas.erase(x + i / 2, 20 + i / 2, 0.8)
                canvas.erase(x + i / 2, 20 - i / 2, 0.8)
        # Mouth and whiskers
        for i in range(8):
            canvas.erase(_X + side * i / 2, 27 + math.sin(math.pi * i / 7) * (1.5 if state == 'alive' else -1.5), 0.7)
        for i in (-1, 1):
            droop = 0 if state == 'alive' else 3
            canvas.line((_X + side * 15, 24 + i), (_X + side * 21, 24 + 2.5 * i + droop), 0.2, color='red')
    canvas.erase(_X, 25, 1.1)
    return f"Schrödinger's cat, {state}", canvas.to_lines()


# Of cattle (UniProt P01317). The second chain has a turn, so its end is from the right to the left
_INSULIN = """


      ┌────┐
 GIVEQCCASVCSLYQLENYCN
       │            │
       │            /
       │           │
 FVNQHLCGSHLVEALYLVCGERG
                        F
                        F
                   AKPTY
"""


def draw_insulin(rng: Random) -> Picture:
    """
    The sequences of both chains of insulin, and the bonds between its cysteines.
    """
    rows = _INSULIN.splitlines()
    lines = []
    for row in range(ROWS):
        text = rows[row] if row < len(rows) else ''
        chain = 'red' if row < 5 else 'blue'
        inks = [Ink('pattern' if letter in 'C┌─┐│/' else chain, 1.0) if letter != ' ' else None for letter in text]
        lines.append([Cell(letter, ink) for letter, ink in zip(text, inks)] + [Cell(' ')] * (COLUMNS - len(text)))
    return 'Frederick Sanger, 1918', lines


def draw_dna(rng: Random) -> Picture:
    """
    The diffraction of a double helix: each layer line has a Bessel function of its own order, and that of the fourth
    cancels out since the strands are 3/8 of a turn apart.
    """
    canvas = Canvas(COLUMNS, ROWS)
    for order in (1, 2, 3, 5, 6, 7, 8):
        strength = abs(math.cos(3 * math.pi * order / 8)) ** 0.7
        values = [get_bessel(order, x / 1.75) ** 2 for x in range(int(_X) + 1)]
        top = max(values)
        for x, value in enumerate(values):
            value *= strength / top
            if value < 0.13:
                continue
            shade, color = (min(1.0, value * 1.1), 'red') if value > 0.42 else (0.3 + value, 'blue')
            for side in (_X + x, _X - x - 1):
                for y in (_Y - 2.85 * order, _Y + 2.85 * order):
                    canvas.dot(side, y - 1, shade, color)
                    canvas.dot(side, y, shade, color)
    # The bases, of which there are ten in a turn
    for i in range(-40, 41):
        angle = math.radians(i * 0.75)
        for y in range(3):
            for side in (-1, 1):
                place = _X + 15.4 * math.sin(angle), _Y + side * (28.5 * math.cos(angle) - y + 0.5)
                canvas.dot(*place, 1 - abs(i) / 50, 'red' if abs(i) < 22 else 'blue')
    return 'Rosalind Franklin, 1920', canvas.to_lines()


def draw_pumpkin(rng: Random) -> Picture:
    canvas, y0 = Canvas(COLUMNS, ROWS), 33
    # How far from the middle, and how wide
    parts = ((0, 8), (-8, 9), (8, 9), (-13, 9.5), (13, 9.5))
    for x in range(WIDTH):
        for y in range(HEIGHT):
            away = min(((x + 0.5 - _X - dx) / w) ** 2 + ((y + 0.5 - y0) / 19) ** 2 for dx, w in parts)
            if away < 1:
                canvas.dot(x, y, max(0.0, 0.95 - abs(x - _X) / 24), 'red')
    for dx, w in parts[1:3]:
        for i in range(200):
            angle = math.tau * i / 200
            x, y = _X + dx + w * math.cos(angle), y0 + 19 * math.sin(angle)
            if abs(y - y0) > 9 or abs(x - _X) > 12:
                canvas.erase(x, y, 0.6)
    # Eyes, nose and mouth
    for y in range(8):
        for i in range(-int(y * 1.3), int(y * 1.3) + 1):
            for eye in (-9.5, 9.5):
                canvas.erase(_X + eye + i / 2, 22.5 + y, 0.75)
    for y in range(4):
        for i in range(-y, y + 1):
            canvas.erase(_X + i / 2, 32 + y, 0.7)
    for i in range(-60, 61):
        x = i / 4
        is_tooth = 3 < x < 6.5 or -9 < x < -5.5
        canvas.erase(_X + x, (47 if is_tooth else 45) - x * x / 26, 1 if is_tooth else 2.1)
    for i in range(9):
        canvas.line((_X - 1.6 + i * 0.45, 14 - i), (_X + 1.8 + i * 0.45, 14 - i), 0.4, color='blue')
    return 'boo!', canvas.to_lines()


# The joints of each finger, from the palm to the tip
_FINGERS = (
    ((21, 42), (15.5, 31), (12.2, 21.5), (10.4, 14.5), (9.4, 9.5)),
    ((25, 41), (22.6, 28.5), (21.2, 16.5), (20.6, 8.5), (20.3, 3.5)),
    ((29, 41.3), (30, 29), (31, 18), (31.8, 10.5), (32.3, 5.5)),
    ((32.6, 42.6), (37, 32), (40.4, 23.5), (42.6, 17.5), (44, 13)),
)
_THUMB = (((17.5, 45.5), (10.5, 40), 1.8), ((8.9, 38.2), (4.4, 31.5), 1.6), ((3.6, 29.6), (1.9, 25), 1.3))
_WRIST = ((21, 46), (25, 45.3), (29, 45.8), (32.5, 47), (22.5, 50), (27, 49.7), (31, 50.8))


def draw_hand(rng: Random) -> Picture:
    """
    The bones of a hand with a ring.
    """
    canvas = Canvas(COLUMNS, ROWS)

    def draw_bone(start: Point, end: Point, radius: float, strength: float) -> None:
        canvas.line(start, end, strength, radius=radius * 0.72, color='blue')
        canvas.disc(*start, radius, color='blue')
        canvas.disc(*end, radius, color='blue')

    for joints in _FINGERS:
        for i, ((x0, y0), (x1, y1)) in enumerate(zip(joints, joints[1:])):
            gap = 1.7 / math.dist((x0, y0), (x1, y1))
            dx, dy = (x1 - x0) * gap, (y1 - y0) * gap
            draw_bone((x0 + dx, y0 + dy), (x1 - dx, y1 - dy), (1.75, 1.6, 1.4, 1.1)[i], 0.8 - 0.15 * i)
    for start, end, radius in _THUMB:
        draw_bone(start, end, radius, 0.7)
    for place in _WRIST:
        canvas.disc(*place, 1.75, 0.5, 'blue')
    draw_bone((22.5, 55), (21.8, 60), 2.6, 0.5)
    draw_bone((30.5, 55.5), (31, 60), 1.9, 0.5)
    # NB: Without space around the ring, it would share characters with the finger, which have only one color
    for x in (28.5, 30.5, 32.5):
        canvas.erase(x, 24, 4.2)
    for i in range(80):
        angle, size = math.tau * i / 80, 1 - 0.2 * (i % 2)
        canvas.dot(31 + 4.9 * size * math.cos(angle), 24 + 2.9 * size * math.sin(angle), color='red')
    return 'Röntgen, 1895', canvas.to_lines()


def draw_bragg(rng: Random) -> Picture:
    """
    Waves that are reflected by two planes of a crystal.
    """
    canvas = Canvas(COLUMNS, ROWS)
    planes, angle = (33, 43, 53), math.radians(38)
    for y in planes:
        for x in range(0, WIDTH, 3):
            canvas.dot(x, y, 0.0, 'blue')
    for i, y in enumerate(planes[:2]):
        strength = 1 - 0.75 * i
        for side in (-1, 1):
            for step in range(120):
                r = step / 2 + 2.6
                wave = 1.5 * math.sin(r * 1.25)
                place = _X + side * (r * math.cos(angle) + wave * math.sin(angle)), y - r * math.sin(angle)
                if place[1] < 2:
                    break
                canvas.dot(place[0], place[1] + wave * math.cos(angle), strength, 'red')
    # In front of the waves, with some space so that they don't share characters, which have only one color
    for i, y in enumerate(planes):
        for x in range(4, WIDTH, 11):
            canvas.erase(x + 0.5, y + 0.5, 4)
            if x == _X and i < 2:
                canvas.disc(x, y, 2.3, 1 - 0.75 * i, 'red')
            else:
                canvas.disc(x, y, 2.3, 1 - 0.4 * i, 'blue')
    return 'nλ = 2d sin θ, 1912', canvas.to_lines()


def draw_snow(rng: Random) -> Picture:
    """
    A snow crystal. Its diffraction is another picture, ``snowflake``.
    """
    canvas = Canvas(COLUMNS, ROWS)
    branches = [(start, rng.uniform(3.5, 8)) for start in sorted(rng.sample((7, 10, 13, 16, 19, 22), 4))]
    size = rng.uniform(4, 6)
    for i in range(6):
        angle = math.pi / 3 * i + math.pi / 2
        x, y = math.cos(angle), math.sin(angle)

        def place(along: float, across: float, x: float = x, y: float = y) -> Point:
            return _X + along * x - across * y, _Y + along * y + across * x

        for side in (-0.5, 0.5):
            canvas.line(place(size + 3, side), place(27, side), step=0.5, color='blue')
        for start, length in branches:
            for side in (-1, 1):
                end = place(start + length / 2, side * length * math.sqrt(3) / 2)
                canvas.line(place(start, 0), end, 0.35, color='blue')
        canvas.line(place(27, -0.5), place(27, 0.5), radius=1, color='red')
        canvas.line(place(size, 0), place(size / 2, size * math.sqrt(3) / 2), color='red')
    return 'Happy holidays!', canvas.to_lines()
