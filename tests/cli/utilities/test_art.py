import cmath
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import io
import math
from random import Random
import sys

import pytest
from rich.console import Console
from rich.text import Text

from tests.cli.helpers import to_plain
from xtl.cli import entry_points
from xtl.cli.utilities.art import GENERATED, PICTURES, __main__, can_show, draw, draw_for_command, get_names, to_text
from xtl.cli.utilities.art.canvas import COLUMNS, ROWS, Canvas, _find_gain
from xtl.cli.utilities.art.column import PictureColumn
from xtl.cli.utilities.art.drawing import COLORS, Cell, Ink
from xtl.cli.utilities.art.patterns import _LOW_POWERS, CURVE_ROWS, draw_clusters, draw_diffraction, draw_saxs
from xtl.cli.utilities.art.physics import (
    BRAVAIS,
    FOLDS,
    ORBITALS,
    SHAPES,
    _ball,
    _bessel,
    _structure_factor,
    get_equivalent,
    make_cluster,
    make_crystal,
    scatter,
)
from xtl.cli.utilities.art.sketches import draw_cell, draw_orbital
from xtl.cli.utilities.art.static import get_static_names, parse_drawing
from xtl.cli.utilities.scripts import Script, walk_commands


def is_drawn(lines):
    return sum(cell[0] != ' ' for line in lines for cell in line) > 10


@pytest.mark.parametrize('name', GENERATED)
def test_generated(name):
    for seed in map(str, range(40)):
        drawing = draw(name, seed)
        assert drawing.seed == seed
        assert 0 < len(drawing.caption) <= COLUMNS
        assert len(drawing.lines) == ROWS + (CURVE_ROWS if name == 'saxs' else 0)
        assert all(len(line) == COLUMNS for line in drawing.lines)
        assert all(0 <= cell.ink.strength <= 1 for line in drawing.lines for cell in line)
        assert is_drawn(drawing.lines)


@pytest.mark.parametrize('name', GENERATED)
def test_seeds(name):
    assert draw(name, '7') == draw(name, '7')
    assert len({str(draw(name, str(seed)).lines) for seed in range(10)}) > 5


def test_debug_message(caplog):
    with caplog.at_level('DEBUG', logger='xtl.cli.utilities.art'):
        drawing = draw('crystal', '42')
        draw('logo')
    assert caplog.messages == [f'Drew crystal: {drawing.caption} (seed 42)']


@pytest.mark.parametrize('name', get_static_names())
def test_static(name):
    """All files can be read."""
    assert name not in GENERATED
    drawing = draw(name, '1')
    assert drawing == draw(name, '2') and drawing.seed is None
    assert any(cell.ink for line in drawing.lines for cell in line)
    assert len({len(line) for line in drawing.lines}) == 1


def test_braille():
    drawing = parse_drawing('# A comment\ncaption: some: dots\n\n0.j\n9\n\n.a\n')
    assert drawing.caption == 'some: dots'
    # Most dots are blue, and their strengths are 0 and 1
    assert drawing.lines == [[Cell('\u2883', Ink('blue', 0.5)), Cell('\u2801', Ink('red', 1.0))]]


def test_blocks():
    drawing = parse_drawing('characters: blocks\n\n0j..\nA.J\n09\n')
    assert drawing.lines == [
        [
            Cell('▀', Ink('blue', 0), Ink('pattern', 0)),
            Cell('▀', Ink('red', 1)),
            Cell('▄', Ink('pattern', 1)),
            Cell(' '),
        ],
        [Cell('▀', Ink('blue', 0)), Cell('▀', Ink('blue', 1)), Cell(' '), Cell(' ')],
    ]


@pytest.mark.parametrize(
    'text, message',
    [
        ('color: red\n\n00', r'a\.txt, line 1: expected one of caption, characters'),
        ('00\n00', r'a\.txt, line 1: expected .* or an empty line'),
        ('characters: ascii\n\n00', r'a\.txt: characters must be one of braille, blocks'),
        ('\n00\n0x.y', r"a\.txt, line 3: unknown dots 'xy'"),
        ('caption: nothing\n\n\n', r'a\.txt: no dots'),
    ],
)
def test_mistakes_in_files(text, message):
    with pytest.raises(ValueError, match=message):
        parse_drawing(text, 'a.txt')


@pytest.mark.parametrize('background', COLORS)
def test_colors(background):
    line = to_text(parse_drawing('characters: blocks\n\n0j\n9.'), background)[0]
    first, second = (
        (segment.style.color, segment.style.bgcolor) for segment in line.render(Console()) if segment.style
    )
    assert [color.name for color in first] == [*COLORS[background]['blue']]
    assert (second[0].name, second[1]) == (COLORS[background]['red'][1], None)


@pytest.mark.parametrize(
    'encoding, color_system, no_color, expected',
    [
        ('utf-8', 'truecolor', False, True),
        ('utf-8', '256', False, True),
        ('utf-8', 'standard', False, False),
        ('utf-8', None, False, False),
        ('utf-8', 'truecolor', True, False),
        ('cp1252', 'truecolor', False, False),
    ],
)
def test_can_show(encoding, color_system, no_color, expected):
    file = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    console = Console(
        file=file, color_system=color_system, no_color=no_color, force_terminal=True, legacy_windows=False
    )
    assert can_show(draw('logo-small'), console) is expected


def test_command(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['art', '--seed', '7'])
    __main__.main()
    output = capsys.readouterr().out
    assert all(f'{name}\n' in output for name in get_names())
    assert output.count('(seed 7)') == len(GENERATED)
    monkeypatch.setattr(sys, 'argv', ['art', 'other'])
    with pytest.raises(SystemExit):
        __main__.main()
    assert "No picture 'other', only cell, " in capsys.readouterr().err


def test_pictures_of_commands(monkeypatch):
    assert {*PICTURES.values()} <= {*get_names()}
    scripts = {script.name: script for script in vars(entry_points).values() if isinstance(script, Script)}
    for command in PICTURES:
        program, *words = command.split()
        assert program in scripts
        if words:
            commands = [' '.join(found) for found, _ in walk_commands(scripts[program].load(), program)]
            assert any(f'{found} '.startswith(f'{command} ') for found in commands)
    # Only programs have one by default
    assert draw_for_command('xtl.diffraction plot') is None
    monkeypatch.setitem(PICTURES, 'xtl.diffraction plot', 'logo')
    assert draw_for_command('xtl.diffraction plot') == draw_for_command('xtl') == draw('logo')
    assert 'unit cell' in draw_for_command('xtl.autoproc').caption


def test_seeds_of_commands(monkeypatch):
    monkeypatch.setattr('xtl.__version__', '1.2.3')
    picture = draw_for_command('xtl.saxs', date(2027, 3, 1))
    assert picture.seed == '4080530646'
    assert picture == draw_for_command('xtl.saxs', date(2027, 3, 1)) == draw('saxs', picture.seed)
    assert picture.lines != draw_for_command('xtl.saxs', date(2027, 3, 2)).lines
    monkeypatch.setattr('xtl.__version__', '1.2.4')
    assert picture.lines != draw_for_command('xtl.saxs', date(2027, 3, 1)).lines


def test_clock(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 3, 1, 23, 30, tzinfo=timezone.utc).astimezone(tz or timezone(timedelta(hours=9)))

    monkeypatch.setattr('xtl.cli.utilities.art.datetime', Clock)
    assert draw_for_command('xtl.saxs') == draw_for_command('xtl.saxs', date(2027, 3, 1))


@pytest.mark.parametrize(
    'day, expected',
    [((12, 19), False), ((12, 20), True), ((12, 31), True), ((1, 6), True), ((1, 7), False), ((7, 1), False)],
)
def test_time_of_the_year(caplog, day, expected):
    with caplog.at_level('DEBUG', logger='xtl.cli.utilities.art'):
        draw_for_command('xtl.diffraction', date(2027, *day))
        draw_for_command('xtl.math', date(2027, *day))
    assert [message.split(':')[0] for message in caplog.messages] == [
        'Drew snowflake' if expected else 'Drew crystal',
        'Drew ewald',
    ]


def test_picture_column():
    """It goes on over more than one console, and below the text."""
    picture = PictureColumn([Text('abc'), Text('d', 'red'), Text(), Text('e')])
    output = io.StringIO()
    for texts in (['12 34 56 78', ''], ['9']):
        console = Console(file=output, width=12, force_terminal=True, color_system='truecolor', legacy_windows=False)
        console.push_render_hook(picture)
        for text in texts:
            console.print(text, style='bold')
    plain = [line.rstrip() for line in to_plain(output.getvalue()).splitlines()]
    assert plain == [' abc  12 34', ' d    56 78', '', ' e    9']
    assert '\x1b[31md' in output.getvalue()  # not bold
    # There is nothing left to print
    picture.finish(console)
    assert len(output.getvalue().splitlines()) == 4

    console.print('10')
    assert to_plain(output.getvalue()).splitlines()[-1] == '      10'
    picture = PictureColumn([Text('a'), Text('b')])
    console = Console(file=(output := io.StringIO()), width=14)
    console.push_render_hook(picture)
    picture.finish(console)
    assert [line.rstrip() for line in output.getvalue().splitlines()] == [' a', ' b']


def test_canvas():
    canvas = Canvas(2, 1)
    canvas.dot(0, 0, 0.2)
    canvas.dot(1, 3, 0.8)
    canvas.dot(4, 0, 1)  # outside
    assert canvas.to_lines() == [[('\u2881', 0.8), (' ', 0.0)]]
    canvas.erase(0.5, 0.5, 0.1)
    assert canvas.to_lines()[0][0] == ('\u2880', 0.8)


@pytest.mark.parametrize('photons', [0.5, 3, 8])
def test_exposure(photons):
    values = [0.1, 0.5, 0.2, 5, 0, 0.3, 0.3, 1, 2, 0.7]
    gain = _find_gain(values, photons)
    assert sum(min(1, gain * value) for value in values) == pytest.approx(photons)


@pytest.mark.parametrize(
    'bravais, ratios', [('cP', [1, 2, 3, 4, 5, 6, 8]), ('cI', [2, 4, 6, 8, 10]), ('cF', [3, 4, 8, 11, 12])]
)
def test_cubic_extinctions(bravais, ratios):
    crystal = make_crystal(Random(1), bravais)
    found = sorted({round(math.dist(r.position, (0, 0, 0)) ** 2, 8) for r in crystal.reflections})
    assert [q2 / found[0] * ratios[0] for q2 in found[: len(ratios)]] == pytest.approx(ratios, rel=1e-4)


@pytest.mark.parametrize('bravais', BRAVAIS)
def test_lattices(bravais):
    crystal = make_crystal(Random(2), bravais)
    groups = defaultdict(list)
    for reflection in crystal.reflections:
        groups[get_equivalent(bravais, *reflection.hkl)].append(reflection)
    assert max(map(len, groups.values())) <= 48
    for group in groups.values():
        lengths = [math.dist(reflection.position, (0, 0, 0)) for reflection in group]
        assert lengths == pytest.approx([lengths[0]] * len(group))
        assert len(group) % 2 == 0  # with their Friedel mates
        assert [r.intensity for r in group] == pytest.approx([group[0].intensity] * len(group))
    # As many reflections as in others
    assert 120 < len(crystal.reflections) < 320
    assert is_drawn(draw_diffraction(Random(2), bravais)[1])
    assert is_drawn(draw_cell(Random(2), bravais)[1])


def test_same_seed_is_the_same_crystal():
    for seed in '12345':
        crystal = make_crystal(Random(seed)).name
        assert all(draw(name, seed).caption.startswith(crystal) for name in ('crystal', 'powder', 'cell'))


@pytest.mark.parametrize('fold', FOLDS)
def test_clusters(fold):
    particles = make_cluster(Random(3), fold)
    distances = [abs(a - b) for i, a in enumerate(particles) for b in particles[:i]]
    assert min(distances) > 0.75
    turned = [particle * cmath.rect(1, math.tau / fold) for particle in particles]
    assert all(min(abs(a - b) for b in particles) < 0.01 for a in turned)

    # The first ring of spots: twice as many for odd symmetries
    angles = [math.tau * i / 840 for i in range(840)]
    ring = [scatter(particles, 7.3 * math.cos(angle), 7.3 * math.sin(angle)) for angle in angles]
    top = max(ring)
    spots = sum(ring[i - 1] < ring[i] >= ring[(i + 1) % 840] and ring[i] > top / 2 for i in range(840))
    assert spots == (4 if fold == 2 else fold if fold % 2 == 0 else 2 * fold)
    assert is_drawn(draw_clusters(Random(3), fold)[1])


def test_form_factors():
    assert {*_LOW_POWERS} <= {*SHAPES}
    assert _ball(0) == 1 and _ball(4.4934) == pytest.approx(0, abs=1e-4)
    assert _bessel(0) == 1 and _bessel(3.8317) == pytest.approx(0, abs=1e-4)
    # The compressibility of hard spheres
    assert _structure_factor(0.1, 0.4) == pytest.approx(0.6**4 / 1.8**2, rel=0.01)


@pytest.mark.parametrize('shape', SHAPES)
def test_saxs(shape):
    name, lines = draw_saxs(Random(4), shape)
    assert name == shape
    assert is_drawn(lines[:ROWS])
    # The curve goes from the left to the right
    assert all(any(line[column][0] != ' ' for line in lines[ROWS:]) for column in range(COLUMNS))


@pytest.mark.parametrize('orbital', ORBITALS)
def test_orbitals(orbital):
    _, lines = draw_orbital(Random(5), orbital)
    signs = {strength for line in lines for char, strength in line if char != ' '}
    assert signs == ({1.0} if orbital == '1s' else {0.0, 1.0})


def test_snowflakes():
    drawing = draw('snowflake', '123')
    assert drawing.caption == 'hexagonal crystal'
    assert is_drawn(drawing.lines)
