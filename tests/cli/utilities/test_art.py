import cmath
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import io
import math
from random import Random
import re
import sys
from urllib.parse import parse_qs, urlsplit

import pytest
from rich.console import Console
from rich.text import Text

from tests.cli.helpers import to_plain
from xtl.cli import entry_points
from xtl.cli.utilities.art import (
    GENERATED,
    MODELS,
    PICTURES,
    SPECIAL,
    __main__,
    can_show,
    draw,
    draw_for_command,
    get_names,
    get_seed,
    special,
    to_text,
)
from xtl.cli.utilities.art.canvas import COLUMNS, ROWS, Canvas, _find_gain
from xtl.cli.utilities.art.column import PictureColumn
from xtl.cli.utilities.art.dates import SpecialDate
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
    get_amino_acids,
    get_bessel,
    get_equivalent,
    make_cluster,
    make_crystal,
    scatter,
    turn,
)
from xtl.cli.utilities.art.proteins import draw_protein, get_proteins, make_surface
from xtl.cli.utilities.art.sketches import draw_cell, draw_density, draw_orbital
from xtl.cli.utilities.art.static import get_static_names, parse_drawing
from xtl.cli.utilities.art.tools import gallery
from xtl.cli.utilities.scripts import Script, walk_commands


SAME = {'bragg', 'dna', 'hand', 'insulin', 'penicillin', 'pi', 'pumpkin'}
"""The generated pictures that don't depend on the seed"""


def is_drawn(lines):
    return sum(cell[0] != ' ' for line in lines for cell in line) > 10


@pytest.mark.parametrize('name', GENERATED)
def test_generated(name):
    is_special = name in SPECIAL.values()
    columns, rows = (special.COLUMNS, special.ROWS) if is_special else (COLUMNS, ROWS)
    for seed in map(str, range(1 if name in SAME else 40)):
        drawing = draw(name, seed)
        assert drawing.seed == seed
        assert 0 < len(drawing.caption) <= columns
        assert len(drawing.lines) == rows + (CURVE_ROWS if name == 'saxs' else 0)
        assert all(len(line) == columns for line in drawing.lines)
        inks = [cell.ink for line in drawing.lines for cell in line if cell.ink]
        assert all(0 <= ink.strength <= 1 for ink in inks)
        assert {ink.color for ink in inks} - {'pattern'} == ({'blue', 'red'} if is_special else set())
        assert is_drawn(drawing.lines)


@pytest.mark.parametrize('name', GENERATED)
def test_seeds(name):
    assert draw(name, '7') == draw(name, '7')
    drawn = {str(draw(name, str(seed)).lines) for seed in range(10)}
    assert len(drawn) == 1 if name in SAME else len(drawn) == 2 if name == 'cat' else len(drawn) > 5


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
    assert "No picture 'other', only bragg, " in capsys.readouterr().err


@pytest.fixture
def show(monkeypatch, capsys):
    """Run the gallery, and return its words, or its error."""

    def _show(*args):
        monkeypatch.setattr(sys, 'argv', ['gallery', *args])
        try:
            gallery.main()
        except SystemExit:
            return capsys.readouterr().err
        return capsys.readouterr().out.split()

    return _show


@pytest.mark.parametrize('name', gallery.VARIANTS)
def test_gallery_of_variants(show, name):
    variants = [word for variant in gallery.get_variants(name) for word in str(variant).split()]
    words = show(name, '--seed', '7')
    assert {*variants} <= {*words}
    # The one that the seed chooses is among them, with the same view
    assert words.count('*') == 2
    assert f'no other, only {gallery.get_variants(name)[0]}' in show(name, 'other')


def test_gallery(show):
    assert {*get_names()} <= {*show()}
    words = show('--all', '--today')
    assert {'Phe', '1LYZ', 'cF', 'logo', 'peek'} <= {*words}
    assert words.count('*') == len(gallery.VARIANTS) + 1
    assert words[-1] == f'{draw_for_command("xtl.saxs").seed})'
    assert show('density', 'phe', '--seed', '7')[0] == 'Phe'
    assert show('logo')[0] == 'logo'
    assert 'no picture other' in show('other')
    assert 'only one variant' in show('logo', 'other')
    assert 'without a name' in show('logo', '--all')
    assert 'not allowed with' in show('--today', '--seed', '1')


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
    day = date(2027, 3, 1)
    assert draw_for_command('xtl.diffraction plot', day) == draw_for_command('xtl', day) == draw('logo')
    assert 'unit cell' in draw_for_command('xtl.autoproc').caption


def test_seeds_of_commands(monkeypatch):
    monkeypatch.setattr('xtl.__version__', '1.2.3')
    picture = draw_for_command('xtl.saxs', date(2027, 3, 1))
    assert picture.seed == '4080530646'
    assert picture == draw_for_command('xtl.saxs', date(2027, 3, 1)) == draw('saxs', picture.seed)
    assert picture.lines != draw_for_command('xtl.saxs', date(2027, 3, 2)).lines
    monkeypatch.setattr('xtl.__version__', '1.2.4')
    assert picture.lines != draw_for_command('xtl.saxs', date(2027, 3, 1)).lines


@pytest.mark.parametrize('name', MODELS)
def test_models_of_commands(monkeypatch, name):
    monkeypatch.setitem(PICTURES, 'xtl.saxs', name)
    days = [date(2027, 3, day) for day in range(1, 11)]
    pictures = [[draw_for_command('xtl.saxs', day) for _ in range(5)] for day in days]
    for day, views in zip(days, pictures):
        assert {view.caption for view in views} == {draw(name, get_seed(day)).caption}
        assert len({str(view.lines) for view in views}) > 1
        # Any view can be drawn again from what is in the debug message
        argument = MODELS[name][0]
        variant = next(v for v in gallery.get_variants(name) if v in views[0].caption)
        assert draw(name, views[0].seed, **{argument: variant}) == views[0]
    assert len({views[0].caption for views in pictures}) > 3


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


def test_special_dates():
    assert SPECIAL.keys() == {*SpecialDate}
    days = [date(2028, 1, 1) + timedelta(days=i) for i in range(366)]  # with a 29 February
    found = {day: SpecialDate.find(day) for day in days if SpecialDate.find(day)}
    assert [*found.values()] == [*SpecialDate]
    assert found[date(2028, 3, 14)] is SpecialDate.PI
    for day in days:
        picture = draw_for_command('xtl', day)
        if found.get(day) is SpecialDate.SCHRODINGER:
            assert {draw_for_command('xtl', day).caption.split()[-1] for _ in range(60)} == {*special.STATES}
        elif day in found:
            assert picture.caption and picture == draw_for_command('xtl', day)
        else:
            assert picture == draw('logo')
    assert draw_for_command('xtl', date(2028, 5, 23)).caption == 'xtl is 8 today!'
    # There is space for ten candles
    small, *large = (
        [''.join(cell.character for cell in line) for line in draw('cake', age=age).lines] for age in (10, 11, 30)
    )
    assert large[0] == large[1] and 'TODO' in large[0][0] and 'TODO' not in small[0]
    assert len(large[0]) == special.ROWS and {len(line) for line in large[0]} == {special.COLUMNS}


def test_digits_of_pi(monkeypatch):
    """Each has as many dots as it says, clockwise from the top, and touches neither its neighbors nor the letter."""
    monkeypatch.setattr('xtl.cli.utilities.art.canvas.draw_braille', lambda dots, _: dots)
    _, rows = special.draw_pi(Random(1))
    places = {(x, y): ink.color for y, row in enumerate(rows) for x, ink in enumerate(row) if ink}
    counts = defaultdict(int)
    for (x, y), color in places.items():
        if color == 'red':
            angle = math.atan2((y + 0.5 - special.HEIGHT / 2) / 27.5, (x + 0.5 - special.WIDTH / 2) / 24.6)
            counts[round((angle + math.pi / 2) / math.tau * 24) % 24] += 1
            around = [places.get((x + dx, y + dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
            assert 'blue' not in around
    assert ''.join(str(counts[i]) for i in range(24)) == '314159265358979323846264'


def test_bonds_of_insulin():
    """Both chains are complete, and the bonds are between the right cysteines."""
    rows = [''.join(cell.character for cell in line) for line in draw('insulin').lines]
    (bracket,), (top,), (bottom,) = ([i for i, row in enumerate(rows) if text in row] for text in ('┌', 'GIV', 'FVN'))
    first, second = rows[top].strip(), rows[bottom].strip()
    assert len(first) == 21 and len(second) == 23
    start, other = rows[top].index('G'), rows[bottom].index('F')
    assert [i - start + 1 for i, letter in enumerate(rows[bracket]) if letter in '┌┐'] == [6, 11]
    assert [i - start + 1 for i, letter in enumerate(rows[top + 1]) if letter == '│'] == [7, 20]
    assert [i - other + 1 for i, letter in enumerate(rows[bottom - 1]) if letter == '│'] == [7, 19]
    assert {first[i - 1] for i in (6, 7, 11, 20)} | {second[i - 1] for i in (7, 19)} == {'C'}
    turn = ''.join(rows[bottom + 1 :]).split()
    assert turn == ['F', 'F', 'AKPTY']


def test_links():
    """The text is one link, also in the column next to a help."""
    lines = to_text(draw('cake', age=12), 'dark')
    console = Console(file=(output := io.StringIO()), width=60, force_terminal=True, legacy_windows=False)
    console.push_render_hook(picture := PictureColumn(lines))
    console.print('a')
    picture.finish(console)
    ((link, text),) = re.findall(r'\x1b]8;id=\d+;(https://[^\x1b]+)\x1b\\(.+?)\x1b]8;;', output.getvalue())
    assert to_plain(text) == 'Open issue'
    query = parse_qs(urlsplit(link).query)
    assert query['title'] == ['🎂 Bake a bigger cake'] and 'xtl is 12 today' in query['body'][0]


def test_bessel_functions():
    assert [get_bessel(n, 0) for n in range(3)] == pytest.approx([1, 0, 0])
    assert get_bessel(0, 2.4048) == pytest.approx(0, abs=1e-4)
    assert get_bessel(1, 1.8412) == pytest.approx(0.5819, abs=1e-4)
    assert get_bessel(8, 14.9) == pytest.approx(get_bessel(7, 14.9) * 14 / 14.9 - get_bessel(6, 14.9))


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
    assert canvas.to_lines() == [[Cell('\u2881', Ink('pattern', 0.8)), Cell(' ')]]
    canvas.erase(0.5, 0.5, 0.1)
    assert canvas.to_lines()[0][0] == Cell('\u2880', Ink('pattern', 0.8))
    # Weaker dots are hidden, but not those of another color
    canvas.dot(1, 3, 0.5)
    assert canvas.to_lines()[0][0].ink == Ink('pattern', 0.8)
    canvas.dot(1, 3, 0.5, 'red')
    canvas.line((0, 0), (1, 0), 0.2, color='blue')
    assert canvas.to_lines()[0][0] == Cell('\u2889', Ink('blue', 0.2))
    canvas.dot(1, 2, 0.1, 'red')
    canvas.dot(1, 1, 0.1, 'red')
    assert canvas.to_lines()[0][0] == Cell('\u28b9', Ink('red', 0.5))


def test_thick_lines():
    canvas = Canvas(4, 2)
    canvas.line((2, 4), (5, 4), radius=1)
    assert [''.join(cell.character for cell in line) for line in canvas.to_lines()] == [' ⣀⣀ ', '⠈⠛⠛⠁']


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
    signs = {cell.ink.strength for line in lines for cell in line if cell.ink}
    assert signs == ({1.0} if orbital == '1s' else {0.0, 1.0})


def test_snowflakes():
    drawing = draw('snowflake', '123')
    assert drawing.caption == 'hexagonal crystal'
    assert is_drawn(drawing.lines)


@pytest.mark.parametrize('residue', get_amino_acids())
def test_density(residue):
    _, atoms, bonds = get_amino_acids()[residue]
    assert {atom for bond in bonds for atom in bond} == atoms.keys()
    assert all(1.1 < math.dist(atoms[a], atoms[b]) < 1.9 for a, b in bonds)
    for seed in '12345':
        caption, lines = draw_density(Random(seed), residue)
        assert caption == f'{residue} electron density' and is_drawn(lines)


def test_amino_acids():
    """All 20, and none is a mirror image."""
    assert len(get_amino_acids()) == 20
    for name, atoms, _ in get_amino_acids().values():
        if name != 'Gly':
            (a, b, c), (d, e, f), (g, h, i) = (
                [x - y for x, y in zip(atoms[other], atoms['CA'])] for other in ('N', 'C', 'CB')
            )
            # Negative for L amino acids, since the second axis points down
            assert a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) < -2


@pytest.mark.parametrize('pdb_id', get_proteins())
def test_proteins(pdb_id):
    protein = get_proteins()[pdb_id]
    assert len(protein.beads) == len(protein.strengths)
    for background in COLORS:
        caption, lines = draw_protein(Random('1'), background, pdb_id)
        assert caption == f'{protein.name} ({pdb_id})' and len(caption) <= COLUMNS
        assert is_drawn(lines)
    # The chosen view shows the ligand
    assert bool(make_surface(protein, protein.beads, protein.ligand).ligand) == bool(protein.ligand)


def test_shadows_depend_on_the_background():
    dark, light = (draw('protein', '1', background) for background in ('dark', 'light'))
    assert dark.caption == light.caption and dark.lines != light.lines
    assert draw('crystal', '1', 'dark') == draw('crystal', '1', 'light')


def test_turn_is_a_rotation():
    """Not a mirror image."""
    x, y, z = turn([(1, 0, 0), (0, 1, 0), (0, 0, 1)], 0.5, 1.0, 0.3)
    cross = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
    assert cross == pytest.approx(z) and math.hypot(*x) == pytest.approx(1)
