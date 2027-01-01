"""
Small pictures for the help of xtl's programs. There are two kinds, and :func:`draw` makes any of them by its name:

- Generated ones, which are mostly simulated scattering patterns. To add one, write a function that draws it on a
  :class:`~xtl.cli.utilities.art.canvas.Canvas`, and name it in :data:`GENERATED`. Scattering patterns are in
  :mod:`~xtl.cli.utilities.art.patterns`, all others in :mod:`~xtl.cli.utilities.art.sketches`, and the calculations
  for both in :mod:`~xtl.cli.utilities.art.physics`. Proteins have their own data and their own module,
  :mod:`~xtl.cli.utilities.art.proteins`, and those in :mod:`~xtl.cli.utilities.art.special` have the colors of the
  logo.
- Static ones, which are text files that are made by hand. To add one, add a file, see
  :mod:`xtl.cli.utilities.art.static`.

To see them in a terminal, all or only some of them:

.. code-block:: shell

    python -m xtl.cli.utilities.art
    python -m xtl.cli.utilities.art crystal logo --seed 42

They are decorations: positions and symmetries are right, but intensities are often stretched to be visible, and scales
are arbitrary.
"""

from collections.abc import Callable
from datetime import date, datetime, timezone
from importlib import import_module
import logging
from random import Random, randrange
from typing import Any, Literal
from zlib import crc32

from xtl.cli.utilities.art.canvas import Picture
from xtl.cli.utilities.art.dates import SpecialDate, is_holiday
from xtl.cli.utilities.art.drawing import Drawing, can_show, to_text
from xtl.cli.utilities.art.static import get_static_names, read_drawing

__all__ = ['GENERATED', 'PICTURES', 'Drawing', 'can_show', 'draw', 'draw_for_command', 'get_names', 'to_text']

logger = logging.getLogger(__name__)

# fmt: off
GENERATED = {
    'bragg':      'special.draw_bragg',
    'cake':       'special.draw_cake',
    'cat':        'special.draw_cat',
    'cell':       'sketches.draw_cell',
    'clusters':   'patterns.draw_clusters',
    'crystal':    'patterns.draw_diffraction',
    'density':    'sketches.draw_density',
    'dna':        'special.draw_dna',
    'ewald':      'sketches.draw_ewald',
    'experiment': 'sketches.draw_experiment',
    'fireworks':  'special.draw_fireworks',
    'hand':       'special.draw_hand',
    'insulin':    'special.draw_insulin',
    'log':        'sketches.draw_log',
    'orbital':    'sketches.draw_orbital',
    'peek':       'sketches.draw_peek',
    'penicillin': 'special.draw_penicillin',
    'pi':        'special.draw_pi',
    'powder':     'patterns.draw_powder',
    'protein':    'proteins.draw_protein',
    'pumpkin':    'special.draw_pumpkin',
    'ribosome':   'special.draw_ribosome',
    'saxs':       'patterns.draw_saxs',
    'snow':      'special.draw_snow',
    'snowflake':  'patterns.draw_snowflake',
}
"""The generated pictures by name, and the functions that draw them, in the modules of this package"""

SHADED = {'protein'}
"""The generated pictures with light and shadows, which depend on the background of the terminal"""

MODELS = {
    'density': ('residue', 'physics.get_amino_acids'),
    'protein': ('pdb_id',  'proteins.get_proteins'),
}
"""
The generated pictures of something that has many sides to look at: the argument of their function that says what it is,
and the function that returns all it can be
"""

PICTURES = {
    'diffplot':       'powder',
    'difftegrate':     'powder',
    'h5peek':          'peek',
    'pdbapi':          'protein',
    'xtl':             'logo',
    'xtl.admin':       'log',
    'xtl.config':      'orbital',
    'xtl.diffraction': 'crystal',
    'xtl.math':        'ewald',
    'xtl.nanobragg':   'experiment',
    'xtl.saxs':        'saxs',
}
"""
The names of the pictures in the help, by the words that call a program, a group or a command, *e.g.*
``xtl.diffraction plot``. Other programs have a unit cell, and other groups and commands have none
"""

SPECIAL = {
    SpecialDate.NEW_YEAR:      'fireworks',
    SpecialDate.PI:            'pi',
    SpecialDate.HODGKIN:       'penicillin',
    SpecialDate.BIRTHDAY:      'cake',
    SpecialDate.YONATH:        'ribosome',
    SpecialDate.FRANKLIN:      'dna',
    SpecialDate.SCHRODINGER:   'cat',
    SpecialDate.SANGER:        'insulin',
    SpecialDate.HALLOWEEN:     'pumpkin',
    SpecialDate.XRAYS:         'hand',
    SpecialDate.BRAGG:         'bragg',
    SpecialDate.CHRISTMAS_EVE: 'snow',
    SpecialDate.CHRISTMAS:     'snow',
    SpecialDate.BOXING_DAY:    'snow',
    SpecialDate.NEW_YEARS_EVE: 'fireworks',
}
"""Other pictures than the logo"""
# fmt: on


def get_seed(day: date) -> str:
    """
    The seed of the pictures in the help.
    """
    from xtl import __version__

    return str(crc32(f'{__version__}_{day}'.encode()))


def get_today() -> date:
    return datetime.now(timezone.utc).date()


def draw_for_command(
    command: str, day: date | None = None, background: Literal['dark', 'light'] = 'dark'
) -> Drawing | None:
    """
    Draw the picture in the help of a program, a group or a command.

    :param command: The words that call it, as in :data:`PICTURES`.
    :param day: Only for tests.
    :param background: The background of the terminal.
    :return: None if it has no picture.
    """
    name = PICTURES.get(command, None if ' ' in command else 'cell')
    if name is None:
        return None
    day = day or get_today()
    if name == 'crystal' and is_holiday(day):
        name = 'snowflake'
    seed, options = get_seed(day), {}
    if name == 'logo':
        name = SPECIAL.get(SpecialDate.find(day), name)
    if name == 'cake':
        options['age'] = day.year - 2020
    if name == 'cat':
        seed = str(randrange(100_000))  # nobody knows before looking
    if name in MODELS:
        argument, function = MODELS[name]
        options[argument] = Random(seed).choice([*_load(function)()])
        seed = str(randrange(100_000))
    return draw(name, seed, background, **options)


def _load(function: str) -> Callable[..., Any]:
    """A function of this package. Only the modules that are needed are imported."""
    module, name = function.split('.')
    return getattr(import_module(f'{__name__}.{module}'), name)


def get_names() -> list[str]:
    """
    The names of all pictures.
    """
    return sorted([*GENERATED, *get_static_names()])


def draw(name: str, seed: str = '', background: Literal['dark', 'light'] = 'dark', **options: Any) -> Drawing:
    """
    Draw a picture.

    :param name: One of :func:`get_names`.
    :param seed: Any text. Not used for static pictures.
    :param background: The background of the terminal, for the shadows of some pictures.
    :param options: Other arguments for the function of a generated picture, *e.g.* ``residue='Phe'``.
    :raises ValueError: If there is no picture with this name.
    """
    if name in get_static_names():
        return read_drawing(name)
    if name not in GENERATED:
        raise ValueError(f'No picture {name!r}, only {", ".join(get_names())}')
    generate: Callable[..., Picture] = _load(GENERATED[name])
    # NB: The seed must stay a string, since an integer with the same digits gives other pictures
    if name in SHADED:
        options['background'] = background
    caption, lines = generate(Random(seed), **options)
    logger.debug('Drew %s: %s (seed %s)', name, caption, seed)
    return Drawing(lines, caption, seed)
