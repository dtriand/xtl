"""
Small pictures for the help of xtl's programs. There are two kinds, and :func:`draw` makes any of them by its name:

- Generated ones, which are mostly simulated scattering patterns. To add one, write a function that draws it on a
  :class:`~xtl.cli.utilities.art.canvas.Canvas`, and name it in :data:`GENERATED`. Scattering patterns are in
  :mod:`~xtl.cli.utilities.art.patterns`, all others in :mod:`~xtl.cli.utilities.art.sketches`, and the calculations
  for both in :mod:`~xtl.cli.utilities.art.physics`.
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
from random import Random
from zlib import crc32

from xtl.cli.utilities.art.canvas import Picture
from xtl.cli.utilities.art.drawing import Cell, Drawing, Ink, can_show, to_text
from xtl.cli.utilities.art.static import get_static_names, read_drawing

__all__ = ['GENERATED', 'PICTURES', 'Drawing', 'can_show', 'draw', 'draw_for_command', 'get_names', 'to_text']

logger = logging.getLogger(__name__)

# fmt: off
GENERATED = {
    'cell':       'sketches.draw_cell',
    'clusters':   'patterns.draw_clusters',
    'crystal':    'patterns.draw_diffraction',
    'ewald':      'sketches.draw_ewald',
    'experiment': 'sketches.draw_experiment',
    'log':        'sketches.draw_log',
    'orbital':    'sketches.draw_orbital',
    'powder':     'patterns.draw_powder',
    'saxs':       'patterns.draw_saxs',
    'snowflake':  'patterns.draw_snowflake',
}
"""The generated pictures by name, and the functions that draw them, in the modules of this package"""

PICTURES = {
    'diffplot':        'powder',
    'difftegrate':     'powder',
    'xtl':             'logo',
    'xtl.admin':       'log',
    'xtl.config':      'orbital',
    'xtl.diffraction': 'crystal',
    'xtl.math':        'ewald',
    'xtl.nanobragg':   'experiment',
    'xtl.saxs':        'saxs',
}
# fmt: on
"""
The names of the pictures in the help, by the words that call a program, a group or a command, *e.g.*
``xtl.diffraction plot``. Other programs have a unit cell, and other groups and commands have none
"""


def is_holiday(day: date) -> bool:
    """
    Whether it is that time of the year.
    """
    return (day.month, day.day) >= (12, 20) or (day.month, day.day) <= (1, 6)


def draw_for_command(command: str, day: date | None = None) -> Drawing | None:
    """
    Draw the picture in the help of a program, a group or a command.

    :param command: The words that call it, as in :data:`PICTURES`.
    :param day: Only for tests.
    :return: None if it has no picture.
    """
    from xtl import __version__

    name = PICTURES.get(command, None if ' ' in command else 'cell')
    if name is None:
        return None
    day = day or datetime.now(timezone.utc).date()
    if name == 'crystal' and is_holiday(day):
        name = 'snowflake'
    return draw(name, str(crc32(f'{__version__}_{day}'.encode())))


def get_names() -> list[str]:
    """
    The names of all pictures.
    """
    return sorted([*GENERATED, *get_static_names()])


def draw(name: str, seed: str = '') -> Drawing:
    """
    Draw a picture.

    :param name: One of :func:`get_names`.
    :param seed: Any text. Not used for static pictures.
    :raises ValueError: If there is no picture with this name.
    """
    if name in get_static_names():
        return read_drawing(name)
    if name not in GENERATED:
        raise ValueError(f'No picture {name!r}, only {", ".join(get_names())}')
    # Only what is drawn is imported
    module, function = GENERATED[name].split('.')
    generate: Callable[[Random], Picture] = getattr(import_module(f'{__name__}.{module}'), function)
    # NB: The seed must stay a string, since an integer with the same digits gives other pictures
    caption, lines = generate(Random(seed))
    logger.debug('Drew %s: %s (seed %s)', name, caption, seed)
    cells = [[Cell(character, Ink('pattern', strength)) for character, strength in line] for line in lines]
    return Drawing(cells, caption, seed)
