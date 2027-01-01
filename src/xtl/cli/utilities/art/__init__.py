"""
Small pictures for the help of xtl's programs. There are two kinds, and :func:`draw` makes any of them by its name:

- Generated ones, which are mostly simulated scattering patterns. Each seed gives another one, *e.g.* of another lattice,
  and the same seed gives the same one again. To add one, write a function that draws it on a
  :class:`~xtl.cli.utilities.art.canvas.Canvas`, and name it in :data:`GENERATED`.
- Static ones, which are text files that are made by hand. To add one, add a file, see
  :mod:`xtl.cli.utilities.art.static`.

To see them in a terminal, all or only some of them:

.. code-block:: shell

    python -m xtl.cli.utilities.art
    python -m xtl.cli.utilities.art crystal logo --seed 42

They are decorations: positions and symmetries are right, but intensities are often stretched to be visible, and scales
are arbitrary.
"""

from collections.abc import Callable, Sequence
from importlib import import_module
import logging
from random import Random

from xtl.cli.utilities.art.canvas import Picture
from xtl.cli.utilities.art.drawing import Cell, Drawing, Ink, can_show, to_text
from xtl.cli.utilities.art.static import get_static_names, read_drawing

__all__ = ['GENERATED', 'PROGRAMS', 'Drawing', 'can_show', 'draw', 'get_kind', 'get_names', 'to_text']

logger = logging.getLogger(__name__)

GENERATED = {
    'cell': 'crystals.draw_cell',
    'clusters': 'clusters.draw_clusters',
    'crystal': 'crystals.draw_diffraction',
    'ewald': 'sketches.draw_ewald',
    'experiment': 'sketches.draw_experiment',
    'log': 'sketches.draw_log',
    'orbital': 'sketches.draw_orbital',
    'powder': 'crystals.draw_powder',
    'saxs': 'saxs.draw_saxs',
    'snowflake': 'crystals.draw_snowflake',
}
"""The generated pictures by name, and the functions that draw them, in the modules of this package"""

PROGRAMS = {
    'diffplot': 'powder',
    'difftegrate': 'powder',
    'xtl.admin': 'log',
    'xtl.config': 'orbital',
    'xtl.diffraction': 'crystal',
    'xtl.diffraction plot': 'crystal',
    'xtl.diffraction integrate': 'powder',
    'xtl.diffraction correlate': 'clusters',
    'xtl.math': 'ewald',
    'xtl.nanobragg': 'experiment',
    'xtl.saxs': 'saxs',
}
"""The pictures of programs and groups, by the words that call them. Other programs have a unit cell"""


def get_kind(words: Sequence[str]) -> str | None:
    """
    The name of the picture of a program or a group. None if it has none.

    :param words: The words that call it, *e.g.* ``['xtl.diffraction', 'plot']``.
    """
    return PROGRAMS.get(' '.join(words), 'cell' if len(words) == 1 else None)


def get_names() -> list[str]:
    """
    The names of all pictures.
    """
    return sorted([*GENERATED, *get_static_names()])


def draw(name: str, seed: str = '') -> Drawing:
    """
    Draw a picture. What a generated one shows, and its seed, are only in a debug message.

    :param name: One of :func:`get_names`.
    :param seed: Any text. It doesn't change static pictures.
    :raises ValueError: If there is no picture with this name.
    """
    if name in get_static_names():
        return read_drawing(name)
    if name not in GENERATED:
        raise ValueError(f'No picture {name!r}, only {", ".join(get_names())}')
    # Only what is drawn is imported
    module, function = GENERATED[name].split('.')
    generate: Callable[[Random], Picture] = getattr(import_module(f'{__name__}.{module}'), function)
    # NB: A string gives the same numbers on all computers, and other numbers than an integer with the same digits
    caption, lines = generate(Random(seed))
    logger.debug('Drew %s: %s (seed %s)', name, caption, seed)
    cells = [[Cell(character, Ink('pattern', strength)) for character, strength in line] for line in lines]
    return Drawing(cells, caption, seed)
