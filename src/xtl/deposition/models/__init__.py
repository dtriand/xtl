"""
The domain models that sources read files into and targets build from, by their name in the bundle.

* :mod:`.structure`: ``structure``, the atomic model with its coordinate esds

They import nothing from the rest of :mod:`xtl.deposition`, so they can move into xtl's shared classes later.
"""

from xtl.deposition.models.structure import AtomESD, AtomKey, Structure

__all__ = ['AtomESD', 'AtomKey', 'Structure']
