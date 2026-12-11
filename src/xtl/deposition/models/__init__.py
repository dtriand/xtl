"""
The domain models that sources read files into and targets build from, by their name in the bundle.

* :mod:`.structure`: ``structure``, the atomic model with its coordinate esds
* :mod:`.diffraction`: ``datasets``, the diffraction datasets by id, with their radiation source and reflections
* :mod:`.powder`: powder diffraction datasets, with their profile

They import nothing from the rest of :mod:`xtl.deposition`, so they can move into xtl's shared classes later.
"""

from xtl.deposition.models.diffraction import (
    DiffractionSet,
    DiffractionSetBase,
    Probe,
    RadiationSource,
    Reflections,
    SourceClass,
    Wavelength,
)
from xtl.deposition.models.powder import PowderDiffractionSet, PowderProfile
from xtl.deposition.models.structure import AtomESD, AtomKey, Structure

__all__ = [
    'AtomESD',
    'AtomKey',
    'DiffractionSet',
    'DiffractionSetBase',
    'PowderDiffractionSet',
    'PowderProfile',
    'Probe',
    'RadiationSource',
    'Reflections',
    'SourceClass',
    'Structure',
    'Wavelength',
]
