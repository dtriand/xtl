"""
The domain models that sources read files into and targets build from, by their name in the bundle.

* :mod:`.bundle`: the models by name, and the check of what a source gives
* :mod:`.fields`: the archive items each model field is written to
* :mod:`.structure`: ``structure``, the atomic model with its coordinate esds
* :mod:`.diffraction`: ``datasets``, the diffraction datasets by id, with their radiation source and reflections
* :mod:`.powder`: powder diffraction datasets, with their profile, and the fit to them
* :mod:`.refinement`: ``refinement``, the software, least-squares and restraint statistics, and the fit to each
  dataset

They import nothing from the rest of :mod:`xtl.deposition`, so they can move into xtl's shared classes later.
"""

from xtl.deposition.models.bundle import MODELS, check_bundle
from xtl.deposition.models.fields import ARCHIVES, ModelOption, category, field_items, item_values
from xtl.deposition.models.diffraction import (
    DiffractionSet,
    DiffractionSetBase,
    Probe,
    RadiationSource,
    Reflections,
    SourceClass,
    Wavelength,
)
from xtl.deposition.models.powder import PowderDiffractionSet, PowderFit, PowderProfile
from xtl.deposition.models.refinement import FitStatistics, LeastSquares, Refinement, RestraintStatistics, Software
from xtl.deposition.models.structure import AtomESD, AtomKey, Structure

__all__ = [
    'ARCHIVES',
    'MODELS',
    'AtomESD',
    'AtomKey',
    'DiffractionSet',
    'DiffractionSetBase',
    'FitStatistics',
    'LeastSquares',
    'ModelOption',
    'PowderDiffractionSet',
    'PowderFit',
    'PowderProfile',
    'Probe',
    'RadiationSource',
    'Refinement',
    'Reflections',
    'RestraintStatistics',
    'Software',
    'SourceClass',
    'Structure',
    'Wavelength',
    'category',
    'check_bundle',
    'field_items',
    'item_values',
]
