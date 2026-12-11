"""
The bundle: the domain models a source reads its files into, by name.

``structure``, ``datasets`` and ``refinement`` have models here, and :func:`check_bundle` checks that a source gave
what it promised. A model this package doesn't know, e.g. one a plugin adds, passes unchecked.
"""

from collections.abc import Iterable, Mapping
from typing import Any

from xtl.deposition.models.diffraction import DiffractionSet
from xtl.deposition.models.refinement import Refinement
from xtl.deposition.models.structure import Structure

__all__ = ['MODELS', 'check_bundle']

MODELS: dict[str, str] = {
    'structure': 'a Structure',
    'datasets': 'a dict of DiffractionSet by id',
    'refinement': 'a Refinement',
}
"""The models this package defines, by their name in the bundle, with what each must be"""


def check_bundle(bundle: Mapping[str, Any], provides: Iterable[str]) -> list[str]:
    """
    What is wrong with a source's bundle: a model it promised and didn't give, or gave and didn't promise, a model of
    the wrong type, or a refinement that refers to datasets the bundle doesn't have, or has of another kind.

    :param bundle: the models, by name
    :param provides: the names of the models the source promised
    :return: the problems, for a person to read; empty if there are none
    """
    provides = set(provides)
    problems = [f'{name!r} is missing' for name in sorted(provides - bundle.keys())]
    problems += [f"{name!r} isn't among the models it provides" for name in sorted(bundle.keys() - provides)]

    if 'structure' in bundle and not isinstance(bundle['structure'], Structure):
        problems.append(f"'structure' must be {MODELS['structure']}, not {type(bundle['structure']).__name__}")

    datasets = bundle.get('datasets')
    if 'datasets' in bundle:
        if not isinstance(datasets, Mapping):
            problems.append(f"'datasets' must be {MODELS['datasets']}, not {type(datasets).__name__}")
            datasets = None
        else:
            for key, ds in datasets.items():
                if not isinstance(ds, DiffractionSet):
                    problems.append(f'dataset {key!r} must be a DiffractionSet, not {type(ds).__name__}')
                elif ds.id != key:
                    problems.append(f'dataset {key!r} has id {ds.id!r}')

    if 'refinement' in bundle:
        refinement = bundle['refinement']
        if not isinstance(refinement, Refinement):
            problems.append(f"'refinement' must be {MODELS['refinement']}, not {type(refinement).__name__}")
        elif isinstance(datasets, Mapping):
            for key, fit in refinement.datasets.items():
                if key not in datasets:
                    problems.append(f'the refinement has a fit to dataset {key!r}, which the bundle has not')
                elif isinstance(ds := datasets[key], DiffractionSet) and fit.kind != ds.kind:
                    problems.append(f"the fit to dataset {key!r} is for {fit.kind} data, but it's {ds.kind}")
    return problems
