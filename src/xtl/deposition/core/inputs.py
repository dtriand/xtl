"""
A source's input files, by role: what a source declares, and how the files given to ``init`` are mapped to roles.

A source declares its roles, e.g. ``pdcif``, ``lst`` and ``ent``, and recognises a file of each with
:meth:`~.protocols.Source.identify`. ``init`` takes files by role with a flag each (``--lst a.lst``) and any others
as they come (``a.cif a.lst a.ent``), which :func:`map_inputs` gives the roles of. It fails loudly rather than guess:
on a file no role recognises, two files for one role, or a required role left without a file, naming the flag to use.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Protocol

from pydantic import ConfigDict

from xtl_core.options import Option, Options

__all__ = ['HasInputs', 'InputRole', 'SourceError', 'flag', 'map_inputs']

ROLE = re.compile(r'[a-z][a-z0-9_]*')
"""What a role's name looks like, so that it makes a command-line flag"""


class SourceError(Exception):
    """A source can't read its inputs, or wasn't given the ones it needs."""


class InputRole(Options):
    """An input file a source reads, as it declares it."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    description: str = Option(min_length=1, desc='What the file is, e.g. "The pdCIF from GSAS2CIF"')
    required: bool = Option(default=True, desc='Whether the source needs it')


class HasInputs(Protocol):
    """What :func:`map_inputs` needs of a source; a :class:`~.protocols.Source` has it."""

    name: ClassVar[str]
    inputs: ClassVar[dict[str, InputRole]]

    @classmethod
    def identify(cls, path: Path) -> str | None: ...


def flag(role: str) -> str:
    """The command-line flag of a role, e.g. ``--pdcif``."""
    return '--' + role.replace('_', '-')


def map_inputs(
    source: type[HasInputs], files: Sequence[str | Path] = (), given: Mapping[str, str | Path] | None = None
) -> dict[str, Path]:
    """
    The input files of a source by role: those ``given`` by role, and ``files`` by the role the source recognises in
    each.

    :param source: the source
    :param files: files whose roles the source works out
    :param given: files by role, e.g. from flags
    :return: the files by role, in the order the source declares the roles
    :raises SourceError: for a role the source doesn't have, a file that doesn't exist or that no role recognises, two
        files for one role, or a required role without a file
    """
    roles = source.inputs
    given = {role: Path(path) for role, path in (given or {}).items()}
    if unknown := sorted(set(given) - set(roles)):
        raise SourceError(f'source {source.name!r} has no input(s) {", ".join(unknown)}; it reads {_listed(roles)}')
    for role, path in given.items():
        if not path.is_file():
            raise SourceError(f'{flag(role)} {path}: no such file')

    found: dict[str, list[Path]] = {}
    for path in map(Path, files):
        if not path.is_file():
            raise SourceError(f'{path}: no such file')
        role = source.identify(path)
        if role is None:
            raise SourceError(f"{path} isn't an input of source {source.name!r}, which reads {_listed(roles)}")
        if role not in roles:
            raise SourceError(f'source {source.name!r} took {path} for {role!r}, which is none of its inputs')
        if role in given:
            if path.resolve() != given[role].resolve():
                raise SourceError(f'{path} looks like the {role}, which {flag(role)} names already ({given[role]})')
            continue
        found.setdefault(role, []).append(path)

    for role, paths in found.items():
        if len(paths) > 1:
            listed = ', '.join(str(p) for p in paths)
            raise SourceError(f'several files could be the {role}: {listed}; name one with {flag(role)}')

    inputs = given | {role: paths[0] for role, paths in found.items()}
    if missing := [role for role, spec in roles.items() if spec.required and role not in inputs]:
        listed = '; '.join(f'{role} ({roles[role].description}): name it with {flag(role)}' for role in missing)
        raise SourceError(f'missing input(s) of source {source.name!r}: {listed}')
    return {role: inputs[role] for role in roles if role in inputs}


def _listed(roles: Mapping[str, InputRole]) -> str:
    return ', '.join(roles) or 'nothing'
