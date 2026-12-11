"""
The protocols that sources, targets and validators implement.

A *source* reads a program's files into neutral domain models, and a *target* builds an archive's files from them.
Sources list the models they provide and targets the models they require, so any source can feed any target that
requires no more than the source provides.

A source is created with its options (the ``[source]`` table of the deposition's TOML), and a target with its
metadata (the ``[target]`` table). What the workflow needs before that, such as the name and the models, is on the
class.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Finding
from xtl.deposition.core.metadata import Hint
from xtl.deposition.core.tables import SourceOptions, TargetMetadata

__all__ = ['Bundle', 'Source', 'Target', 'Validator']

Bundle = Mapping[str, Any]
"""Domain models by name, e.g. ``{'structure': ..., 'diffraction': [...]}``, with the names in :attr:`Source.provides`"""


@runtime_checkable
class Source(Protocol):
    """Reads a program's files into domain models."""

    name: ClassVar[str]
    """Name on the command line, e.g. ``phenix``"""
    provides: ClassVar[frozenset[str]]
    """Names of the domain models that :meth:`read` returns"""

    # A property rather than a ClassVar, which is invariant and so rejects a subclass; an implementation defines it as
    # a nested class, e.g. `class Options(SourceOptions): ...`
    @property
    def Options(self) -> type[SourceOptions]:
        """Model of the ``[source]`` table, with a ``format`` of its own"""
        ...

    @classmethod
    def discover(cls, path: Path) -> dict[str, Path]:
        """The input files for ``path`` (e.g. a refinement's output directory), by role, e.g.
        ``{'model': ..., 'reflections': ...}``."""
        ...

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        """Read the input files, by role as from :meth:`discover`, into domain models."""
        ...

    def check(self, bundle: Bundle) -> list[Finding]:
        """Checks between the input files, e.g. that they come from the same refinement."""
        ...

    def hints(self, bundle: Bundle) -> dict[str, Hint]:
        """
        Values for the target's metadata, keyed by domain concept rather than by target field, e.g.
        ``datasets[native].source.beamline``; see :mod:`.metadata`.
        """
        ...


@runtime_checkable
class Validator(Protocol):
    """Checks built files, e.g. against a dictionary."""

    name: ClassVar[str]
    """Name in the ``origin`` of its findings, e.g. ``ddl2``"""
    resources: ClassVar[tuple[str, ...]]
    """Names of the pinned resources it needs, e.g. dictionaries"""

    def __call__(self, artifacts: Sequence[Artifact]) -> list[Finding]:
        """Check the built files."""
        ...


@runtime_checkable
class Target(Protocol):
    """Builds an archive's files from domain models."""

    name: ClassVar[str]
    """Name on the command line, e.g. ``pdb``"""
    requires: ClassVar[frozenset[str]]
    """Names of the domain models it needs"""

    @property
    def Metadata(self) -> type[TargetMetadata]:
        """
        Model of the ``[target]`` table, with a ``format`` of its own; a nested class, like :attr:`Source.Options`
        """
        ...

    def validators(self) -> Sequence[Validator]:
        """The validators to run on the built files."""
        ...

    def check(self, bundle: Bundle) -> list[Finding]:
        """Checks before building, e.g. for missing metadata."""
        ...

    def build(self, bundle: Bundle, out_dir: Path) -> list[Artifact]:
        """Write the archive's files to ``out_dir``."""
        ...

    def bundle(self, artifacts: Sequence[Artifact], out_dir: Path) -> Artifact:
        """Package the built files for upload; never submits them."""
        ...
