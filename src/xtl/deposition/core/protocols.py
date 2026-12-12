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
from xtl.deposition.core.findings import Finding, Waiver
from xtl.deposition.core.inputs import InputRole
from xtl.deposition.core.metadata import Hint
from xtl.deposition.core.resources import Resource, ResourceFile
from xtl.deposition.core.tables import SourceOptions, TargetMetadata

__all__ = ['Bundle', 'Source', 'Target', 'Validator', 'metadata_model', 'options_model']

Bundle = Mapping[str, Any]
"""
Domain models by name, e.g. ``{'structure': ..., 'datasets': {...}, 'refinement': ...}``, with the names in
:attr:`Source.provides`; see :mod:`xtl.deposition.models`
"""


@runtime_checkable
class Source(Protocol):
    """Reads a program's files into domain models."""

    name: ClassVar[str]
    """Name on the command line, e.g. ``phenix``"""
    provides: ClassVar[frozenset[str]]
    """Names of the domain models that :meth:`read` returns"""
    inputs: ClassVar[dict[str, InputRole]]
    """The input files it reads, by role, e.g. ``{'pdcif': InputRole(description='The pdCIF from GSAS2CIF'), ...}``"""

    def __init__(self, options: Any, /) -> None:
        """Create the source with its options, an instance of :attr:`Options`."""
        ...

    # A property rather than a ClassVar, which is invariant and so rejects a subclass; an implementation defines it as
    # a nested class, e.g. `class Options(SourceOptions): ...`
    @property
    def Options(self) -> type[SourceOptions]:
        """Model of the ``[source]`` table, with a ``format`` of its own"""
        ...

    @classmethod
    def identify(cls, path: Path) -> str | None:
        """
        The role of an input file, from a quick look at it, e.g. its name or first lines; ``None`` if it's none of
        the source's :attr:`inputs`. ``init`` maps the files it's given to roles with it (see :mod:`.inputs`).
        """
        ...

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        """Read the input files, by role, into domain models."""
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

    @property
    def resources(self) -> Sequence[Resource]:
        """The resources it needs, e.g. a dictionary, which the workflow fetches before calling it."""
        ...

    def __call__(self, artifacts: Sequence[Artifact], resources: Mapping[str, ResourceFile]) -> list[Finding]:
        """
        Check the built files.

        :param resources: the files of :attr:`resources`, by their name
        """
        ...


@runtime_checkable
class Target(Protocol):
    """Builds an archive's files from domain models."""

    name: ClassVar[str]
    """Name on the command line, e.g. ``pdb``"""
    requires: ClassVar[frozenset[str]]
    """Names of the domain models it needs"""

    def __init__(self, metadata: Any, /) -> None:
        """Create the target with its metadata, an instance of :attr:`Metadata`."""
        ...

    @property
    def Metadata(self) -> type[TargetMetadata]:
        """
        Model of the ``[target]`` table, with a ``format`` of its own; a nested class, like :attr:`Source.Options`
        """
        ...

    def validators(self) -> Sequence[Validator]:
        """The validators to run on the built files."""
        ...

    def default_waivers(self) -> Sequence[Waiver]:
        """
        Findings the target expects and accepts, e.g. a key that its files repeat on purpose; applied after the TOML's
        waivers, and reported as waived by default.
        """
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


# `Options` and `Metadata` are properties in the protocols, which a type checker won't read from a class
def options_model(source: type[Source]) -> type[SourceOptions]:
    """The model of a source's ``[source]`` table, its nested ``Options`` class."""
    return getattr(source, 'Options')


def metadata_model(target: type[Target]) -> type[TargetMetadata]:
    """The model of a target's ``[target]`` table, its nested ``Metadata`` class."""
    return getattr(target, 'Metadata')
