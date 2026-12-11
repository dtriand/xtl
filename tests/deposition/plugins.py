"""Dummy plugins, registered through entry points in the tests."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Finding
from xtl.deposition.core.metadata import Hint, MetadataOption
from xtl.deposition.core.manifest import Step
from xtl.deposition.core.protocols import Bundle, Validator
from xtl.deposition.core.tables import SourceOptions, TargetMetadata
from xtl_core.options import Option


class DummySource:
    """A refinement program's output: a model and its reflections."""

    name: ClassVar[str] = 'dummy'
    provides: ClassVar[frozenset[str]] = frozenset({'structure', 'diffraction'})

    class Options(SourceOptions):
        scale: float = Option(default=1.0, desc='Scale of the intensities')

    def __init__(self, options: 'DummySource.Options'):
        self.options = options

    @classmethod
    def discover(cls, path: Path) -> dict[str, Path]:
        return {'model': path / 'model.cif', 'reflections': path / 'data.mtz'}

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        return {'structure': 'S', 'diffraction': [self.options.scale]}

    def check(self, bundle: Bundle) -> list[Finding]:
        return []

    def hints(self, bundle: Bundle) -> dict[str, Hint]:
        return {'datasets[native].source.wavelength': Hint(value=0.9792, origin='dummy')}


class _DummyTarget:
    name: ClassVar[str]
    requires: ClassVar[frozenset[str]]

    class Metadata(TargetMetadata):
        title: str | None = MetadataOption(desc='Title of the entry', needed_for=Step.BUILD)

    def __init__(self, metadata: TargetMetadata):
        self.metadata = metadata

    def validators(self) -> Sequence[Validator]:
        return []

    def check(self, bundle: Bundle) -> list[Finding]:
        return []

    def build(self, bundle: Bundle, out_dir: Path) -> list[Artifact]:
        path = out_dir / 'model.cif'
        path.write_text('data_model\n', encoding='utf-8')
        return [Artifact.from_file(path, 'model')]

    def bundle(self, artifacts: Sequence[Artifact], out_dir: Path) -> Artifact:
        return artifacts[0]


class DummyMX(_DummyTarget):
    """An MX target: a model and diffraction data."""

    name: ClassVar[str] = 'dummy.mx'
    requires: ClassVar[frozenset[str]] = frozenset({'structure', 'diffraction'})


class DummyEM(_DummyTarget):
    """An EM target, which needs a map that the dummy source doesn't provide."""

    name: ClassVar[str] = 'dummy.em'
    requires: ClassVar[frozenset[str]] = frozenset({'structure', 'map'})


class Incomplete:
    """Not a source: no models, no options, and only one method."""

    name: ClassVar[str] = 'incomplete'

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        return {}
