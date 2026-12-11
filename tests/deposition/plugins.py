"""Dummy plugins, registered through entry points in the tests."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Finding, Severity
from xtl.deposition.core.manifest import Step
from xtl.deposition.core.metadata import Hint, MetadataOption
from xtl.deposition.core.protocols import Bundle, Validator
from xtl.deposition.core.tables import SourceOptions, TargetMetadata
from xtl_core.options import Option


class DummySource:
    """A refinement program's output: a model and its reflections, in a directory."""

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
        return {'structure': inputs['model'].read_text(encoding='utf-8'), 'diffraction': [self.options.scale]}

    def check(self, bundle: Bundle) -> list[Finding]:
        if self.options.scale != 1.0:
            return [Finding(Severity.WARNING, 'dummy.scaled', f'intensities scaled by {self.options.scale}')]
        return []

    def hints(self, bundle: Bundle) -> dict[str, Hint]:
        return {'datasets[native].source.wavelength': Hint(value=0.9792, origin='data.mtz')}


class EmptyModel:
    """Fails a built model that is empty."""

    name: ClassVar[str] = 'nonempty'
    resources: ClassVar[tuple[str, ...]] = ()

    def __call__(self, artifacts: Sequence[Artifact]) -> list[Finding]:
        return [
            Finding(Severity.ERROR, 'dummy.empty', 'empty model', where=a.path.name)
            for a in artifacts
            if a.kind == 'model' and not a.path.read_text(encoding='utf-8').strip()
        ]


class _DummyTarget:
    name: ClassVar[str]
    requires: ClassVar[frozenset[str]]

    class Metadata(TargetMetadata):
        title: str | None = MetadataOption(desc='Title of the entry', needed_for=Step.BUILD)
        wavelength: float | None = MetadataOption(
            desc='Wavelength, in Å', needed_for=Step.VALIDATE, concept='datasets[native].source.wavelength'
        )
        email: str | None = MetadataOption(desc='E-mail of the depositor', needed_for=Step.BUNDLE)

    def __init__(self, metadata: '_DummyTarget.Metadata'):
        self.metadata = metadata

    def validators(self) -> Sequence[Validator]:
        return [EmptyModel()]

    def check(self, bundle: Bundle) -> list[Finding]:
        return []

    def build(self, bundle: Bundle, out_dir: Path) -> list[Artifact]:
        path = out_dir / 'model.cif'
        path.write_text(bundle['structure'], encoding='utf-8')
        return [Artifact.from_file(path, 'model')]

    def bundle(self, artifacts: Sequence[Artifact], out_dir: Path) -> Artifact:
        path = out_dir / 'upload.txt'
        path.write_text(f'{self.metadata.email}\n' + ''.join(f'{a.path.name}\n' for a in artifacts), encoding='utf-8')
        return Artifact.from_file(path, 'bundle')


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
