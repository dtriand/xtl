from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.inputs import InputRole
from xtl.deposition.core.findings import Finding, Severity, Waiver
from xtl.deposition.core.metadata import Hint
from xtl.deposition.core.protocols import Bundle, Source, Target, Validator
from xtl.deposition.core.resources import Resource, ResourceFile
from xtl.deposition.core.tables import SourceOptions, TargetMetadata
from xtl_core.options import Option


# A dummy source, validator and target. The annotated assignments after them make a type checker verify them against
# the protocols; the tests check them at runtime


class DummySource:
    name: ClassVar[str] = 'dummy'
    provides: ClassVar[frozenset[str]] = frozenset({'structure', 'diffraction'})
    inputs: ClassVar[dict[str, InputRole]] = {
        'model': InputRole(description='The model'),
        'reflections': InputRole(description='The reflections'),
    }

    class Options(SourceOptions):
        scale: float = Option(default=1.0)

    def __init__(self, options: 'DummySource.Options'):
        self.options = options

    @classmethod
    def identify(cls, path: Path) -> str | None:
        if path.name == 'model.cif':
            return 'model'
        return 'reflections' if path.suffix.lower() == '.mtz' else None

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        return {'structure': 'S', 'diffraction': [self.options.scale]}

    def check(self, bundle: Bundle) -> list[Finding]:
        return [Finding(Severity.INFO, 'dummy.read', 'read', origin=f'source:{self.name}')]

    def hints(self, bundle: Bundle) -> dict[str, Hint]:
        return {'datasets[native].source.beamline': Hint(value='I04', origin='image header', reliable=False)}


class DummyValidator:
    name: ClassVar[str] = 'nonempty'
    resources: tuple[Resource, ...] = ()

    def __call__(self, artifacts: Sequence[Artifact], resources: Mapping[str, ResourceFile]) -> list[Finding]:
        return [
            Finding(Severity.ERROR, 'dummy.empty', 'empty file', where=a.path.name, origin=f'validator:{self.name}')
            for a in artifacts
            if a.path.stat().st_size == 0
        ]


class DummyTarget:
    name: ClassVar[str] = 'dummy'
    requires: ClassVar[frozenset[str]] = frozenset({'structure'})

    class Metadata(TargetMetadata):
        title: str | None = Option(default=None)

    def __init__(self, metadata: 'DummyTarget.Metadata'):
        self.metadata = metadata

    def validators(self) -> Sequence[Validator]:
        return [DummyValidator()]

    def default_waivers(self) -> Sequence[Waiver]:
        return []

    def check(self, bundle: Bundle) -> list[Finding]:
        if self.metadata.title is None:
            return [Finding(Severity.ERROR, 'dummy.missing', 'title is missing', where='target.title')]
        return []

    def build(self, bundle: Bundle, out_dir: Path) -> list[Artifact]:
        path = out_dir / 'model.txt'
        path.write_text(f'{self.metadata.title}: {bundle["structure"]}\n', encoding='utf-8')
        return [Artifact.from_file(path, 'model')]

    def bundle(self, artifacts: Sequence[Artifact], out_dir: Path) -> Artifact:
        path = out_dir / 'bundle.txt'
        path.write_text(''.join(a.path.read_text(encoding='utf-8') for a in artifacts), encoding='utf-8')
        return Artifact.from_file(path, 'bundle')


source: Source = DummySource(DummySource.Options())
target: Target = DummyTarget(DummyTarget.Metadata(title='T'))
validator: Validator = DummyValidator()


class TestSource:
    def test_isinstance(self):
        assert isinstance(DummySource(DummySource.Options()), Source)

    def test_not_a_source(self):
        assert not isinstance(DummyValidator(), Source)

    def test_class_attributes(self):
        assert DummySource.provides >= DummyTarget.requires
        assert DummySource.Options().scale == 1.0

    def test_round_trip(self, tmp_path):
        src = DummySource(DummySource.Options(scale=2.0))
        bundle = src.read({'model': tmp_path / 'model.cif', 'reflections': tmp_path / 'data.mtz'})
        assert bundle['diffraction'] == [2.0]
        assert src.check(bundle)[0].origin == 'source:dummy'


class TestTarget:
    def test_isinstance(self):
        assert isinstance(DummyTarget(DummyTarget.Metadata()), Target)

    def test_not_a_target(self):
        assert not isinstance(DummySource(DummySource.Options()), Target)

    def test_check(self):
        assert [f.code for f in DummyTarget(DummyTarget.Metadata()).check({})] == ['dummy.missing']

    def test_round_trip(self, tmp_path):
        tgt = DummyTarget(DummyTarget.Metadata(title='T'))
        artifacts = tgt.build(DummySource(DummySource.Options()).read({}), tmp_path)
        assert all(a.is_unchanged() for a in artifacts)
        assert [f for v in tgt.validators() for f in v(artifacts, {})] == []
        assert tgt.bundle(artifacts, tmp_path).path.read_text(encoding='utf-8') == 'T: S\n'


class TestValidator:
    def test_isinstance(self):
        assert isinstance(DummyValidator(), Validator)

    def test_findings(self, tmp_path):
        empty = tmp_path / 'empty.cif'
        empty.write_bytes(b'')
        findings = DummyValidator()([Artifact.from_file(empty, 'model')], {})
        assert [(f.code, f.where, f.origin) for f in findings] == [('dummy.empty', 'empty.cif', 'validator:nonempty')]
