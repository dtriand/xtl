"""Dummy plugins, and how the tests register them through entry points."""

from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import ClassVar, Literal

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.inputs import InputRole
from xtl.deposition.core.findings import Finding, Severity, Waiver
from xtl.deposition.core.manifest import Step
from xtl.deposition.core.metadata import Hint, MetadataOption
from xtl.deposition.core.protocols import Bundle, Validator
from xtl.deposition.core.registry import SOURCES_GROUP, TARGETS_GROUP
from xtl.deposition.core.resources import Resource, ResourceFile
from xtl.deposition.core.tables import SourceOptions, TargetMetadata
from xtl_core.options import Option


class DummySource:
    """
    A refinement program's output: a model and its reflections, in a directory. Its models (`model`, `data`) are
    names the framework has no type for, so they pass the bundle check unchecked.
    """

    name: ClassVar[str] = 'dummy'
    provides: ClassVar[frozenset[str]] = frozenset({'model', 'data'})
    inputs: ClassVar[dict[str, InputRole]] = {
        'model': InputRole(description='The model, model.cif'),
        'reflections': InputRole(description='The reflections, an MTZ file'),
    }

    class Options(SourceOptions):
        scale: float = Option(default=1.0, desc='Scale of the intensities')

    def __init__(self, options: 'DummySource.Options'):
        self.options = options

    @classmethod
    def identify(cls, path: Path) -> str | None:
        if path.name == 'model.cif':
            return 'model'
        return 'reflections' if path.suffix.lower() == '.mtz' else None

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        return {'model': inputs['model'].read_text(encoding='utf-8'), 'data': [self.options.scale]}

    def check(self, bundle: Bundle) -> list[Finding]:
        if self.options.scale != 1.0:
            return [Finding(Severity.WARNING, 'dummy.scaled', f'intensities scaled by {self.options.scale}')]
        return []

    def hints(self, bundle: Bundle) -> dict[str, Hint]:
        return {'datasets[native].source.wavelength': Hint(value=0.9792, origin='data.mtz')}


class EmptyModel:
    """Fails a built model that is empty."""

    name: ClassVar[str] = 'nonempty'
    resources: tuple[Resource, ...] = ()

    def __call__(self, artifacts: Sequence[Artifact], resources: Mapping[str, ResourceFile]) -> list[Finding]:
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

    def default_waivers(self) -> Sequence[Waiver]:
        return [Waiver(code='dummy.expected', reason='the dummy target expects it')]

    def check(self, bundle: Bundle) -> list[Finding]:
        return []

    def build(self, bundle: Bundle, out_dir: Path) -> list[Artifact]:
        path = out_dir / 'model.cif'
        path.write_text(bundle['model'], encoding='utf-8')
        return [Artifact.from_file(path, 'model')]

    def bundle(self, artifacts: Sequence[Artifact], out_dir: Path) -> Artifact:
        path = out_dir / 'upload.txt'
        path.write_text(f'{self.metadata.email}\n' + ''.join(f'{a.path.name}\n' for a in artifacts), encoding='utf-8')
        return Artifact.from_file(path, 'bundle')


class DummyMX(_DummyTarget):
    """An MX target: a model and diffraction data."""

    name: ClassVar[str] = 'dummy.mx'
    requires: ClassVar[frozenset[str]] = frozenset({'model', 'data'})


class DummyEM(_DummyTarget):
    """An EM target, which needs a map that the dummy source doesn't provide."""

    name: ClassVar[str] = 'dummy.em'
    requires: ClassVar[frozenset[str]] = frozenset({'model', 'map'})


class Incomplete:
    """Not a source: no models, no options, and only one method."""

    name: ClassVar[str] = 'incomplete'

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        return {}


class Units(Enum):
    ANGSTROM = 'A'
    NANOMETRE = 'nm'


class TunedSource(DummySource):
    """The dummy source, with options of every kind the command line takes, and one it doesn't."""

    name: ClassVar[str] = 'tuned'

    class Options(DummySource.Options):
        mode: Literal['fast', 'slow'] = Option(default='fast', desc='How to read')
        anisotropic: bool = Option(default=False, desc='Anisotropic scaling')
        units: Units = Option(default=Units.ANGSTROM, desc='Length units')
        log_file: Path | None = Option(default=None, desc='A log to read too')
        resolutions: list[float] = Option(default=[], desc='Resolution shells')


ENTRY_POINTS = f"""[{SOURCES_GROUP}]
dummy = tests.deposition.plugins:DummySource
tuned = tests.deposition.plugins:TunedSource
incomplete = tests.deposition.plugins:Incomplete
broken = tests.deposition.no_such_module:Source

[{TARGETS_GROUP}]
dummy.mx = tests.deposition.plugins:DummyMX
dummy.em = tests.deposition.plugins:DummyEM
"""
"""The dummy plugins, as a package's ``entry_points.txt``"""


def install(path: Path, name: str, entry_points: str) -> None:
    """Install a package's metadata, with its entry points, into a directory on ``sys.path``, as pip would."""
    info = path / f'{name.replace("-", "_")}-0.1.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n', encoding='utf-8')
    (info / 'entry_points.txt').write_text(entry_points, encoding='utf-8')
