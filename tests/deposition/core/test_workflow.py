import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest
import tomlkit

from tests.deposition.plugins import DummyEM, DummyMX, DummySource
from tests.deposition.validators.dictionary import DICTIONARY
from tests.deposition.validators.test_ddl2 import RESOURCE as TEST_DICTIONARY
from xtl.deposition.core import workflow
from xtl.deposition.core.artifacts import sha256_file
from xtl.deposition.core.deposition import DepositionDir, StaleDepositionError
from xtl.deposition.core.findings import Severity
from xtl.deposition.core.inputs import SourceError
from xtl.deposition.core.manifest import Step
from xtl.deposition.core.protocols import Bundle, Validator
from xtl.deposition.core.registry import PluginError, Registry, UnknownPluginError
from xtl.deposition.core.resources import ResourceError, fetch
from xtl.deposition.core.workflow import IncompatiblePairError, build, bundle, check, init, validate
from xtl.deposition.validators.ddl2 import DDL2Validator

REGISTRY = Registry(sources={'dummy': DummySource}, targets={'dummy.mx': DummyMX, 'dummy.em': DummyEM})


class Liar(DummySource):
    """Promises a structure, and reads a string."""

    name: ClassVar[str] = 'liar'
    provides: ClassVar[frozenset[str]] = frozenset({'model', 'data', 'structure'})

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        return dict(super().read(inputs)) | {'structure': 'data_model'}


@pytest.fixture
def refinement(tmp_path):
    """A refinement's output directory, as the dummy source reads it."""
    path = tmp_path / 'refinement'
    path.mkdir()
    (path / 'model.cif').write_text('data_model\n', encoding='utf-8')
    (path / 'data.mtz').write_text('MTZ\n', encoding='utf-8')
    return path


def files(refinement: Path) -> tuple[Path, Path]:
    """The dummy source's input files in a refinement's output directory."""
    return refinement / 'model.cif', refinement / 'data.mtz'


def start(tmp_path, refinement, **options: Any) -> DepositionDir:
    return init(
        tmp_path / 'dep', target='dummy.mx', source='dummy', files=files(refinement), options=options, registry=REGISTRY
    )


@pytest.fixture
def dep(tmp_path, refinement) -> DepositionDir:
    return start(tmp_path, refinement)


def edit(dep: DepositionDir, table: str = 'target', **values: Any) -> None:
    """Set values in a table of the TOML, as a user would."""
    doc = tomlkit.parse(dep.toml_path.read_text(encoding='utf-8'))
    for key, value in values.items():
        doc[table][key] = value  # pyright: ignore[reportIndexIssue]
    dep.toml_path.write_text(tomlkit.dumps(doc), encoding='utf-8')


def waive(dep: DepositionDir, code: str) -> None:
    with open(dep.toml_path, 'a', encoding='utf-8') as f:
        f.write(f'\n[[waive]]\ncode = "{code}"\nreason = "known"\n')


def codes(report, severity: Severity | None = None) -> list[tuple[str, str | None]]:
    return [(f.code, f.where) for f in report.findings if severity is None or f.severity is severity]


class TestInit:
    def test_toml(self, dep, refinement):
        config = dep.load_config()
        assert (config.deposition.target, config.deposition.source) == ('dummy.mx', 'dummy')
        assert dep.inputs(config) == {'model': refinement / 'model.cif', 'reflections': refinement / 'data.mtz'}

    def test_hints(self, dep):
        text = dep.toml_path.read_text(encoding='utf-8')
        assert 'wavelength = 0.9792 # Wavelength, in Å; from data.mtz' in text
        assert '# title = ...  # Title of the entry; needed for build' in text

    def test_options(self, tmp_path, refinement):
        dep = start(tmp_path, refinement, scale=2.0)
        assert dep.load_config().source == {'format': '1.0.0', 'scale': 2.0}

    def test_incompatible(self, tmp_path, refinement):
        with pytest.raises(IncompatiblePairError, match=r"'dummy\.em' requires map, which source 'dummy' does not"):
            init(tmp_path / 'dep', target='dummy.em', source='dummy', files=files(refinement), registry=REGISTRY)
        assert not (tmp_path / 'dep').exists()

    def test_unknown_target(self, tmp_path, refinement):
        with pytest.raises(UnknownPluginError):
            init(tmp_path / 'dep', target='pdb.mx', source='dummy', files=files(refinement), registry=REGISTRY)

    def test_broken_promise(self, tmp_path, refinement):
        registry = Registry(sources={'liar': Liar}, targets={'dummy.mx': DummyMX})
        with pytest.raises(PluginError, match="source 'liar' read a bundle unlike.*'structure' must be a Structure"):
            init(tmp_path / 'dep', target='dummy.mx', source='liar', files=files(refinement), registry=registry)
        assert not (tmp_path / 'dep').exists()

    def test_input_missing(self, tmp_path, refinement):
        with pytest.raises(SourceError, match=r'missing input\(s\).*reflections.*name it with --reflections'):
            init(
                tmp_path / 'dep', target='dummy.mx', source='dummy', files=[refinement / 'model.cif'], registry=REGISTRY
            )
        assert not (tmp_path / 'dep').exists()


class TestCheck:
    def test_missing_for_build(self, dep):
        report = check(dep, registry=REGISTRY)
        assert report.failed(strict=False)
        assert codes(report, Severity.ERROR) == [('metadata.missing', 'target.title')]
        assert report.findings[0].origin == 'deposition'

    def test_missing_later(self, dep):
        # Needed only for bundle: reported, but doesn't fail
        edit(dep, title='T')
        report = check(dep, registry=REGISTRY)
        assert not report.failed(strict=True)
        assert codes(report, Severity.INFO) == [('metadata.missing', 'target.email')]

    def test_recorded(self, dep):
        check(dep, registry=REGISTRY)
        assert dep.load_manifest().steps[Step.CHECK].passed is False

    def test_report_written(self, dep):
        check(dep, registry=REGISTRY)
        data = json.loads((dep.path / 'report.json').read_text(encoding='utf-8'))
        assert data['findings'][0]['code'] == 'metadata.missing'
        assert 'target.title' in (dep.path / 'report.txt').read_text(encoding='utf-8')

    def test_source_warning(self, tmp_path, refinement):
        dep = start(tmp_path, refinement, scale=2.0)
        edit(dep, title='T')
        report = check(dep, registry=REGISTRY)
        assert codes(report, Severity.WARNING) == [('dummy.scaled', None)]
        assert report.findings[0].origin == 'source:dummy'
        assert not report.failed(strict=False)
        assert report.failed(strict=True)

    def test_waived(self, tmp_path, refinement):
        dep = start(tmp_path, refinement, scale=2.0)
        edit(dep, title='T')
        waive(dep, 'dummy.scaled')
        assert not check(dep, strict=True, registry=REGISTRY).failed(strict=True)

    def test_conflict(self, dep):
        edit(dep, title='T', wavelength=1.0)
        report = check(dep, registry=REGISTRY)
        assert codes(report, Severity.WARNING) == [('metadata.conflict', 'target.wavelength')]

    def test_input_missing(self, dep, refinement):
        (refinement / 'model.cif').unlink()
        edit(dep, title='T')
        report = check(dep, registry=REGISTRY)
        assert codes(report, Severity.ERROR) == [('deposition.input_missing', 'model')]

    def test_plugin_gone(self, dep):
        with pytest.raises(UnknownPluginError):
            check(dep, registry=Registry(sources={'dummy': DummySource}))


class TestBuild:
    def test_builds(self, dep):
        edit(dep, title='T')
        report = build(dep, registry=REGISTRY)
        assert not report.failed(strict=False)
        assert (dep.out_dir / 'model.cif').read_text(encoding='utf-8') == 'data_model\n'
        assert dep.load_manifest().passed(Step.BUILD)

    def test_check_fails(self, dep):
        report = build(dep, registry=REGISTRY)
        assert report.failed(strict=False)
        assert not (dep.out_dir / 'model.cif').exists()
        manifest = dep.load_manifest()
        assert not manifest.passed(Step.BUILD)
        assert manifest.artifacts == []

    def test_strict(self, tmp_path, refinement):
        dep = start(tmp_path, refinement, scale=2.0)
        edit(dep, title='T')
        assert build(dep, strict=True, registry=REGISTRY).failed(strict=True)
        assert not dep.load_manifest().passed(Step.BUILD)


@pytest.fixture
def built(dep) -> DepositionDir:
    edit(dep, title='T')
    build(dep, registry=REGISTRY)
    return dep


class TestValidate:
    def test_passes(self, built):
        assert not validate(built, registry=REGISTRY).failed(strict=False)
        assert built.load_manifest().passed(Step.VALIDATE)

    def test_not_built(self, dep):
        with pytest.raises(StaleDepositionError, match='build first'):
            validate(dep, registry=REGISTRY)

    def test_stale(self, built):
        edit(built, title='Another title')
        with pytest.raises(StaleDepositionError, match='the TOML'):
            validate(built, registry=REGISTRY)

    def test_validator(self, tmp_path, refinement):
        (refinement / 'model.cif').write_text('', encoding='utf-8')
        dep = start(tmp_path, refinement)
        edit(dep, title='T')
        build(dep, registry=REGISTRY)
        report = validate(dep, registry=REGISTRY)
        assert codes(report, Severity.ERROR) == [('dummy.empty', 'model.cif')]
        assert report.findings[-1].origin == 'validator:nonempty'
        assert not dep.load_manifest().passed(Step.VALIDATE)


class DictionaryMX(DummyMX):
    """Checks its model against the test dictionary."""

    def validators(self) -> Sequence[Validator]:
        return [DDL2Validator(TEST_DICTIONARY)]


DICTIONARY_REGISTRY = Registry(sources={'dummy': DummySource}, targets={'dummy.mx': DictionaryMX})


@pytest.fixture
def checked(tmp_path, refinement) -> DepositionDir:
    """A built deposition whose target checks against the test dictionary."""
    dep = init(
        tmp_path / 'dep', target='dummy.mx', source='dummy', files=files(refinement), registry=DICTIONARY_REGISTRY
    )
    edit(dep, title='T')
    build(dep, registry=DICTIONARY_REGISTRY)
    return dep


@pytest.fixture
def schema(tmp_path) -> Path:
    path = tmp_path / 'test.dic'
    path.write_text(DICTIONARY, encoding='utf-8')
    return path


class TestValidateSchema:
    def test_reported(self, checked, schema):
        report = validate(checked, schema=schema, registry=DICTIONARY_REGISTRY)
        (info,) = [f for f in report.findings if f.code == 'deposition.schema']
        assert info.message == f'test dictionary test_dic 1.2, local file {schema}'
        assert (info.severity, info.where) == (Severity.INFO, 'test_dic')
        assert 'deposition.schema (test_dic): test dictionary test_dic 1.2' in report.to_text()

    def test_recorded(self, checked, schema):
        validate(checked, schema=schema, registry=DICTIONARY_REGISTRY)
        record = checked.load_manifest().steps[Step.VALIDATE].resources['test_dic']
        assert (record.version, record.origin, record.sha256) == ('1.2', 'local file', sha256_file(schema))

    def test_downloaded(self, checked, tmp_path, monkeypatch):
        # Without --schema, the dictionary comes from the cache, downloaded the first time
        cache = tmp_path / 'cache'

        def download(url: str, path: Path) -> None:
            path.write_text(DICTIONARY, encoding='utf-8')

        monkeypatch.setattr(workflow, 'fetch', lambda r: fetch(r, cache=cache, download=download))
        report = validate(checked, registry=DICTIONARY_REGISTRY)
        (info,) = [f for f in report.findings if f.code == 'deposition.schema']
        assert f'downloaded from {TEST_DICTIONARY.url}' in info.message and str(cache) in info.message
        assert checked.load_manifest().steps[Step.VALIDATE].resources['test_dic'].origin == TEST_DICTIONARY.url

    def test_stale_cache(self, checked, tmp_path, monkeypatch):
        cache = tmp_path / 'cache'
        cache.mkdir()
        (cache / 'test.dic').write_text(DICTIONARY, encoding='utf-8')
        (cache / 'test.dic.json').write_text('{"fetched": "2020-01-01T00:00:00+00:00"}', encoding='utf-8')

        def offline(url: str, path: Path) -> None:
            raise OSError('no network')

        monkeypatch.setattr(workflow, 'fetch', lambda r: fetch(r, cache=cache, download=offline))
        report = validate(checked, registry=DICTIONARY_REGISTRY)
        assert ('deposition.schema_stale', 'test_dic') in codes(report, Severity.WARNING)

    def test_schema_for_none(self, built, schema):
        # The dummy target's validator needs no schema
        with pytest.raises(ResourceError, match='the validators need 0: none'):
            validate(built, schema=schema, registry=REGISTRY)

    def test_validator_findings(self, checked, schema):
        # The dummy model is an empty data block: nothing to complain about
        report = validate(checked, schema=schema, registry=DICTIONARY_REGISTRY)
        assert not report.failed(strict=True)


class TestDefaultWaivers:
    def test_applied(self, built):
        report = validate(built, registry=REGISTRY)
        assert [w.code for w in report.default_waivers] == ['dummy.expected']


class TestBundle:
    def test_bundles(self, dep):
        edit(dep, title='T', email='me@example.org')
        build(dep, registry=REGISTRY)
        validate(dep, registry=REGISTRY)
        report, package = bundle(dep, registry=REGISTRY)
        assert not report.failed(strict=False)
        assert package is not None
        assert package.path.read_text(encoding='utf-8') == 'me@example.org\nmodel.cif\n'
        assert dep.load_manifest().passed(Step.BUNDLE)

    def test_not_validated(self, built):
        with pytest.raises(StaleDepositionError, match='run validate first'):
            bundle(built, registry=REGISTRY)

    def test_rebuilt_after_validate(self, built):
        validate(built, registry=REGISTRY)
        build(built, registry=REGISTRY)
        with pytest.raises(StaleDepositionError, match='run validate first'):
            bundle(built, registry=REGISTRY)

    def test_missing_for_bundle(self, built):
        # Only mentioned until now; an error for bundle itself
        validate(built, registry=REGISTRY)
        report, package = bundle(built, registry=REGISTRY)
        assert package is None
        assert codes(report, Severity.ERROR) == [('metadata.missing', 'target.email')]
        assert not built.load_manifest().passed(Step.BUNDLE)
