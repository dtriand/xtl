import json
import sys
import types
from importlib.metadata import version

import pytest

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.manifest import (
    MANIFEST_FORMAT,
    ArtifactRecord,
    FileRecord,
    Manifest,
    Step,
    StepRecord,
    plugin_version,
    portable_path,
)
from xtl_core.options import OptionsValidationError


@pytest.fixture
def root(tmp_path):
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'model.cif').write_text('data_model\n', encoding='utf-8')
    (tmp_path / 'deposition.toml').write_text('[deposition]\n', encoding='utf-8')
    return tmp_path


@pytest.fixture
def outside(tmp_path_factory):
    path = tmp_path_factory.mktemp('refinement') / 'refine_001.mtz'
    path.write_text('MTZ\n', encoding='utf-8')
    return path


@pytest.fixture
def manifest(root, outside) -> Manifest:
    return Manifest(
        versions={'xtl': '1.0', 'source:dummy': None},
        inputs={'reflections': FileRecord.from_file(outside, root)},
        toml=FileRecord.from_file(root / 'deposition.toml', root),
        artifacts=[ArtifactRecord.from_artifact(Artifact.from_file(root / 'out' / 'model.cif', 'model'), root)],
    )


class TestPortablePath:
    def test_inside(self, root):
        assert portable_path(root / 'out' / 'model.cif', root) == 'out/model.cif'

    def test_outside(self, root, outside):
        assert portable_path(outside, root) == outside.absolute().as_posix()

    def test_relative_input(self, root, monkeypatch):
        monkeypatch.chdir(root)
        assert portable_path('out/model.cif', root) == 'out/model.cif'


class TestPluginVersion:
    def test_xtl(self):
        assert plugin_version(Manifest) == version('xtl')

    def test_dunder_version(self, monkeypatch):
        monkeypatch.setitem(sys.modules, 'plugin_pkg', types.SimpleNamespace(__version__='3.1'))

        class Local:
            pass

        Local.__module__ = 'plugin_pkg.source'
        assert plugin_version(Local) == '3.1'

    def test_unknown(self):
        class Local:
            pass

        Local.__module__ = 'not_a_package.module'
        assert plugin_version(Local) is None


class TestFileRecord:
    def test_relative(self, root):
        record = FileRecord.from_file(root / 'deposition.toml', root)
        assert record.path == 'deposition.toml'
        assert record.resolve(root) == root / 'deposition.toml'

    def test_absolute(self, root, outside):
        assert FileRecord.from_file(outside, root).resolve(root) == outside.absolute()

    def test_unchanged(self, root, outside):
        record = FileRecord.from_file(outside, root)
        assert record.is_unchanged(root)
        outside.write_text('changed\n', encoding='utf-8')
        assert not record.is_unchanged(root)

    def test_deleted(self, root, outside):
        record = FileRecord.from_file(outside, root)
        outside.unlink()
        assert not record.is_unchanged(root)

    def test_unknown_key(self):
        with pytest.raises(OptionsValidationError):
            FileRecord.from_dict({'path': 'x', 'sha256': 'y', 'size': 1})


class TestArtifactRecord:
    def test_from_artifact(self, root):
        artifact = Artifact.from_file(root / 'out' / 'model.cif', 'model')
        record = ArtifactRecord.from_artifact(artifact, root)
        assert (record.path, record.kind, record.sha256) == ('out/model.cif', 'model', artifact.sha256)

    def test_keeps_built_checksum(self, root):
        # The record has the checksum the file was built with, not the file's current one
        artifact = Artifact.from_file(root / 'out' / 'model.cif', 'model')
        (root / 'out' / 'model.cif').write_text('edited\n', encoding='utf-8')
        assert ArtifactRecord.from_artifact(artifact, root).sha256 == artifact.sha256

    def test_round_trip(self, root):
        artifact = Artifact.from_file(root / 'out' / 'model.cif', 'model')
        assert ArtifactRecord.from_artifact(artifact, root).to_artifact(root) == artifact


class TestManifestRecord:
    def test_record(self):
        m = Manifest()
        m.record(Step.BUILD, True)
        assert m.passed(Step.BUILD)
        assert not m.passed(Step.VALIDATE)

    def test_failed(self):
        m = Manifest()
        m.record(Step.BUILD, False)
        assert not m.passed(Step.BUILD)

    def test_drops_later_steps(self):
        m = Manifest()
        for step in Step:
            m.record(step, True)
        m.record(Step.BUILD, True)
        assert list(m.steps) == [Step.CHECK, Step.BUILD]

    def test_check_keeps_later_steps(self):
        m = Manifest()
        for step in Step:
            m.record(step, True)
        m.record(Step.CHECK, False)
        assert set(m.steps) == set(Step)

    def test_time(self):
        m = Manifest()
        m.record(Step.CHECK, True)
        assert m.steps[Step.CHECK].time.endswith('+00:00')


class TestManifestBuilt:
    def test_artifacts(self, manifest, root):
        assert manifest.built(root) == [Artifact.from_file(root / 'out' / 'model.cif', 'model')]


class TestManifestStale:
    def test_fresh(self, manifest, root):
        assert manifest.stale(root) == []

    def test_empty(self, root):
        assert Manifest().stale(root) == []

    def test_input(self, manifest, root, outside):
        outside.write_text('changed\n', encoding='utf-8')
        assert manifest.stale(root) == [f"input 'reflections' ({outside.absolute().as_posix()})"]

    def test_toml(self, manifest, root):
        (root / 'deposition.toml').write_text('[deposition]\n# edited\n', encoding='utf-8')
        assert manifest.stale(root) == ['the TOML (deposition.toml)']

    def test_artifact(self, manifest, root):
        (root / 'out' / 'model.cif').unlink()
        assert manifest.stale(root) == ['built file out/model.cif']


class TestManifestSaveLoad:
    def test_round_trip(self, manifest, root):
        manifest.record(Step.BUILD, True)
        manifest.save(root / 'manifest.json')
        assert Manifest.load(root / 'manifest.json') == manifest

    def test_json(self, manifest, root, outside):
        manifest.record(Step.CHECK, True)
        manifest.save(root / 'manifest.json')
        data = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        assert data['format'] == MANIFEST_FORMAT.pep440
        assert data['steps']['check']['passed'] is True
        assert data['versions'] == {'xtl': '1.0', 'source:dummy': None}
        assert data['toml']['path'] == 'deposition.toml'
        assert data['inputs']['reflections']['path'] == outside.absolute().as_posix()
        assert data['artifacts'][0] == {
            'path': 'out/model.cif',
            'sha256': manifest.artifacts[0].sha256,
            'kind': 'model',
        }

    def test_overwrites(self, manifest, root):
        manifest.save(root / 'manifest.json')
        Manifest().save(root / 'manifest.json')
        assert Manifest.load(root / 'manifest.json') == Manifest()

    def test_moved_directory(self, manifest, root, tmp_path_factory):
        # Paths inside the deposition are relative, so the directory can move
        manifest.save(root / 'manifest.json')
        moved = tmp_path_factory.mktemp('moved')
        (moved / 'out').mkdir()
        for name in ('deposition.toml', 'out/model.cif'):
            (moved / name).write_bytes((root / name).read_bytes())
        assert Manifest.load(root / 'manifest.json').stale(moved) == []

    def test_missing(self, root):
        assert Manifest.load(root / 'none.json') == Manifest()

    def test_invalid(self, root):
        (root / 'manifest.json').write_text('{"steps": {"build": {"passed": "maybe"}}}', encoding='utf-8')
        with pytest.raises(OptionsValidationError):
            Manifest.load(root / 'manifest.json')

    def test_unknown_step(self, root):
        (root / 'manifest.json').write_text('{"steps": {"deploy": {"passed": true, "time": "t"}}}', encoding='utf-8')
        with pytest.raises(OptionsValidationError):
            Manifest.load(root / 'manifest.json')

    def test_step_record(self, root):
        (root / 'manifest.json').write_text('{"steps": {"bundle": {"passed": false, "time": "t"}}}', encoding='utf-8')
        assert Manifest.load(root / 'manifest.json').steps == {Step.BUNDLE: StepRecord(passed=False, time='t')}
