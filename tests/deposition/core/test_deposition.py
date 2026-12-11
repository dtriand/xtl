import json
from typing import Any

import pytest
import tomlkit

from xtl import version as xtl_version
from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.deposition import FORMAT, DepositionDir, StaleDepositionError
from xtl.deposition.core.findings import Finding, Report, Severity
from xtl.deposition.core.manifest import Step
from xtl.deposition.core.tables import SourceOptions, TargetMetadata
from xtl_core.options import OptionsValidationError


class DummySource:
    pass


class Sigma(SourceOptions):
    sigma: str = 'sqrt'


class Title(TargetMetadata):
    _current_version = '1.2.0'

    title: str | None = None


@Title.upgrade_step(to='1.2.0')
def _rename_name(data: dict[str, Any]) -> dict[str, Any]:
    data['title'] = data.pop('name', None)
    return data


class DummyTarget:
    pass


@pytest.fixture
def inputs(tmp_path):
    refinement = tmp_path / 'refinement'
    refinement.mkdir()
    (refinement / 'refine_001.mtz').write_text('MTZ\n', encoding='utf-8')
    return {'reflections': refinement / 'refine_001.mtz'}


@pytest.fixture
def dep(tmp_path, inputs) -> DepositionDir:
    return DepositionDir.create(tmp_path / 'dep', target='dummy', source='dummy', inputs=inputs)


def append(dep: DepositionDir, *tables: str) -> None:
    """Add tables to the end of the deposition's TOML, as a user would."""
    with open(dep.toml_path, 'a', encoding='utf-8') as f:
        f.write(''.join(f'\n{t}' for t in tables))


def build(dep: DepositionDir, passed: bool = True) -> list[Artifact]:
    """What the workflow's build does with a deposition directory, with a dummy target."""
    dep.out_dir.mkdir(exist_ok=True)
    path = dep.out_dir / 'model.cif'
    path.write_text('data_model\n', encoding='utf-8')
    artifacts = [Artifact.from_file(path, 'model')]
    dep.record_build(artifacts, passed=passed, source_cls=DummySource, target_cls=DummyTarget)
    return artifacts


class TestCreate:
    def test_toml(self, dep, inputs):
        data = tomlkit.parse(dep.toml_path.read_text(encoding='utf-8')).unwrap()
        assert data == {
            'deposition': {
                'format': '1.0.0',
                'target': 'dummy',
                'source': 'dummy',
                'inputs': {'reflections': inputs['reflections'].as_posix()},
            },
            'source': {},
            'target': {},
        }

    def test_comments(self, dep):
        assert '# Archive to deposit to' in dep.toml_path.read_text(encoding='utf-8')

    def test_input_inside(self, tmp_path):
        (tmp_path / 'dep').mkdir()
        (tmp_path / 'dep' / 'x.cif').write_text('', encoding='utf-8')
        dep = DepositionDir.create(
            tmp_path / 'dep', target='t', source='s', inputs={'model': tmp_path / 'dep' / 'x.cif'}
        )
        assert dep.inputs() == {'model': tmp_path / 'dep' / 'x.cif'}
        assert 'model = "x.cif"' in dep.toml_path.read_text(encoding='utf-8')

    def test_plugin_tables(self, tmp_path, inputs):
        dep = DepositionDir.create(
            tmp_path / 'with-tables',
            target='dummy',
            source='dummy',
            inputs=inputs,
            source_options=Sigma(),
            target_metadata=Title(title='T'),
        )
        data = tomlkit.parse(dep.toml_path.read_text(encoding='utf-8')).unwrap()
        assert data['source'] == {'format': '1.0.0', 'sigma': 'sqrt'}
        assert data['target'] == {'format': '1.2.0', 'title': 'T'}

    def test_exists(self, dep, inputs):
        with pytest.raises(FileExistsError):
            DepositionDir.create(dep.path, target='dummy', source='dummy', inputs=inputs)

    def test_exist_ok(self, dep, inputs):
        DepositionDir.create(dep.path, target='other', source='dummy', inputs=inputs, exist_ok=True)
        assert dep.load_config().deposition.target == 'other'


class TestDepositionConfig:
    def test_load(self, dep):
        config = dep.load_config()
        assert (config.deposition.format, config.deposition.target, config.deposition.source) == (
            FORMAT.pep440,
            'dummy',
            'dummy',
        )
        assert (config.source, config.target, config.waivers) == ({}, {}, [])

    def test_inputs(self, dep, inputs):
        assert dep.inputs() == inputs

    def test_plugin_tables(self, dep):
        # Replaces the empty tables that create() writes
        text = dep.toml_path.read_text(encoding='utf-8')
        text = text.replace('[source]', '[source]\nsigma = "sqrt"').replace('[target]', '[target]\ntitle = "T"')
        dep.toml_path.write_text(text, encoding='utf-8')
        config = dep.load_config()
        assert (config.source, config.target) == ({'sigma': 'sqrt'}, {'title': 'T'})

    def test_source_options(self, dep):
        assert dep.load_config().source_options(Sigma) == Sigma()

    def test_target_metadata_upgraded(self, dep):
        text = dep.toml_path.read_text(encoding='utf-8')
        text = text.replace('[target]', '[target]\nformat = "1.0.0"\nname = "T"')
        dep.toml_path.write_text(text, encoding='utf-8')
        metadata = dep.load_config().target_metadata(Title)
        assert (metadata.format, metadata.title) == ('1.2.0', 'T')

    def test_waivers(self, dep):
        append(dep, '[[waive]]\ncode = "pdb.ddl.*"\nreason = "notices"\n', '[[waive]]\ncode = "x"\nreason = "y"\n')
        assert [w.code for w in dep.load_config().waivers] == ['pdb.ddl.*', 'x']

    def test_waiver_without_reason(self, dep):
        append(dep, '[[waive]]\ncode = "x"\n')
        with pytest.raises(OptionsValidationError):
            dep.load_config()

    def test_unknown_table(self, dep):
        append(dep, '[taget]\ntitle = "T"\n')
        with pytest.raises(OptionsValidationError):
            dep.load_config()

    def test_unknown_key(self, dep):
        text = dep.toml_path.read_text(encoding='utf-8')
        dep.toml_path.write_text(text.replace('source = "dummy"', 'source = "dummy"\nsoruce = "x"'), encoding='utf-8')
        with pytest.raises(OptionsValidationError):
            dep.load_config()

    def test_no_deposition_table(self, dep):
        dep.toml_path.write_text('[source]\n', encoding='utf-8')
        with pytest.raises(OptionsValidationError):
            dep.load_config()


class TestRecordBuild:
    def test_manifest(self, dep, inputs):
        build(dep)
        manifest = dep.load_manifest()
        assert manifest.passed(Step.BUILD)
        assert manifest.inputs['reflections'].resolve(dep.path) == inputs['reflections']
        assert manifest.toml is not None and manifest.toml.path == 'deposition.toml'
        assert [a.kind for a in manifest.artifacts] == ['model']

    def test_versions(self, dep):
        manifest = dep.record_build([], passed=True, source_cls=DummySource, target_cls=DummyTarget)
        assert manifest.versions['xtl'] == xtl_version.pep440
        assert set(manifest.versions) == {'xtl', 'source:dummy', 'target:dummy'}

    def test_idempotent(self, dep):
        build(dep)
        first = json.loads(dep.manifest_path.read_text(encoding='utf-8'))
        build(dep)
        second = json.loads(dep.manifest_path.read_text(encoding='utf-8'))
        for data in (first, second):
            data['steps']['build'].pop('time')
        assert first == second

    def test_drops_later_steps(self, dep):
        build(dep)
        dep.record_step(Step.VALIDATE, passed=True)
        build(dep)
        assert not dep.load_manifest().passed(Step.VALIDATE)


class TestRecordStep:
    def test_record(self, dep):
        dep.record_step(Step.CHECK, passed=False)
        assert Step.CHECK in dep.load_manifest().steps

    def test_not_build(self, dep):
        with pytest.raises(ValueError, match='record_build'):
            dep.record_step(Step.BUILD, passed=True)


class TestRequireFreshBuild:
    def test_fresh(self, dep):
        build(dep)
        assert dep.require_fresh_build().passed(Step.BUILD)

    def test_not_built(self, dep):
        with pytest.raises(StaleDepositionError, match='nothing built yet'):
            dep.require_fresh_build()

    def test_build_failed(self, dep):
        build(dep, passed=False)
        with pytest.raises(StaleDepositionError, match='last build failed'):
            dep.require_fresh_build()

    def test_input_edited(self, dep, inputs):
        build(dep)
        inputs['reflections'].write_text('another refinement\n', encoding='utf-8')
        with pytest.raises(StaleDepositionError, match="input 'reflections'"):
            dep.require_fresh_build()

    def test_toml_edited(self, dep):
        build(dep)
        append(dep, '[[waive]]\ncode = "x"\nreason = "y"\n')
        with pytest.raises(StaleDepositionError, match='the TOML'):
            dep.require_fresh_build()

    def test_artifact_edited(self, dep):
        build(dep)
        (dep.out_dir / 'model.cif').write_text('edited by hand\n', encoding='utf-8')
        with pytest.raises(StaleDepositionError, match='built file out/model.cif'):
            dep.require_fresh_build()

    def test_rebuild(self, dep, inputs):
        build(dep)
        inputs['reflections'].write_text('another refinement\n', encoding='utf-8')
        build(dep)
        dep.require_fresh_build()

    def test_check_after_build(self, dep):
        build(dep)
        dep.record_step(Step.CHECK, passed=True)
        dep.require_fresh_build()


class TestWriteReport:
    def test_files(self, dep):
        dep.write_report(Report([Finding(Severity.ERROR, 'x.y', 'broken')]))
        assert (dep.path / 'report.txt').read_text(encoding='utf-8').startswith('ERROR   x.y: broken')
        assert json.loads((dep.path / 'report.json').read_text(encoding='utf-8'))['counts']['error'] == 1
