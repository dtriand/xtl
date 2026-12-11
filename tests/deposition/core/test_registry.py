from importlib.metadata import EntryPoint

import pytest

from tests.deposition.plugins import DummyEM, DummyMX, DummySource
from xtl.deposition.core.registry import (
    SOURCES_GROUP,
    TARGETS_GROUP,
    PluginError,
    Registry,
    UnknownPluginError,
    family,
    missing_models,
)

ENTRY_POINTS = f"""\
[{SOURCES_GROUP}]
dummy = tests.deposition.plugins:DummySource
incomplete = tests.deposition.plugins:Incomplete
broken = tests.deposition.no_such_module:Source

[{TARGETS_GROUP}]
dummy.mx = tests.deposition.plugins:DummyMX
dummy.em = tests.deposition.plugins:DummyEM
"""


def install(path, name: str, entry_points: str) -> None:
    """Install a package's metadata, with its entry points, as pip would."""
    info = path / f'{name.replace("-", "_")}-0.1.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n', encoding='utf-8')
    (info / 'entry_points.txt').write_text(entry_points, encoding='utf-8')


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A directory on ``sys.path`` for installed packages."""
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


@pytest.fixture
def registry(site) -> Registry:
    install(site, 'xtl-deposit-dummy', ENTRY_POINTS)
    return Registry.from_entry_points()


class TestFromEntryPoints:
    def test_names(self, registry):
        assert {'dummy', 'incomplete', 'broken'} <= set(registry.source_names)
        assert {'dummy.mx', 'dummy.em'} <= set(registry.target_names)

    def test_source(self, registry):
        assert registry.source('dummy') is DummySource

    def test_target(self, registry):
        assert registry.target('dummy.mx') is DummyMX

    def test_lazy(self, registry):
        # A broken plugin is listed, and fails only when used
        assert 'broken' in registry.source_names
        with pytest.raises(PluginError):
            registry.source('broken')

    def test_registered_twice(self, registry, site):
        install(site, 'xtl-deposit-other', f'[{TARGETS_GROUP}]\ndummy.mx = other.targets:MX\n')
        with pytest.raises(PluginError, match='registered more than once.*other.targets:MX'):
            Registry.from_entry_points().target('dummy.mx')


class TestLookup:
    def test_unknown(self, registry):
        with pytest.raises(UnknownPluginError, match=r"no target 'pdb\.mx'.*dummy\.em, dummy\.mx"):
            registry.target('pdb.mx')

    def test_unknown_none_registered(self):
        with pytest.raises(UnknownPluginError, match='are: none'):
            Registry().source('dummy')

    def test_import_error(self, registry):
        with pytest.raises(PluginError, match=r"source 'broken' \(.*no_such_module:Source\) failed to import") as e:
            registry.source('broken')
        assert isinstance(e.value.__cause__, ModuleNotFoundError)

    def test_error_kept(self, registry):
        with pytest.raises(PluginError) as first:
            registry.source('broken')
        with pytest.raises(PluginError) as second:
            registry.source('broken')
        assert first.value is second.value

    def test_incomplete(self, registry):
        with pytest.raises(PluginError) as e:
            registry.source('incomplete')
        message = str(e.value)
        assert '`provides`' in message and '`Options`' in message
        assert '`discover()`' in message and '`hints()`' in message
        assert '`read()`' not in message

    def test_name_mismatch(self):
        with pytest.raises(PluginError, match="has name 'dummy.mx', not the name it is registered by"):
            Registry(targets={'dummy.xray': DummyMX}).target('dummy.xray')

    def test_invalid_name(self):
        with pytest.raises(PluginError, match='not a valid name'):
            Registry(sources={'Dummy Source': DummySource}).source('Dummy Source')

    def test_not_a_class(self):
        ep = EntryPoint(name='dummy', value='xtl.deposition.core.registry:family', group=SOURCES_GROUP)
        with pytest.raises(PluginError, match='is not a class, but function'):
            Registry(sources={'dummy': ep}).source('dummy')

    def test_source_as_target(self):
        with pytest.raises(PluginError, match='`requires`.*`Metadata`'):
            Registry(targets={'dummy': DummySource}).target('dummy')


class TestLoadAll:
    def test_sources(self, registry):
        loaded, errors = registry.sources()
        assert loaded['dummy'] is DummySource
        assert {'broken', 'incomplete'} <= set(errors)
        assert 'dummy' not in errors

    def test_targets(self, registry):
        loaded, errors = registry.targets()
        assert (loaded['dummy.mx'], loaded['dummy.em']) == (DummyMX, DummyEM)
        assert errors == {}


class TestCompatibility:
    def test_fits(self):
        assert missing_models(DummySource, DummyMX) == frozenset()

    def test_missing(self):
        assert missing_models(DummySource, DummyEM) == {'map'}


class TestFamily:
    def test_method(self):
        assert family('pdb.mx') == 'pdb'

    def test_no_method(self):
        assert family('sasbdb') == 'sasbdb'
