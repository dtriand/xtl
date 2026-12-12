import pytest
import tomlkit

from xtl.deposition.core.deposition import DepositionDir
from xtl.deposition.core.findings import Severity
from xtl.deposition.core.manifest import Step
from xtl.deposition.core.metadata import Hint, MetadataOption, apply_hints, missing, render_table, walk
from xtl.deposition.core.tables import TargetMetadata
from xtl_core.options import Option, Options, OptionsValidationError

# The metadata of an MX target, with datasets by name; the target's fields differ from the concepts on purpose


class Beam(Options):
    beamline: str | None = MetadataOption(
        desc='Beamline', needed_for=Step.BUILD, concept='datasets[{key}].source.beamline'
    )
    wavelength: float | None = MetadataOption(
        desc='Wavelength, in Å', gt=0, needed_for=Step.BUILD, concept='datasets[{key}].source.wavelength'
    )


class Diffraction(Options):
    temperature: float | None = MetadataOption(
        desc='Temperature, in K', needed_for=Step.VALIDATE, concept='datasets[{key}].temperature'
    )
    beam: Beam = Option(default_factory=Beam, desc='The beam')


class Contact(Options):
    email: str | None = MetadataOption(desc='E-mail', needed_for=Step.BUNDLE)


class Metadata(TargetMetadata):
    title: str | None = MetadataOption(desc='Title of the entry', needed_for=Step.BUILD)
    keywords: list[str] | None = MetadataOption(desc='Keywords')
    contact: Contact = Option(default_factory=Contact, desc='Who to contact')
    diffraction: dict[str, Diffraction] = Option(default={}, desc='Per dataset, by name')


class Unkeyed(Options):
    beamline: str | None = MetadataOption(concept='datasets[{key}].source.beamline')


# A native and a SAD peak dataset; the beamline from the image header is only a suggestion
HINTS = {
    'datasets[native].source.beamline': Hint(value='I04', origin='image header', reliable=False),
    'datasets[native].temperature': Hint(value=100, origin='xia2 native'),
    'datasets[peak].temperature': Hint(value=100.0, origin='xia2 peak'),
    'datasets[peak].source.wavelength': Hint(value=0.9792, origin='xia2 peak'),
}


# The datasets in the bundle: a remote one, too, that the hints say nothing about
KEYS = {'datasets': ['native', 'peak', 'remote']}


def metadata(**datasets: Diffraction) -> Metadata:
    return Metadata(diffraction=datasets)


def render(model, hints=None) -> str:
    """The ``[target]`` table as it appears in the TOML."""
    doc = tomlkit.document()
    doc['target'] = render_table(model, hints)
    return tomlkit.dumps(doc)


class TestHint:
    def test_default(self):
        assert Hint(value='I04', origin='xia2').reliable

    def test_any_value(self):
        assert Hint(value=[1, 2], origin='xia2').value == [1, 2]

    def test_empty_origin(self):
        with pytest.raises(OptionsValidationError):
            Hint(value=1, origin='')

    def test_unknown_key(self):
        with pytest.raises(OptionsValidationError):
            Hint.from_dict({'value': 1, 'origin': 'xia2', 'source': 'x'})

    def test_frozen(self):
        hint = Hint(value=1, origin='xia2')
        with pytest.raises(ValueError):
            hint.value = 2  # pyright: ignore[reportAttributeAccessIssue]

    def test_round_trip(self):
        hint = Hint(value=100.0, origin='xia2 native', reliable=False)
        assert Hint.from_dict(hint.to_dict()) == hint


class TestMetadataOption:
    def test_annotations(self):
        extra = Beam.model_fields['beamline'].json_schema_extra
        assert extra == {'needed_for': 'build', 'concept': 'datasets[{key}].source.beamline'}

    def test_default(self):
        assert Beam().beamline is None

    def test_option_kwargs(self):
        with pytest.raises(OptionsValidationError):
            Beam(wavelength=-1.0)

    def test_extra(self):
        class Model(Options):
            x: int | None = MetadataOption(needed_for='bundle', extra={'units': 'K'})

        assert Model.model_fields['x'].json_schema_extra == {'units': 'K', 'needed_for': 'bundle'}

    def test_unknown_step(self):
        with pytest.raises(ValueError):
            MetadataOption(needed_for='deploy')

    def test_unknown_argument(self):
        with pytest.raises(TypeError):
            MetadataOption(greater_than=0)  # pyright: ignore[reportCallIssue]

    def test_not_given(self):
        # Arguments left out are left to Option()'s own defaults
        info = MetadataOption()
        assert (info.description, info.default) == (None, None)


class TestWalk:
    def test_paths(self):
        paths = [f.path for f in walk(metadata(native=Diffraction()))]
        assert paths == [
            'format',
            'title',
            'keywords',
            'contact.email',
            'diffraction.native.temperature',
            'diffraction.native.beam.beamline',
            'diffraction.native.beam.wavelength',
        ]

    def test_annotations(self):
        fields = {f.path: f for f in walk(metadata(peak=Diffraction()))}
        assert fields['diffraction.peak.beam.wavelength'].concept == 'datasets[peak].source.wavelength'
        assert fields['diffraction.peak.beam.wavelength'].needed_for is Step.BUILD
        assert fields['contact.email'].needed_for is Step.BUNDLE
        assert (fields['keywords'].needed_for, fields['keywords'].concept) == (None, None)

    def test_values(self):
        fields = {f.path: f for f in walk(Metadata(title='T', diffraction={'native': Diffraction(temperature=100.0)}))}
        assert (fields['title'].value, fields['diffraction.native.temperature'].value) == ('T', 100.0)

    def test_key_outside_table(self):
        with pytest.raises(ValueError, match='keyed table'):
            list(walk(Unkeyed()))


class TestMetadataField:
    def test_owner_is_the_instance(self):
        # Not a copy: apply_hints() sets values through it
        m = metadata(native=Diffraction())
        f = next(f for f in walk(m) if f.path == 'diffraction.native.beam.beamline')
        assert f.owner is m.diffraction['native'].beam

    def test_step(self):
        f = next(f for f in walk(Metadata()) if f.path == 'title')
        assert f.needed_for is Step.BUILD

    def test_properties(self):
        f = next(f for f in walk(Metadata(title='T')) if f.path == 'title')
        assert (f.value, f.is_empty, f.description) == ('T', False, 'Title of the entry')

    def test_to_dict(self):
        f = next(f for f in walk(metadata(native=Diffraction())) if f.path == 'diffraction.native.temperature')
        assert f.to_dict() == {
            'path': 'diffraction.native.temperature',
            'name': 'temperature',
            'needed_for': 'validate',
            'concept': 'datasets[native].temperature',
        }

    def test_frozen(self):
        f = next(iter(walk(Metadata())))
        with pytest.raises(ValueError):
            f.path = 'x'  # pyright: ignore[reportAttributeAccessIssue]


class TestMissing:
    def test_per_step(self):
        m = metadata(native=Diffraction())
        assert [f.path for f in missing(m, Step.CHECK)] == []
        assert [f.path for f in missing(m, Step.BUILD)] == [
            'title',
            'diffraction.native.beam.beamline',
            'diffraction.native.beam.wavelength',
        ]
        assert [f.path for f in missing(m, 'validate')] == [
            'title',
            'diffraction.native.temperature',
            'diffraction.native.beam.beamline',
            'diffraction.native.beam.wavelength',
        ]
        assert 'contact.email' in [f.path for f in missing(m, Step.BUNDLE)]

    def test_filled(self):
        assert missing(Metadata(title='T'), Step.BUNDLE)[0].path == 'contact.email'

    def test_empty_string(self):
        assert [f.path for f in missing(Metadata(title=''), Step.BUILD)] == ['title']


class TestApplyHints:
    def test_fills(self):
        m, findings = apply_hints(metadata(native=Diffraction(), peak=Diffraction()), HINTS)
        assert m.diffraction['native'].temperature == 100.0
        assert m.diffraction['peak'].beam.wavelength == 0.9792
        assert findings == []

    def test_copy(self):
        original = metadata(native=Diffraction())
        apply_hints(original, HINTS)
        assert original.diffraction['native'].temperature is None

    def test_conflict(self):
        m, findings = apply_hints(metadata(native=Diffraction(temperature=293.0)), HINTS)
        assert m.diffraction['native'].temperature == 100.0
        assert [(f.severity, f.code, f.where) for f in findings] == [
            (Severity.WARNING, 'metadata.conflict', 'diffraction.native.temperature')
        ]
        assert '293.0' in findings[0].message and '100.0' in findings[0].message

    def test_agree_after_validation(self):
        # The hint's 100 is 100.0 once the field validates it
        _, findings = apply_hints(metadata(native=Diffraction(temperature=100.0)), HINTS)
        assert findings == []

    def test_unreliable_never_overrides(self):
        m, findings = apply_hints(metadata(native=Diffraction(beam=Beam(beamline='I03'))), HINTS)
        assert m.diffraction['native'].beam.beamline == 'I03'
        assert findings == []

    def test_unreliable_never_fills(self):
        m, _ = apply_hints(metadata(native=Diffraction()), HINTS)
        assert m.diffraction['native'].beam.beamline is None

    def test_invalid(self):
        hints = {'datasets[native].source.wavelength': Hint(value=-1.0, origin='xia2 native')}
        m, findings = apply_hints(metadata(native=Diffraction(beam=Beam(wavelength=0.9795))), hints)
        assert m.diffraction['native'].beam.wavelength == 0.9795
        assert [(f.code, f.where) for f in findings] == [
            ('metadata.invalid_hint', 'diffraction.native.beam.wavelength')
        ]

    def test_unknown_key(self):
        _, findings = apply_hints(metadata(native=Diffraction(), nativ=Diffraction()), HINTS)
        assert [(f.code, f.where) for f in findings] == [('metadata.unknown_key', 'diffraction.nativ')]

    def test_no_keyed_hints(self):
        # Without hints or keys for a table, its keys can't be checked
        _, findings = apply_hints(metadata(nativ=Diffraction()), {})
        assert findings == []

    def test_keys_without_hints(self):
        # A dataset the source read is known even if it has no hints
        _, findings = apply_hints(metadata(native=Diffraction(), remote=Diffraction()), HINTS, keys=KEYS)
        assert findings == []

    def test_unknown_key_with_keys(self):
        _, findings = apply_hints(metadata(nativ=Diffraction()), {}, keys=KEYS)
        assert [(f.code, f.where) for f in findings] == [('metadata.unknown_key', 'diffraction.nativ')]
        assert 'native, peak, remote' in findings[0].message


class TestRenderTable:
    def test_reliable(self):
        assert 'temperature = 100.0 # Temperature, in K; from xia2 native' in render(Metadata, HINTS)

    def test_unreliable(self):
        text = render(Metadata, HINTS)
        assert '# beamline = "I04"  # Beamline; suggested by image header, to confirm' in text

    def test_placeholder(self):
        text = render(Metadata, HINTS)
        assert '# title = ...  # Title of the entry; needed for build' in text
        assert '# keywords = ...  # Keywords\n' in text

    def test_description(self):
        assert 'format = "1.0.0" # Layout of this table' in render(Metadata)

    def test_keys_from_hints(self):
        data = tomlkit.parse(render(Metadata, HINTS)).unwrap()
        assert list(data['target']['diffraction']) == ['native', 'peak']
        assert data['target']['diffraction']['peak']['beam'] == {'wavelength': 0.9792}

    def test_no_hints(self):
        data = tomlkit.parse(render(Metadata)).unwrap()
        assert data['target'] == {'format': '1.0.0', 'contact': {}, 'diffraction': {}}

    def test_keys(self):
        # A table for every dataset the source read, in the bundle's order, hints or not
        doc = tomlkit.document()
        doc['target'] = render_table(Metadata, HINTS, keys=KEYS)
        data = tomlkit.parse(tomlkit.dumps(doc)).unwrap()
        assert list(data['target']['diffraction']) == ['native', 'peak', 'remote']
        assert '[target.diffraction.remote]' in tomlkit.dumps(doc)

    def test_keys_of_other_collections(self):
        # Keys of a collection no concept of the table is in add nothing
        doc = tomlkit.document()
        doc['target'] = render_table(Metadata, keys={'maps': ['m1']})
        assert tomlkit.parse(tomlkit.dumps(doc)).unwrap()['target']['diffraction'] == {}

    def test_values_before_tables(self):
        # A value written after a sub-table's header would belong to the sub-table
        text = render(Metadata, HINTS)
        assert text.index('# keywords = ...') < text.index('[target.contact]')
        assert text.index('# email = ...') < text.index('[target.diffraction')

    def test_instance(self):
        m = Metadata(title='T', diffraction={'remote': Diffraction(temperature=100.0)})
        data = tomlkit.parse(render(m, HINTS)).unwrap()
        assert data['target']['title'] == 'T'
        assert list(data['target']['diffraction']) == ['remote', 'native', 'peak']
        assert data['target']['diffraction']['remote']['temperature'] == 100.0


class TestRoundTrip:
    def test_edit_and_load(self, tmp_path):
        dep = DepositionDir.create(
            tmp_path / 'dep', target='pdb', source='phenix', inputs={}, target_metadata=render_table(Metadata, HINTS)
        )
        # The user confirms the suggestion and fills in the title
        text = dep.toml_path.read_text(encoding='utf-8')
        text = text.replace('# beamline = "I04"', 'beamline = "I04"').replace('# title = ...', 'title = "T"')
        dep.toml_path.write_text(text, encoding='utf-8')

        m = dep.load_config().target_metadata(Metadata)
        assert m.title == 'T'
        assert m.diffraction['native'].beam.beamline == 'I04'
        assert (m.diffraction['native'].temperature, m.diffraction['peak'].temperature) == (100.0, 100.0)
        assert [f.path for f in missing(m, Step.BUILD)] == [
            'diffraction.native.beam.wavelength',
            'diffraction.peak.beam.beamline',
        ]
        assert apply_hints(m, HINTS)[1] == []

    def test_table_comment(self, tmp_path):
        dep = DepositionDir.create(
            tmp_path / 'dep', target='pdb', source='phenix', inputs={}, target_metadata=render_table(Metadata)
        )
        assert "[target] # The target's metadata" in dep.toml_path.read_text(encoding='utf-8')
