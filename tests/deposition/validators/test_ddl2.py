from pathlib import Path

import pytest

from tests.deposition.validators.dictionary import DICTIONARY, VALID
from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Finding, Severity
from xtl.deposition.core.resources import Resource, cif_dictionary_version, local
from xtl.deposition.validators.ddl2 import DDL2Validator, _linked_tags, _Message

RESOURCE = Resource(
    name='test_dic',
    description='test dictionary',
    url='https://example.org/test.dic',
    filename='test.dic',
    version=cif_dictionary_version,
)


@pytest.fixture
def dictionary(tmp_path) -> Path:
    path = tmp_path / 'test.dic'
    path.write_text(DICTIONARY, encoding='utf-8')
    return path


def validate(tmp_path: Path, dictionary: Path, text: str, name: str = 'model.cif', **options) -> list[Finding]:
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    validator = DDL2Validator(RESOURCE, **options)
    return validator([Artifact.from_file(path, 'model')], {RESOURCE.name: local(RESOURCE, dictionary)})


def found(findings: list[Finding]) -> list[tuple[str, Severity, str | None]]:
    return [(f.code, f.severity, f.where) for f in findings]


class TestValidator:
    def test_valid(self, tmp_path, dictionary):
        # With a category marked for a context, which gemmi notes, and an atom with an inapplicable value
        assert validate(tmp_path, dictionary, VALID, deposition_checks=True) == []

    def test_resources(self):
        assert DDL2Validator(RESOURCE).resources == (RESOURCE,)

    @pytest.mark.parametrize(
        'old, new, code, where',
        [
            ('_sample.temp        295', '_sample.temp        warm', 'ddl2.type', 'model.cif:line 4'),
            ('powder', 'liquid', 'ddl2.enumeration', 'model.cif:line 3'),
            ('_sample.temp        295', '_sample.temp        5000', 'ddl2.range', 'model.cif:line 4'),
            ('_sample.kind        powder\n', '', 'ddl2.mandatory', 'model.cif:_sample.kind'),
        ],
    )
    def test_errors(self, tmp_path, dictionary, old, new, code, where):
        assert found(validate(tmp_path, dictionary, VALID.replace(old, new))) == [(code, Severity.ERROR, where)]

    @pytest.mark.parametrize(
        'old, new, code, where',
        [
            ('2  1', '1  1', 'ddl2.duplicate_key', 'model.cif:_measurement'),
            ('2  1', '2  9', 'ddl2.missing_parent', 'model.cif:_measurement.sample_id'),
        ],
    )
    def test_warnings(self, tmp_path, dictionary, old, new, code, where):
        assert found(validate(tmp_path, dictionary, VALID.replace(old, new))) == [(code, Severity.WARNING, where)]

    def test_type_pattern(self, tmp_path, dictionary):
        # A carriage return in a multi-line value isn't in the text type's pattern; gemmi puts the value first
        path = tmp_path / 'model.cif'
        path.write_bytes(VALID.replace('_sample.instrument  ID22', '_sample.instrument\n;ID22\r\nI04\n;').encode())
        validator = DDL2Validator(RESOURCE)
        findings = validator([Artifact.from_file(path, 'model')], {RESOURCE.name: local(RESOURCE, dictionary)})
        (finding,) = findings
        assert (finding.code, finding.severity) == ('ddl2.type', Severity.ERROR)
        assert finding.message.startswith("a value does not match the text type: 'ID22")

    def test_enumeration_without_the_list(self, tmp_path, dictionary):
        # gemmi lists every allowed value, which can run to hundreds of lines
        findings = validate(tmp_path, dictionary, VALID.replace('powder', 'liquid'))
        (finding,) = [f for f in findings if f.code == 'ddl2.enumeration']
        assert finding.message == 'liquid is not one of the allowed values (2 allowed) (block test, line 3)'

    def test_unknown_tags_by_category(self, tmp_path, dictionary):
        findings = validate(tmp_path, dictionary, VALID + '_extra.thing 1\n_extra.other 2\n')
        (finding,) = [f for f in findings if f.code == 'ddl2.unknown_tag']
        assert (finding.severity, finding.where) == (Severity.ERROR, 'model.cif:_extra')
        assert finding.message.startswith('_extra: thing, other: not defined by the dictionary')

    def test_extra_category(self, tmp_path, dictionary):
        # A category the target writes on request is a warning
        findings = validate(tmp_path, dictionary, VALID + '_extra.thing 1\n', extra_categories=['extra'])
        assert found(findings) == [('ddl2.unknown_tag', Severity.WARNING, 'model.cif:_extra')]

    def test_unreadable(self, tmp_path, dictionary):
        findings = validate(tmp_path, dictionary, 'data_x\n_a.b\n')
        assert [(f.code, f.severity) for f in findings] == [('ddl2.unreadable', Severity.ERROR)]

    def test_only_cif(self, tmp_path, dictionary):
        assert validate(tmp_path, dictionary, 'not CIF', name='bundle.zip') == []


class TestDepositionChecks:
    @pytest.mark.parametrize(
        'old, new, code',
        [
            ('ID22', 'ID31', 'ddl2.deposition_vocabulary'),
            ('_sample.size        0.5', '_sample.size        50', 'ddl2.deposition_range'),
        ],
    )
    def test_warnings(self, tmp_path, dictionary, old, new, code):
        findings = validate(tmp_path, dictionary, VALID.replace(old, new), deposition_checks=True)
        assert [(f.code, f.severity) for f in findings] == [(code, Severity.WARNING)]

    def test_off(self, tmp_path, dictionary):
        assert found(validate(tmp_path, dictionary, VALID.replace('ID22', 'ID31'))) == []

    def test_dictionary_errors_once(self, tmp_path, dictionary):
        # Found by both passes, reported once, as the dictionary's
        findings = validate(tmp_path, dictionary, VALID.replace('powder', 'liquid'), deposition_checks=True)
        assert [f.code for f in findings] == ['ddl2.enumeration']


class TestLinkedGroups:
    # As the atoms of a ligand, a row with an inapplicable value (.) has no parent to look for; gemmi counts it anyway
    def test_inapplicable_only(self, tmp_path, dictionary):
        assert validate(tmp_path, dictionary, VALID + 'a3 1 .\n') == []

    def test_left_after_inapplicable(self, tmp_path, dictionary):
        (finding,) = validate(tmp_path, dictionary, VALID + 'a3 1 7\n')
        assert (finding.code, finding.severity, finding.where) == (
            'ddl2.missing_parent',
            Severity.WARNING,
            'model.cif:_atom',
        )
        assert finding.message == (
            '1 missing parent(s) in item-linked-group atom 1: child:  _atom.sample_id+seq parent: _sample.id+seq '
            "1st miss: 1+7 (and 1 child row(s) with an inapplicable value '.', which need none) (block test)"
        )

    def test_none_inapplicable(self, tmp_path, dictionary):
        # The message as gemmi gives it
        (finding,) = validate(tmp_path, dictionary, VALID.replace('a2 1 .', 'a2 1 7'))
        assert finding.message.startswith('1 missing parent(s) in item-linked-group atom 1: child:')
        assert finding.message.endswith('1st miss: 1+7 (block test)')

    def test_unknown_counts(self, tmp_path, dictionary):
        # An unknown value (?) isn't an inapplicable one: its parent is missing
        (finding,) = validate(tmp_path, dictionary, VALID + 'a3 1 ?\n')
        assert finding.message.startswith('1 missing parent(s) in item-linked-group atom 1:')
        assert '1st miss: 1+?' in finding.message

    def test_null_throughout(self, tmp_path, dictionary):
        # gemmi skips it already
        assert validate(tmp_path, dictionary, VALID + 'a3 . ?\n') == []

    def test_linked_tags(self):
        assert _linked_tags('_atom_site.label_comp_id+label_seq_id') == [
            '_atom_site.label_comp_id',
            '_atom_site.label_seq_id',
        ]


class TestMessage:
    # Messages as gemmi 0.7.5 gives them for pdb.mx files
    def test_prefix(self):
        m = _Message.parse(
            'C:\\out\\model.cif:104 [xxxx] _diffrn_source.type: ID31 is not one of the allowed values:\n\tA\n\tB'
        )
        assert (m.block, m.line, m.text, m.detail) == (
            'xxxx',
            104,
            '_diffrn_source.type: ID31 is not one of the allowed values:',
            ('A', 'B'),
        )

    def test_no_line(self):
        m = _Message.parse('model.cif:-1 [xxxx] expected number, got: abc')
        assert (m.line, m.text) == (None, 'expected number, got: abc')

    def test_no_file(self):
        assert _Message.parse('[rxxxx_h1sf] category refln has 1 duplicated key:\n  index_h=1').block == 'rxxxx_h1sf'

    def test_unparsed(self):
        assert _Message.parse('something else').text == 'something else'
