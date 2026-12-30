from pathlib import Path
from typing import Annotated, Any, Optional

import pytest
import tomlkit

from tests.tui.forms.helpers import TEXT, Outer
from xtl.config.settings import XTLSettings
from xtl.tui.forms.document import (
    NOT_SET,
    EditError,
    Field,
    FieldKind,
    OptionsDocument,
    Section,
    _format_type,
    plain_text,
    to_text,
)
from xtl_core.options import Option, Options


@pytest.fixture
def document() -> OptionsDocument:
    return OptionsDocument(Outer, TEXT)


class TestFields:
    @pytest.mark.parametrize(
        'name, kind, type_name, type_note, default, choices',
        [
            ('count', FieldKind.TEXT, 'int', '> 1, < 10', 3, []),
            ('name', FieldKind.TEXT, 'str', '', 'None', []),
            ('unit', FieldKind.CHOICE, 'str', '', 'C', ['C', 'K']),
            ('is_on', FieldKind.CHOICE, 'bool', '', False, [True, False]),
            ('mode', FieldKind.CHOICE, "Literal['a', 'b']", '', 'a', ['a', 'b']),
            ('path', FieldKind.TEXT, 'Path | None', '', None, []),
            ('tags', FieldKind.LIST, 'list[str]', 'separated by commas', [], []),
            ('sizes', FieldKind.LIST, 'list[int]', 'separated by commas', [1, 2], []),
            ('table', FieldKind.OTHER, 'dict[str, Any]', 'can only be changed in a text editor', {}, []),
            ('inner.color', FieldKind.CHOICE, 'Color | None', '', None, ['red', 'blue']),
        ],
    )
    def test_field(self, document, name, kind, type_name, type_note, default, choices):
        field = document.find(name)
        assert (field.kind, field.default, field.choices) == (kind, default, choices)
        assert (field.type_name, field.type_note) == (type_name, type_note)

    @pytest.mark.parametrize(
        'annotation, text',
        [
            (Optional[dict[str, list[Path]]], 'dict[str, list[Path]] | None'),
            (tuple[int, ...], 'tuple[int, ...]'),
            (Annotated[int, 'positive'], 'int'),
            (list, 'list'),
            (Any, 'Any'),
        ],
    )
    def test_format_type(self, annotation, text):
        assert _format_type(annotation) == text

    def test_section(self, document):
        section = document.find('inner')
        assert isinstance(section, Section) and [child.key for child in section.children] == ['ratio', 'color']
        assert section.description == 'From its docstring, with xtl.jobs'
        assert section.children[0].description == 'A ratio'

    def test_settings(self):
        """
        Everything in ``xtl.toml`` can be edited, except for the version.
        """
        document = OptionsDocument(XTLSettings, '')
        nodes = list(document.root.walk())
        assert all(node.description for node in nodes)
        assert not any(mark in node.description for node in nodes for mark in ('`', ':mod:', ':ext:'))
        fields = [node for node in nodes if isinstance(node, Field)]
        assert len(fields) > 40 and all(field.kind is not FieldKind.OTHER for field in fields)
        assert 'version' not in {field.name for field in fields}
        # Each default can be written, and is then the same setting
        for field in fields:
            document.set(field, field.default)
        assert document.check() == []
        assert XTLSettings.from_toml(document.text) == XTLSettings()

    @pytest.mark.parametrize(
        'name, text, value',
        [
            ('count', ' 5 ', 5),
            ('count', 'five', 'five'),
            ('count', '', NOT_SET),
            ('name', '', ''),
            ('path', '/a b', '/a b'),
            ('path', '', None),
            ('path', 'null', None),
            ('path', 'None', None),
            ('name', 'null', 'null'),
            ('tags', 'a, b,', ['a', 'b']),
            ('tags', '["a, b", "c"]', ['a, b', 'c']),
            ('tags', '', []),
            ('sizes', '1, x', [1, 'x']),
            ('inner.ratio', '1', 1.0),
        ],
    )
    def test_parse(self, document, name, text, value):
        field = document.find(name)
        assert field.parse(text) == value and type(field.parse(text)) is type(value)
        assert field.parse(to_text(value)) == value

    def test_parse_fails(self, document):
        with pytest.raises(EditError, match='Not a valid list'):
            document.find('tags').parse('["a"')


class TestSet:
    def test_keeps_comments(self, document):
        document.set(document.find('count'), 5)
        document.set(document.find('inner.ratio'), 1.0)
        assert document.text == TEXT.replace('count = 4', 'count = 5').replace('0.25', '1.0')

    def test_new(self, document):
        document.set(document.find('unit'), 'K')
        document.set(document.find('inner.color'), 'red')
        lines = document.text.splitlines()
        assert lines.index('unit = "K" # A unit') < lines.index('[inner]') < lines.index('color = "red" # A color')

    def test_new_section(self):
        document = OptionsDocument(Outer, '')
        document.set(document.find('inner.ratio'), 0.1)
        assert tomlkit.parse(document.text).unwrap() == {'inner': {'ratio': 0.1}}
        assert '[inner]' in document.text

    @pytest.mark.parametrize(
        'text',
        [
            'inner = {ratio = 0.25}\n',
            'inner.ratio = 0.25\n',
            '[inner]\nratio = 0.25',
            '[inner]\nratio = 0.25\n[table]\na = 1\n',
        ],
        ids=['inline', 'dotted', 'no-line-end', 'before-table'],
    )
    def test_ways_to_write_a_section(self, text):
        document = OptionsDocument(Outer, text)
        for name, value in (('inner.ratio', 1.0), ('inner.color', 'red'), ('count', 5)):
            document.set(document.find(name), value)
            assert tomlkit.parse(document.text).unwrap() == document._state.data
        assert document._state.data['inner'] == {'ratio': 1.0, 'color': 'red'}

    def test_split_section(self):
        # `[cli.format]` alone, and its parent only later
        text = '[cli.format]\nrich = false\n[units]\ntemperature = "K"\n[cli.autoproc]\ncollect_logs = true\n'
        document = OptionsDocument(XTLSettings, text)
        document.set(document.find('cli.format.rich'), True)
        document.set(document.find('cli.autoproc.collect_logs'), False)
        assert document.text == text.replace('false', '1').replace('true', 'false').replace('1', 'true')

    def test_same_value(self, document):
        document.set(document.find('count'), 4)
        document.unset(document.find('unit'))
        assert document.text == TEXT and not document.has_changes

    def test_unset(self, document):
        document.unset(document.find('count'))
        assert document.text == TEXT.replace('count = 4  # four\n', '')
        document.set(document.find('inner.ratio'), NOT_SET)
        assert document.value(document.find('inner.ratio')) is NOT_SET

    def test_none(self):
        class Model(Options):
            text: Optional[str] = Option(default=None)
            other: Optional[int] = Option(default=1)
            required: Optional[int]
            count: int = Option(default=1)

        lines = 'text = "a"\nother = 2\nrequired = 2\ncount = 2\n'
        document = OptionsDocument(Model, lines)
        text = document.find('text')
        assert isinstance(text, Field) and text.parse('') == '' and text.parse('null') is None
        document.set(text, None)
        assert document.text == lines.replace('text = "a"\n', '')
        # Without a value, these would be 1 or missing
        for name in ('other', 'required'):
            with pytest.raises(EditError, match='TOML has no None'):
                document.set(document.find(name), None)
        with pytest.raises(EditError, match="count can't be None"):
            document.set(document.find('count'), None)

    def test_undone_change_leaves_no_trace(self):
        text = '# Mine\ncount = 4  # four\n'
        document = OptionsDocument(Outer, text)
        count, ratio, unit = map(document.find, ('count', 'inner.ratio', 'unit'))
        for field, value in ((count, NOT_SET), (ratio, 0.1), (unit, 'K')):
            document.set(field, value)
        document.set(count, 4)
        document.unset(ratio)
        assert document.text == f'{text}unit = "K" # A unit\n'
        document.unset(unit)
        assert document.text == text and not document.has_changes

    def test_not_a_section(self):
        document = OptionsDocument(Outer, 'inner = 5\n')
        with pytest.raises(EditError, match='inner should be a section'):
            document.set(document.find('inner.ratio'), 1.0)
        assert document.text == 'inner = 5\n'
        (problem,) = document.check()
        assert problem.node is document.find('inner')
        document.unset(document.find('inner'))
        assert document.check() == []

    def test_only_if_nothing_else_changes(self, document, monkeypatch):
        monkeypatch.setattr('xtl.tui.forms.toml.toml_item', lambda value, comment=None: tomlkit.item(99))
        with pytest.raises(EditError, match='because of how the file is written'):
            document.set(document.find('count'), 5)
        assert document.text == TEXT and document.value(document.find('count')) == 4

    def test_line_endings(self):
        document = OptionsDocument(Outer, TEXT.replace('\n', '\r\n'))
        assert not document.has_changes
        document.set(document.find('unit'), 'K')
        document.set(document.find('inner.color'), 'red')
        assert document.text.count('\r\n') == document.text.count('\n') == TEXT.count('\n') + 2

    def test_changes(self, document):
        count, inner = document.find('count'), document.find('inner')
        document.set(count, 5)
        assert document.has_changes and document.is_changed(count) and not document.is_changed(inner)
        document.mark_saved()
        assert not document.has_changes and not document.is_changed(count)


class TestReset:
    def test_field(self, document):
        document.reset(document.find('count'))
        document.reset(document.find('is_on'))
        assert 'count = 3  # four' in document.text and 'is_on = false # A switch' in document.text

    def test_none(self):
        document = OptionsDocument(Outer, 'path = "/a"\n')
        document.reset(document.find('path'))
        assert document.text == ''

    def test_section(self, document):
        document.set(document.find('inner.color'), 'red')
        document.reset(document.find('inner'))
        assert document.text == TEXT.replace('0.25', '0.5')
        document.undo()
        assert document.value(document.find('inner')) == {'ratio': 0.25, 'color': 'red'}

    def test_no_default(self):
        class Model(Options):
            count: int

        document = OptionsDocument(Model, 'count = 1\n')
        with pytest.raises(EditError, match='count has no default'):
            document.reset(document.find('count'))

    @pytest.mark.parametrize('name', ['units', 'automate', 'jobs', 'dependencies', 'cli'])
    def test_settings(self, name):
        document = OptionsDocument(XTLSettings, '')
        section = document.find(name)
        document.reset(section)
        assert document.value(section) is not NOT_SET and document.check() == []
        assert XTLSettings.from_toml(document.text) == XTLSettings()
        document.unset(section)
        assert document.text == ''


class TestRemoveSection:
    def test_comments_above(self):
        """
        Those above it are about it, and those above the next section are about that.
        """
        text = '# Mine\ncount = 4\n\n# Above\n# inner\n[inner]  # here\nratio = 0.1\n\n# Above table\n[table]\na = 1\n'
        document = OptionsDocument(Outer, text)
        document.unset(document.find('inner'))
        assert document.text == '# Mine\ncount = 4\n\n# Above table\n[table]\na = 1\n'
        document.undo()
        document.unset(document.find('table'))
        assert document.text == text.partition('\n# Above table')[0]
        document.set(document.find('inner.ratio'), 0.2)
        assert '# Above\n# inner\n[inner]  # here\nratio = 0.2\n' in document.text

    def test_lines_that_look_like_headers(self):
        text = 'name = """\n# Not a comment\n[inner]\n"""\nsizes = [\n# One\n1]\n\n# Above\n[inner]\nratio = 0.1\n'
        document = OptionsDocument(Outer, text)
        document.set(document.find('inner.ratio'), 0.2)
        assert document.text == text.replace('0.1', '0.2')

    def test_changes_in_it(self, document):
        ratio, inner = document.find('inner.ratio'), document.find('inner')
        document.set(ratio, 0.1)
        document.unset(inner)
        assert '[inner]' not in document.text and 'Half' not in document.text
        # The same as in the first text, but it is gone from there
        document.set(ratio, 0.25)
        assert document.value(inner) == {'ratio': 0.25}
        document.unset(ratio)
        assert document.value(ratio) is NOT_SET

    def test_new_section(self, document):
        document = OptionsDocument(Outer, 'count = 4\n')
        document.set(document.find('inner.ratio'), 0.1)
        document.unset(document.find('inner'))
        assert document.text == 'count = 4\n' and not document.has_changes


class TestUndo:
    def test_undo(self, document):
        count, inner = document.find('count'), document.find('inner')
        assert document.undo() is None and document.redo() is None
        document.set(count, 5)
        document.unset(inner)
        texts = document.text, TEXT.replace('count = 4', 'count = 5')
        assert document.undo() is inner and document.text == texts[1]
        assert document.undo() is count and document.text == TEXT and not document.has_changes
        assert not document.can_undo and document.can_redo
        assert document.redo() is count and document.redo() is inner and document.text == texts[0]
        assert document.can_undo and not document.can_redo

    def test_new_change_clears_the_undone(self, document):
        count = document.find('count')
        document.set(count, 5)
        document.undo()
        document.set(count, 6)
        assert not document.can_redo
        document.undo()
        assert document.text == TEXT

    def test_same_value_is_no_step(self, document):
        document.set(document.find('count'), 4)
        document.unset(document.find('unit'))
        assert not document.can_undo

    def test_after_saving(self, document):
        count, unit = document.find('count'), document.find('unit')
        document.set(count, 5)
        document.mark_saved()
        document.undo()
        assert document.text == TEXT and document.has_changes and document.is_changed(count)
        # Changes go on from there
        document.set(unit, 'K')
        assert document.value(count) == 4 and document.value(unit) == 'K'
        document.undo()
        document.set(count, 5)
        assert not document.has_changes


class TestCheck:
    def test_valid(self, document):
        assert document.check() == []

    def test_all_at_once(self, document):
        """
        Also those that pydantic only gets to once the others are fixed, in the order of the fields.
        """
        for name, value in (
            ('inner.ratio', 'x'),
            ('unit', 'X'),
            ('count', 99),
            ('sizes', [1, 'x']),
            ('inner.color', 'pink'),
        ):
            document.set(document.find(name), value)
        problems = document.check()
        assert [problem.node.name for problem in problems] == ['count', 'unit', 'sizes', 'inner.ratio', 'inner.color']
        assert problems[1].message.startswith('Value is not in choices')

    def test_whole_document(self, document):
        document.set(document.find('path'), '/a')
        (problem,) = document.check()
        assert problem.node is document.root and problem.message == 'Not both'

    def test_invalid_toml(self):
        with pytest.raises(ValueError):
            OptionsDocument(Outer, '[inner')


@pytest.mark.parametrize(
    'text, plain',
    [
        ('Settings for :ext:`atsas`', 'Settings for ATSAS'),
        (':mod:`xtl.jobs` and\n  :class:`~a.b.C`', 'xtl.jobs and C'),
        ('**Not** with ``path``, *e.g.* `x`', 'Not with path, e.g. x'),
        ('For *.py and *.toml', 'For *.py and *.toml'),
    ],
)
def test_plain_text(text, plain):
    assert plain_text(text) == plain
