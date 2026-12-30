"""
Lists of tables and dictionaries, whose items can be added and removed.
"""

from typing import Any, Optional

import pytest
import tomlkit

from tests.tui.forms.helpers import LISTS, Lists, Tool
from xtl.tui.forms.document import NOT_SET, Collection, EditError, Field, FieldKind, OptionsDocument, Section
from xtl.tui.forms.search import find_matches
from xtl.tui.forms.toml import align, is_same
from xtl_core.options import Option, Options


@pytest.fixture
def document() -> OptionsDocument:
    return OptionsDocument(Lists, LISTS)


def names(document: OptionsDocument, name: str) -> list[str]:
    return [child.name for child in document.find(name).children]


class TestNodes:
    def test_items(self, document):
        tools, numbers = document.find('tools'), document.find('numbers')
        assert isinstance(tools, Collection) and tools.is_list and tools.type_name == 'list[Tool]'
        assert [child.key for child in tools.children] == ['[0]', '[1]']
        assert tools.children[0].description == 'A tool'
        assert names(document, 'tools[1]') == ['tools[1].name', 'tools[1].size', 'tools[1].args']
        assert not numbers.is_list and names(document, 'numbers') == ['numbers.one']
        one = document.find('numbers.one')
        assert isinstance(one, Field) and (one.type_name, one.type_note, one.default) == ('int', '> 0', NOT_SET)
        assert names(document, 'named') == names(document, 'nested') == []

    def test_default(self, document):
        """
        The default items are there, although they aren't in the text.
        """
        name = document.find('given[1].name')
        assert document.value(name) is NOT_SET and document.current(name) == 'y'
        assert not document.is_changed(name)

    @pytest.mark.parametrize(
        'annotation, is_collection',
        [
            (list[Tool], True),
            (Optional[list[Tool]], True),
            (dict[str, Tool], True),
            (dict[str, list[int]], True),
            (dict[str, list[Tool]], True),
            (list[dict[str, int]], True),
            (list[int], False),
            (list[list[Tool]], False),
            (dict[str, Any], False),
            (dict[int, str], False),
            (dict[str, dict], False),
            (dict, False),
        ],
    )
    def test_types(self, annotation, is_collection):
        model = type('Model', (Options,), {'__annotations__': {'x': annotation}, '__module__': __name__})
        assert isinstance(OptionsDocument(model, '').find('x'), Collection) is is_collection

    def test_a_model_that_contains_itself(self):
        class Tree(Options):
            name: str = Option(default='')
            # Quoted as a whole, since Python 3.10 doesn't resolve `list['Tree']`
            children: 'list[Tree]' = Option(default_factory=list)

        document = OptionsDocument(Tree, '[[children]]\n[[children.children]]\nname = "a"\n')
        document.add(document.find('children[0].children[0].children'))
        assert document.value(document.find('children[0].children[0].children')) == [{}]

    def test_search(self, document):
        assert [match.node.name for match in find_matches(document, 'tools[1].n')] == ['tools[1].name']
        assert find_matches(document, 'tools1na')[0].node.name == 'tools[1].name'


class TestAdd:
    def test_list(self, document):
        item = document.add(document.find('tools'))
        assert item is document.find('tools[2]') and document.value(item) == {}
        document.set(document.find('tools[2].name'), 'c')
        # The comment of the next table stays there, and there are none for the new values
        assert document.text == LISTS.replace('size = 2\n', 'size = 2\n\n[[tools]]\nname = "c"\n')
        document.unset(item)
        assert document.text == LISTS and not document.has_changes

    def test_dictionary(self, document):
        one = document.add(document.find('numbers'), ' two.a ')
        assert one.path == ('numbers', 'two.a') and document.value(one) == ''
        document.set(one, 2)
        assert document.text == f'{LISTS}"two.a" = 2\n'

        item = document.add(document.find('named'), 'k')
        assert isinstance(item, Section) and document.text.endswith('\n\n[named.k]\n')
        document.set(document.find('named.k.name'), 'x')
        assert document.check() == []

    @pytest.mark.parametrize('key, message', [('one', 'numbers already has one'), (' ', 'needs a name')])
    def test_not_possible(self, document, key, message):
        with pytest.raises(EditError, match=message):
            document.add(document.find('numbers'), key)
        assert document.text == LISTS and not document.can_undo

    def test_nested(self, document):
        inner = document.add(document.find('nested'), 'a')
        switch = document.add(inner, 'b')
        assert switch.kind is FieldKind.CHOICE and document.value(document.find('nested')) == {'a': {'b': True}}
        assert document.check() == []

    def test_first_one(self):
        for text in ('', 'count = 1\n', 'tools = []\n', 'count = 1\ntools = []\n\n[numbers]\none = 1\n'):
            document = OptionsDocument(Lists, text)
            document.add(document.find('tools'))
            document.set(document.find('tools[0].name'), 'a')
            assert '[[tools]]\nname = "a"\n' in document.text and document.check() == []
            before = document.text.partition('[[tools]]')[0]
            assert before == '' or before.endswith('\n\n')

    @pytest.mark.parametrize(
        'text',
        ['tools = [\n  {name = "a"}, # A\n  {name = "b"},\n]\n', 'tools = [{name = "a"}, {name = "b"}]\n'],
        ids=['lines', 'line'],
    )
    def test_inline(self, text):
        document = OptionsDocument(Lists, text)
        document.add(document.find('tools'))
        document.set(document.find('tools[2].name'), 'c')
        assert '{name = "c"}' in document.text and '[[' not in document.text
        document.unset(document.find('tools[1]'))
        assert document.value(document.find('tools')) == [{'name': 'a'}, {'name': 'c'}]

    def test_in_dotted_keys(self):
        document = OptionsDocument(Lists, 'named.a.name = "x"\ncount = 1\n')
        document.add(document.find('named'), 'b')
        document.set(document.find('named.b.name'), 'y')
        assert document.check() == [] and names(document, 'named') == ['named.a', 'named.b']

    def test_default(self, document):
        """
        The default items are written first, or they would be lost.
        """
        document.add(document.find('given'))
        assert [item.get('name') for item in document.value(document.find('given'))] == ['x', 'y', None]

    def test_not_a_list(self):
        document = OptionsDocument(Lists, 'tools = 5\n')
        with pytest.raises(EditError, match='tools should be a list, but has a value'):
            document.add(document.find('tools'))


class TestRemove:
    def test_list(self, document):
        document.unset(document.find('tools[0]'))
        assert names(document, 'tools') == ['tools[0]'] and document.value(document.find('tools[0].name')) == 'b'
        # It only moved
        assert document.is_changed(document.find('tools')) and not document.is_changed(document.find('tools[0]'))
        document.set(document.find('tools[0].size'), 3)
        assert document.is_changed(document.find('tools[0]')) and 'size = 3\n\n# Numbers' in document.text
        document.unset(document.find('tools[0]'))
        assert document.value(document.find('tools')) is NOT_SET

    @pytest.mark.parametrize('i, removed', [(0, '# First\n[[tools]]\nname = "a"  # A\n\n'), (1, None)])
    def test_comments_above(self, document, i, removed):
        document.unset(document.find(f'tools[{i}]'))
        assert document.text == LISTS.replace(removed or '# Second\n[[tools]]\nname = "b"\nsize = 2\n\n', '')

    def test_dictionary(self, document):
        document.unset(document.find('numbers.one'))
        # The table was there before
        assert document.value(document.find('numbers')) == {}

    def test_comments_stay_with_their_items(self):
        text = '[[tools]]\nname = "a"  # A\n\n[[tools]]\nname = "b"  # B\n\n[[tools]]\nname = "c"  # C\n'
        document = OptionsDocument(Lists, text)
        document.unset(document.find('tools[0]'))
        document.set(document.find('tools[0].size'), 2)
        document.add(document.find('tools'))
        document.set(document.find('tools[2].name'), 'd')
        assert [line for line in document.text.splitlines() if 'name' in line] == [
            'name = "b"  # B',
            'name = "c"  # C',
            'name = "d"',
        ]

    def test_default(self, document):
        document.unset(document.find('given[0]'))
        assert document.value(document.find('given')) == [{'name': 'y', 'size': 1, 'args': []}]
        document.unset(document.find('given[0]'))
        # Without it, there would be the default
        assert document.value(document.find('given')) == [] and 'given = []' in document.text
        document.unset(document.find('given'))
        assert document.text == LISTS

    def test_missing_value_in_a_default(self):
        class Model(Options):
            tools: list[dict[str, int]] = Option(default_factory=lambda: [{'a': 1}])

        document = OptionsDocument(Model, '')
        gone = document.find('tools').item(1)
        document.unset(gone)
        assert document.text == ''

    def test_a_value_is_not_removed_by_accident(self, document):
        one = document.find('numbers.one')
        with pytest.raises(EditError, match='numbers.one needs a value'):
            document.set(one, one.parse(''))
        assert document.text == LISTS

    def test_whole_collection(self, document):
        document.unset(document.find('tools'))
        assert '[[tools]]' not in document.text and names(document, 'tools') == []


class TestReset:
    def test_collection(self, document):
        document.reset(document.find('tools'))
        assert document.value(document.find('tools')) == []
        document.unset(document.find('given[0]'))
        document.reset(document.find('given'))
        assert [item['name'] for item in document.value(document.find('given'))] == ['x', 'y']

    def test_item(self, document):
        document.reset(document.find('tools[1]'))
        assert document.value(document.find('tools[1]')) == {'name': 'b', 'size': 1, 'args': []}
        with pytest.raises(EditError, match='numbers.one has no default'):
            document.reset(document.find('numbers.one'))

    def test_everything(self, document):
        document.reset(document.root)
        assert Lists.from_toml(document.text) == Lists()


class TestUndo:
    def test_undo(self, document):
        tools = document.find('tools')
        item = document.add(tools)
        document.unset(document.find('tools[0]'))
        assert document.undo().name == 'tools[0]' and len(tools.children) == 3
        assert document.undo() is item and document.nearest(item) is tools and document.text == LISTS
        assert document.redo() is item and document.nearest(item) is item

    def test_collection_at(self, document):
        tools = document.find('tools')
        assert document.collection_at(tools) is document.collection_at(document.find('tools[0].name')) is tools
        assert document.collection_at(document.find('count')) is None
        assert document.is_item(document.find('tools[0]')) and not document.is_item(tools)
        assert not document.is_item(document.root)


class TestCheck:
    def test_locations(self):
        text = (
            '[[tools]]\nsize = 0\n\n[[tools]]\nname = "b"\nsize = "x"\n\n'
            '[named."a.b"]\nsize = 1\n\n[numbers]\none = -1\n"b c" = "x"\n'
        )
        document = OptionsDocument(Lists, text)
        assert [problem.node.path for problem in document.check()] == [
            ('tools', 0, 'name'),
            ('tools', 0, 'size'),
            ('tools', 1, 'size'),
            ('named', 'a.b', 'name'),
            ('numbers', 'one'),
            ('numbers', 'b c'),
        ]

    def test_invalid_item(self):
        """
        The other items don't move up while looking for more errors.
        """
        document = OptionsDocument(Lists, 'count = "x"\ntools = [5, {name = "a"}, {size = 1}]\n')
        assert [problem.node.name for problem in document.check()] == ['count', 'tools[0]', 'tools[2].name']
        document.unset(document.find('tools[0]'))
        assert document.value(document.find('tools')) == [{'name': 'a'}, {'size': 1}]


@pytest.mark.parametrize(
    'old, new, pairs',
    [
        ('abc', 'abc', [(0, 0), (1, 1), (2, 2)]),
        ('abc', 'bc', [(0, None), (1, 0), (2, 1)]),
        ('ab', 'bd', [(0, None), (1, 0), (None, 1)]),
        ('ab', 'axb', [(0, 0), (None, 1), (1, 2)]),
        ('abc', 'axc', [(0, 0), (1, 1), (2, 2)]),
        ('', 'a', [(None, 0)]),
    ],
)
def test_align(old, new, pairs):
    assert align(list(old), list(new)) == pairs
    # The same for tables that have something in common
    assert align(*([{'name': name, 'size': 1} for name in names] for names in (old, new))) == pairs


@pytest.mark.parametrize(
    'a, b, same',
    [(1, True, False), ([1], [1.0], False), ({'a': 1}, {'a': True}, False), (float('nan'), float('nan'), True)],
)
def test_is_same(a, b, same):
    assert is_same(a, b) is same


def test_many_changes_in_a_row():
    """
    Each text has the values that it should have, however it is written.
    """
    texts = [
        LISTS,
        'tools = [{name = "a"}, {name = "b"}]\n[numbers]\none = 1\n',
        '[numbers]\none = 1\n\n# Next\n[[tools]]\nname = "a"\n[[tools]]\nname = "b"\n# End\n',
        'numbers.one = 1\n[[tools]]\nname = "a"\n[named.a]\nname = "x"\n[[tools]]\nname = "b"\n',
    ]
    for text in texts:
        document = OptionsDocument(Lists, text)
        for i in range(3):
            document.add(document.find('tools'))
            document.set(document.find(f'tools[{2}].name'), f'n{i}')
            document.unset(document.find('tools[0]'))
            document.add(document.find('named'), f'k{i}')
            document.set(document.find(f'named.k{i}.name'), 'x')
            document.set(document.add(document.find('numbers'), f'n{i}'), i + 1)
            assert tomlkit.parse(document.text).unwrap() == document._state.data and document.check() == []
            assert '__' not in document.text and '\n\n\n' not in document.text
        while document.undo():
            pass
        assert document.text == text
