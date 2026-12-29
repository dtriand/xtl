import contextlib
import difflib
from pathlib import Path

import pytest
from textual.pilot import Pilot
from textual.widgets import Input, OptionList, Static
from textual.widgets._footer import FooterKey

from tests.tui.forms.helpers import LISTS, TEXT, Lists, Outer, Versioned
from xtl.tui.apps import QuestionScreen
from xtl.tui.forms.app import FormApp
from xtl.tui.forms.document import OptionsDocument
from xtl.tui.forms.form import (
    OptionsForm,
    _ChoiceList,
    _FieldTree,
    _MatchList,
    _NameInput,
    _SearchInput,
    _TextInput,
)
from xtl_core.options import Options

pytestmark = pytest.mark.asyncio


class File:
    """
    A file in memory.
    """

    path = Path('file.toml')

    def __init__(self, text: str):
        self.text = text
        self.warnings, self.errors, self.failure = [], [], None

    def diff(self, text):
        return list(difflib.unified_diff(self.text.splitlines(), text.splitlines(), 'old', 'new', lineterm=''))

    def check(self, text):
        return self.errors, self.warnings

    def save(self, text):
        if self.failure:
            raise self.failure
        self.text = text
        return Path('file.toml.bak')


class PatientPilot(Pilot):
    """
    A pilot that also waits for the messages that widgets send because of others.

    A key can take several messages, from widget to widget, until the form has changed. Textual only waits for those that
    have already been sent, and then until the CPU is idle, which isn't enough on a slow computer.
    """

    _ROUNDS = 20
    """More than any key needs, since each round takes all messages at least one widget further"""

    async def settle(self) -> None:
        for _ in range(self._ROUNDS):
            # Nothing answers anymore once it quits
            if self.app._exit or not self.app.is_running:
                return
            await self._wait_for_screen()

    async def press(self, *keys: str) -> None:
        for key in keys:
            await super().press(key)
            await self.settle()

    async def click(self, *args, **kwargs) -> bool:
        is_hit = await super().click(*args, **kwargs)
        await self.settle()
        return is_hit

    async def pause(self, delay: float | None = None) -> None:
        await super().pause(delay)
        await self.settle()


class Session:
    """
    A form with a file, and what is on the screen.
    """

    def __init__(self, text: str = TEXT, model: type[Options] = Outer, **kwargs):
        self.file = File(text)
        self.document = OptionsDocument(model, text)
        self.app = FormApp(self.file, self.document, title='Title', **kwargs)

    @contextlib.asynccontextmanager
    async def run(self, **kwargs):
        async with self.app.run_test(**{'size': (100, 40), **kwargs}):
            pilot = PatientPilot(self.app)
            await pilot.settle()
            yield pilot

    def text(self, selector: str) -> str:
        return str(self.app.screen_stack[0].query_one(selector, Static).render())

    @property
    def status(self) -> str:
        return self.text('#status')

    @property
    def form(self) -> OptionsForm:
        return self.app.screen_stack[0].query_one(OptionsForm)

    @property
    def tree(self) -> _FieldTree:
        return self.form.query_one(_FieldTree)

    @property
    def selected(self) -> str:
        return self.tree.cursor_node.data.name

    def label(self, name: str) -> str:
        return str(self.form._tree_nodes[id(self.document.find(name))].label)

    async def go_to(self, pilot, name: str) -> None:
        self.form.go_to(self.document.find(name))
        await pilot.pause()
        assert self.selected == name

    def value(self, name: str):
        return self.document.value(self.document.find(name))

    async def edit(self, pilot, *keys: str) -> None:
        """
        Start to edit the selected field, and then press other keys.
        """
        await pilot.press('enter')
        await wait_until(pilot, lambda: self.app.focused is not self.tree)
        await pilot.press(*keys)


async def wait_until(pilot, condition) -> None:
    """
    Wait for what only happens once the messages of the widgets have arrived.
    """
    for _ in range(100):
        if condition():
            return
        await pilot.pause(0.05)
    raise AssertionError('It did not happen')


async def wait_for_keys(pilot, *shown: str, hidden: tuple[str, ...] = ()) -> list[str]:
    """
    The keys in the footer, once it shows some and doesn't show others.
    """

    def keys() -> list[str]:
        return [key.description for key in pilot.app.query(FooterKey)]

    await wait_until(pilot, lambda: set(shown) <= set(keys()) and not set(hidden) & set(keys()))
    return keys()


async def test_navigate():
    session = Session()
    async with session.run() as pilot:
        assert session.selected == 'count' and session.text('.name') == 'count'
        assert session.text('.description') == 'How many'
        assert session.text('.facts').startswith('Value    int  # > 1, < 10\nDefault  3')
        assert 'Not in the file' not in session.text('.facts')
        await pilot.press('down')
        assert session.selected == 'name' and 'Not in the file' in session.text('.facts')

        await session.go_to(pilot, 'inner')
        assert session.text('.facts').split() == ['Settings', '2', 'In', 'file', '1']
        node = session.tree.cursor_node
        await pilot.press('enter')
        assert node.is_expanded
        await pilot.press('right')
        assert session.selected == 'inner.ratio'
        await pilot.press('left')
        assert session.selected == 'inner' and node.is_expanded
        await pilot.press('left')
        assert not node.is_expanded
        # Only looking at them changes nothing
        assert session.document.text == TEXT and session.status == ''


async def test_labels():
    session = Session()
    async with session.run():
        assert session.label('count') == 'count = 4'
        assert session.label('path') == 'path = None'
        assert session.label('is_on') == 'is_on = false'
        assert session.label('tags') == 'tags = x, y'
        assert session.label('table') == 'table = (empty)'


async def test_value_colors():
    session = Session(f'{TEXT}color = "pink"\n')
    async with session.run() as pilot:

        def styles(name: str) -> dict[str, str]:
            label = session.form._tree_nodes[id(session.document.find(name))].label
            return {label.plain[span.start : span.end]: str(span.style) for span in label.spans}

        assert styles('inner')['inner'] == 'bold blue'
        assert styles('count')['4'] == 'cyan' and styles('inner.ratio')['0.25'] == 'cyan'
        assert styles('tags')['x'] == styles('tags')['y'] == 'green'
        # The name of a setting that isn't in the text is dimmed, and an invalid value is only red
        assert (
            styles('is_on') == {'is_on': 'dim', ' = ': 'dim', 'false': 'magenta'}
            and styles('inner.color')['pink'] == 'red'
        )

        for name, class_ in (('count', '-number'), ('unit', '-text'), ('is_on', '-bool'), ('path', '-text')):
            await session.go_to(pilot, name)
            (widget,) = session.form.query('.-shown')
            assert {'-number', '-text', '-bool'} & widget.classes == {class_}


@pytest.mark.parametrize('model, text', [(Outer, 'Outer'), (Versioned, 'Versioned 1.2.0')])
async def test_model_name(model, text):
    app = FormApp(File(''), OptionsDocument(model, ''), title='Title')
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        model_name = app.query_one('#model', Static)
        assert str(model_name.render()) == text and model_name.region.right == 99


async def test_text():
    session = Session()
    async with session.run() as pilot:
        await session.edit(pilot)
        assert isinstance(session.app.focused, Input) and session.app.focused.value == '4'
        await pilot.press('backspace', '7', 'enter')
        assert session.value('count') == 7 and session.app.focused is session.tree
        assert session.label('count') == '● count = 7'
        await wait_until(pilot, lambda: 'not saved yet' in session.status)

        # Esc forgets what was typed in
        await session.edit(pilot, '1', 'escape')
        assert session.value('count') == 7 and session.app.focused is session.tree
        await session.edit(pilot)
        assert session.app.focused.value == '7'


async def test_choice():
    session = Session()
    async with session.run() as pilot:
        await session.go_to(pilot, 'unit')
        await session.edit(pilot)
        assert isinstance(session.app.focused, OptionList) and session.app.focused.highlighted == 0
        await pilot.press('down', 'enter')
        assert session.value('unit') == 'K' and session.app.focused is session.tree
        await session.edit(pilot, 'up', 'escape')
        assert session.value('unit') == 'K'

        await session.go_to(pilot, 'is_on')
        await session.edit(pilot, 'up', 'space')
        assert session.value('is_on') is True


async def test_mouse():
    session = Session()
    async with session.run() as pilot:
        # The third line of the tree, and then its second choice
        await pilot.click(_FieldTree, offset=(4, 2))
        assert session.selected == 'unit' and session.app.focused is session.tree
        await pilot.click(_ChoiceList, offset=(4, 2))
        assert session.value('unit') == 'K'

        # What was typed in isn't lost by clicking elsewhere
        await pilot.click(_FieldTree, offset=(4, 0))
        await pilot.click(_TextInput)
        await pilot.press('end', 'backspace', '6')
        await pilot.click(_FieldTree, offset=(4, 1))
        assert session.value('count') == 6 and session.selected == 'name'


async def test_reset():
    session = Session()
    async with session.run() as pilot:
        await pilot.press('ctrl+r')
        assert session.value('count') == 3 and session.label('count') == '● count = 3'
        # All in the section
        await session.go_to(pilot, 'inner')
        await pilot.press('ctrl+r')
        assert session.value('inner') == {'ratio': 0.5}
        await pilot.press('ctrl+z')
        assert session.value('inner') == {'ratio': 0.25}

        # Also while it is being edited, which forgets what was typed in
        await session.go_to(pilot, 'inner.ratio')
        await session.edit(pilot, '7', 'ctrl+r')
        assert session.label('inner.ratio') == '● ratio = 0.5' and session.app.focused is session.tree


async def test_none():
    session = Session('count = 4\npath = "/a"\n[inner]\ncolor = "red"\n')
    async with session.run() as pilot:
        await session.go_to(pilot, 'path')
        await pilot.press('delete')
        assert session.label('path') == '● path = None' and 'path' not in session.document.text
        await session.edit(pilot, '/', 'b', 'enter')
        assert session.value('path') == '/b'
        await session.edit(pilot, 'ctrl+u', *'null', 'enter')
        assert session.label('path') == '● path = None' and session.app.focused is session.tree
        assert session.form.query_one(_TextInput).placeholder == 'None'

        # The first of its choices
        await session.go_to(pilot, 'inner.color')
        await session.edit(pilot)
        assert session.app.focused.option_count == 3 and session.app.focused.highlighted == 1
        await pilot.press('up', 'enter')
        assert session.label('inner.color') == '● color = None' and 'color' not in session.document.text
        await session.edit(pilot, 'down', 'down', 'enter')
        assert session.value('inner.color') == 'blue'


async def test_remove():
    session = Session()
    async with session.run() as pilot:
        await pilot.press('delete')
        assert 'count' not in session.document.text and session.label('count') == '● count = 3'
        await session.go_to(pilot, 'inner')
        await pilot.press('delete')
        assert '[inner]' not in session.document.text and session.label('inner') == '● inner'
        assert session.text('.facts').split()[-1] == '0'


async def test_remove_a_section_that_is_a_value():
    session = Session('inner = 5\n')
    async with session.run() as pilot:
        await pilot.pause()
        assert session.selected == 'inner' and session.label('inner').startswith('✗')
        await pilot.press('ctrl+r')
        await wait_until(pilot, lambda: 'should be a section' in session.status)
        await pilot.press('delete')
        assert session.document.text == '' and session.form.problems == []


async def test_undo():
    session = Session()
    async with session.run() as pilot:
        await wait_for_keys(pilot, 'Save', hidden=('Undo', 'Redo'))
        await pilot.press('ctrl+z', 'ctrl+y')
        assert session.selected == 'count' and session.status == ''

        await pilot.press('delete')
        await session.go_to(pilot, 'inner.ratio')
        await session.edit(pilot, 'ctrl+u', '1', 'enter')
        await session.go_to(pilot, 'unit')
        # To where the change was
        await pilot.press('ctrl+z')
        await pilot.pause()
        assert session.selected == 'inner.ratio' and session.value('inner.ratio') == 0.25
        assert session.form.query_one(_TextInput).value == '0.25'
        await wait_for_keys(pilot, 'Undo', 'Redo')
        await pilot.press('ctrl+z')
        await pilot.pause()
        assert session.selected == 'count' and session.document.text == TEXT
        await wait_until(pilot, lambda: session.status == '')
        await wait_for_keys(pilot, 'Redo', hidden=('Undo',))
        await pilot.press('ctrl+y', 'ctrl+y')
        await pilot.pause()
        assert session.selected == 'inner.ratio' and session.value('inner.ratio') == 1.0

        # First what is being typed in
        await session.edit(pilot, '5')
        await wait_for_keys(pilot, 'Undo')
        await pilot.press('ctrl+z')
        assert session.app.focused.value == '1.0' and session.value('inner.ratio') == 1.0
        await pilot.press('ctrl+z')
        await pilot.pause()
        assert session.value('inner.ratio') == 0.25 and session.app.focused is session.tree


class TestSearch:
    @staticmethod
    async def find(session, pilot, text: str, key: str = 'ctrl+f') -> None:
        await pilot.press(key)
        await wait_until(pilot, lambda: isinstance(session.app.focused, _SearchInput))
        await pilot.press(*text)
        await wait_until(pilot, lambda: session.form.query_one(_MatchList).display is bool(text))

    @staticmethod
    def is_closed(session) -> bool:
        widgets = [session.form.query_one(widget) for widget in (_SearchInput, _MatchList)]
        return not any(widget.display for widget in widgets) and session.app.focused is session.tree

    async def test_go_to(self):
        session = Session()
        async with session.run() as pilot:
            await self.find(session, pilot, 'inner')
            match_list = session.form.query_one(_MatchList)
            assert not session.tree.display and match_list.option_count == 3
            assert session.form.query_one(_SearchInput).border_subtitle == '3 found'
            # The first match is shown, but isn't selected yet
            await wait_until(pilot, lambda: session.text('.name') == 'inner')
            await pilot.press('down', 'down', 'up')
            await wait_until(pilot, lambda: session.text('.name') == 'inner.ratio')
            await pilot.press('enter')
            await wait_until(pilot, lambda: self.is_closed(session))
            assert session.selected == 'inner.ratio' and session.tree.display

            # From the start the next time
            await self.find(session, pilot, '', key='slash')
            assert session.app.focused.value == '' and session.tree.display

    async def test_cancel(self):
        session = Session()
        async with session.run() as pilot:
            await pilot.press('down')
            await self.find(session, pilot, 'ratio')
            await wait_until(pilot, lambda: session.text('.name') == 'inner.ratio')
            await pilot.press('escape')
            await wait_until(pilot, lambda: self.is_closed(session))
            assert session.selected == session.text('.name') == 'name'

    async def test_nothing_found(self):
        session = Session()
        async with session.run() as pilot:
            await self.find(session, pilot, 'xyz')
            assert session.form.query_one(_SearchInput).border_subtitle == '0 found'
            await pilot.press('down', 'enter')
            await pilot.pause()
            assert isinstance(session.app.focused, _SearchInput)

    async def test_mouse(self):
        session = Session()
        async with session.run() as pilot:
            await self.find(session, pilot, 'inner')
            await pilot.click(_MatchList, offset=(4, 2))
            await wait_until(pilot, lambda: self.is_closed(session))
            assert session.selected == 'inner.color'

    async def test_change_the_match(self):
        """
        Without going to it first.
        """
        session = Session()
        async with session.run() as pilot:
            await self.find(session, pilot, 'unit')
            await wait_until(pilot, lambda: session.text('.name') == 'unit')
            await pilot.click(_ChoiceList, offset=(4, 2))
            await wait_until(pilot, lambda: self.is_closed(session))
            assert session.value('unit') == 'K' and session.selected == 'unit'

    async def test_while_editing(self):
        """
        What was typed in is applied, unless that isn't possible.
        """
        session = Session()
        async with session.run() as pilot:
            await session.edit(pilot, 'backspace', '7')
            await self.find(session, pilot, 'tags')
            assert session.value('count') == 7
            # These would change something else than what is typed in
            await pilot.press('ctrl+z', 'ctrl+r')
            await pilot.pause()
            assert session.value('count') == 7
            await pilot.press('enter')
            await wait_until(pilot, lambda: session.selected == 'tags')

            await session.edit(pilot, 'home', '[', 'ctrl+f')
            await wait_until(pilot, lambda: 'Not a valid list' in session.status)
            assert isinstance(session.app.focused, _TextInput)


class TestItems:
    @staticmethod
    def children(session, name: str) -> list[str]:
        """
        What is in the tree.
        """
        node = session.form._tree_nodes[id(session.document.find(name))]
        return [child.data.name for child in node.children]

    async def test_labels(self):
        session = Session(LISTS, Lists)
        async with session.run() as pilot:
            assert session.label('tools') == 'tools (2)' and session.label('named') == 'named (empty)'
            assert session.label('tools[1]') == '[1] b' and session.label('numbers.one') == 'one = 1'
            await session.go_to(pilot, 'tools')
            assert session.text('.facts').startswith('Value    list[Tool]\nDefault  (empty)\nItems    2')
            await session.go_to(pilot, 'tools[1].name')
            assert session.text('.name') == 'tools[1].name'

    async def test_add_to_a_list(self):
        session = Session(LISTS, Lists)
        async with session.run() as pilot:
            await wait_for_keys(pilot, 'Save', hidden=('Add',))
            await pilot.press('plus')
            assert session.document.text == LISTS
            # Also from something in it
            await session.go_to(pilot, 'tools[0].size')
            await wait_for_keys(pilot, 'Add')
            await pilot.press('plus')
            await wait_until(pilot, lambda: session.selected == 'tools[2]')
            assert session.tree.cursor_node.is_expanded and session.label('tools') == '✗ tools (3)'
            assert self.children(session, 'tools') == ['tools[0]', 'tools[1]', 'tools[2]']
            await pilot.press('down')
            await wait_until(pilot, lambda: 'Field required' in session.text('.errors'))
            await session.edit(pilot, 'c', '+', 'enter')
            assert session.value('tools[2].name') == 'c+' and session.form.problems == []
            assert session.label('tools[2]') == '● [2] c+'

            await pilot.press('ctrl+z', 'ctrl+z')
            await wait_until(pilot, lambda: session.selected == 'tools')
            assert session.document.text == LISTS and len(self.children(session, 'tools')) == 2
            await pilot.press('ctrl+y')
            await wait_until(pilot, lambda: session.selected == 'tools[2]')

    async def test_add_to_a_dictionary(self):
        session = Session(LISTS, Lists)
        async with session.run() as pilot:
            await session.go_to(pilot, 'numbers')
            await pilot.press('plus')
            name_input = session.form.query_one(_NameInput)
            await wait_until(pilot, lambda: session.app.focused is name_input)
            assert name_input.border_title == 'New item in numbers'
            await pilot.press(*'one', 'enter')
            await wait_until(pilot, lambda: 'already has one' in session.status)
            assert session.app.focused is name_input
            # Straight on to its value
            await pilot.press('2', 'enter')
            await wait_until(pilot, lambda: isinstance(session.app.focused, _TextInput))
            await pilot.press('7', 'enter')
            assert session.value('numbers.one2') == 7 and session.selected == 'numbers.one2'
            await wait_until(pilot, lambda: not name_input.display)

            # An item that is a section
            await session.go_to(pilot, 'named')
            await pilot.press('plus')
            await wait_until(pilot, lambda: session.app.focused is name_input)
            assert name_input.value == ''
            await pilot.press('k', 'enter')
            await wait_until(pilot, lambda: session.selected == 'named.k')
            assert self.children(session, 'named') == ['named.k'] and session.app.focused is session.tree

    async def test_cancel(self):
        session = Session(LISTS, Lists)
        async with session.run() as pilot:
            await session.go_to(pilot, 'numbers.one')
            await pilot.press('plus')
            name_input = session.form.query_one(_NameInput)
            await wait_until(pilot, lambda: session.app.focused is name_input)
            await pilot.press('x', 'ctrl+z', 'escape')
            await wait_until(pilot, lambda: session.app.focused is session.tree and not name_input.display)
            assert session.document.text == LISTS and session.selected == 'numbers.one'

    async def test_remove(self):
        session = Session(f'{LISTS}two = 2\nthree = 3\n', Lists)
        async with session.run() as pilot:
            await session.go_to(pilot, 'tools[0]')
            await pilot.press('delete')
            await wait_until(pilot, lambda: session.label('tools') == '● tools (1)')
            assert session.selected == 'tools[0]' and session.label('tools[0]') == '[0] b'
            await pilot.press('delete')
            await wait_until(pilot, lambda: session.selected == 'tools')

            # The next one, or else the one before
            await session.go_to(pilot, 'numbers.two')
            for selected in ('numbers.three', 'numbers.one', 'numbers'):
                await pilot.press('delete')
                await wait_until(pilot, lambda: session.selected == session.text('.name') == selected)
            assert session.value('numbers') == {} and self.children(session, 'numbers') == []

            await pilot.press(*['ctrl+z'] * 5)
            await wait_until(pilot, lambda: session.selected == 'tools[0]')
            assert not session.document.has_changes and session.label('tools[0]') == '[0] a'
            assert self.children(session, 'numbers') == ['numbers.one', 'numbers.two', 'numbers.three']

    async def test_others_stay_unfolded(self):
        session = Session(LISTS, Lists)
        async with session.run() as pilot:
            await session.go_to(pilot, 'tools[1].name')
            await session.go_to(pilot, 'numbers.one')
            await pilot.press('delete')
            await wait_until(pilot, lambda: session.selected == 'numbers')
            node = session.form._tree_nodes[id(session.document.find('tools[1]'))]
            assert node.is_expanded and node.parent.is_expanded

    async def test_from_the_search(self):
        session = Session(LISTS, Lists)
        async with session.run() as pilot:
            await pilot.press('ctrl+f', *'tools[1].size')
            await wait_until(pilot, lambda: session.text('.name') == 'tools[1].size')
            await pilot.press('enter')
            await wait_until(pilot, lambda: session.selected == 'tools[1].size')
            await pilot.press('plus')
            await wait_until(pilot, lambda: session.selected == 'tools[2]')


async def test_other_types_cannot_be_edited():
    session = Session('name = """a\nb"""\n[table]\na = 1\n')
    async with session.run() as pilot:
        for name, text in (('table', 'can only be changed in a text editor'), ('name', 'It has several lines')):
            await session.go_to(pilot, name)
            await pilot.press('enter')
            assert session.app.focused is session.tree and text in session.text('.facts')


async def test_errors():
    session = Session()
    async with session.run() as pilot:
        await session.go_to(pilot, 'inner.ratio')
        await session.edit(pilot, 'x', 'enter')
        await wait_until(pilot, lambda: 'valid number' in session.text('.errors') and session.status == '1 error')
        assert session.form.query_one(_TextInput).has_class('-wrong')
        # Also at the section, when it is folded
        assert session.label('inner.ratio').startswith('✗') and session.label('inner').startswith('✗')
        await pilot.press('left', 'left')
        assert session.text('.errors').startswith('inner.ratio: ')

        await session.go_to(pilot, 'count')
        await pilot.press('ctrl+s')
        await pilot.pause()
        assert session.selected == 'inner.ratio' and session.status == 'Not saved: fix the error first'
        assert session.file.text == TEXT

        await pilot.press('ctrl+r')
        assert session.form.problems == [] and session.text('.errors') == ''


async def test_error_of_the_whole_document():
    session = Session('path = "/a"\ntags = ["x"]\n')
    async with session.run() as pilot:
        await pilot.press('ctrl+s')
        # There is no line for the whole document, so the message has to say what it is
        assert session.status == 'Not saved: Not both'


async def test_not_a_list():
    session = Session()
    async with session.run() as pilot:
        await session.go_to(pilot, 'tags')
        await session.edit(pilot, 'home', '[', 'enter')
        await wait_until(pilot, lambda: 'Not a valid list' in session.status)
        assert isinstance(session.app.focused, Input)
        await pilot.press('ctrl+s')
        assert len(session.app.screen_stack) == 1 and session.value('tags') == ['x', 'y']
        await pilot.press('escape')
        assert session.app.focused is session.tree


class TestSave:
    async def test_save(self):
        session = Session()
        session.file.warnings = ['Careful']
        async with session.run() as pilot:
            # Without applying it first
            await session.edit(pilot, 'backspace', '7', 'ctrl+s')
            await pilot.pause()
            assert isinstance(session.app.screen, QuestionScreen)
            shown = '\n'.join(str(static.render()) for static in session.app.screen.query(Static))
            assert '-count = 4  # four\n+count = 7  # four' in shown and 'Warning: Careful' in shown
            await pilot.press('enter')
            await pilot.pause()
            assert session.file.text == TEXT.replace('4', '7', 1)
            assert 'file.toml.bak' in session.status and session.label('count') == 'count = 7'
            await pilot.press('ctrl+q')
        assert session.app.return_value == [Path('file.toml.bak')]

    @pytest.mark.parametrize('keys', [('down', 'enter'), ('escape',)])
    async def test_go_on(self, keys):
        session = Session()
        async with session.run() as pilot:
            await pilot.press('ctrl+r', 'ctrl+s')
            await pilot.pause()
            # The keys of the form do nothing here
            await pilot.press('ctrl+s', 'ctrl+q', *keys)
            await pilot.pause()
            assert len(session.app.screen_stack) == 1 and session.app.is_running
            assert session.file.text == TEXT and session.document.has_changes

    async def test_fails(self):
        session = Session()
        session.file.failure = PermissionError('denied')
        async with session.run() as pilot:
            await pilot.press('ctrl+r', 'ctrl+s')
            await pilot.pause()
            await pilot.press('enter')
            await pilot.pause()
            assert session.status == 'Not saved: denied' and session.document.has_changes

    async def test_refused_by_the_file(self):
        session = Session()
        session.file.errors = ['No']
        async with session.run() as pilot:
            await pilot.press('ctrl+r', 'ctrl+s')
            assert session.status == 'Not saved: No'

    async def test_nothing_changed(self):
        session = Session(status='Hello')
        async with session.run() as pilot:
            assert session.status == 'Hello'
            await pilot.press('ctrl+s')
            assert session.status == 'Nothing was changed'


class TestQuit:
    async def test_without_changes(self):
        session = Session()
        async with session.run() as pilot:
            await pilot.press('ctrl+c')
            assert session.status == 'Press Ctrl+Q to quit'
            await pilot.press('ctrl+q')
        assert session.app.return_value == []

    @pytest.mark.parametrize('answer, is_saved', [(0, True), (1, False)], ids=['save', 'discard'])
    async def test_with_changes(self, answer, is_saved):
        session = Session()
        async with session.run() as pilot:
            await pilot.press('ctrl+r', 'ctrl+q')
            await pilot.pause()
            await pilot.press(*['down'] * answer, 'enter')
            await pilot.pause()
            if is_saved:
                # And the question with the diff
                await pilot.press('enter')
                await pilot.pause()
        assert (session.file.text != TEXT, bool(session.app.return_value)) == (is_saved, is_saved)
        assert session.document.has_changes is not is_saved


async def test_narrow():
    session = Session()
    async with session.run(size=(50, 40)) as pilot:
        keys = await wait_for_keys(pilot, 'Save')
        details = session.form.query_one('.name')
        assert details.region.x < 5 and details.region.y > session.tree.region.y
        # The last ones are cut off
        assert keys[:2] == ['Save', 'Quit']


@pytest.mark.parametrize('has_colors', [True, False])
async def test_terminal_colors(has_colors, monkeypatch):
    """
    Only the colors of the terminal are used, and its own background.
    """
    monkeypatch.delenv('NO_COLOR', raising=False)
    session = Session(has_colors=has_colors)
    async with session.run() as pilot:
        await pilot.press('ctrl+r')
        for keys in ((), ('ctrl+f', *'inner'), ('escape', 'ctrl+s')):
            await pilot.press(*keys)
            await pilot.pause(0.1)
            strips = session.app.screen._compositor.render_strips()
            styles = [segment.style for strip in strips for segment in strip if segment.style]
            colors = {color for style in styles for color in (style.color, style.bgcolor) if color}
            assert not [color for color in colors if color.triplet]
            assert all(style.bgcolor is None or style.bgcolor.is_default for style in styles)
            assert any(style.reverse for style in styles)
        assert session.app.no_color is not has_colors
