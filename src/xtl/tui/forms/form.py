"""
A form for an :class:`~xtl.tui.forms.document.OptionsDocument`, as a widget: its sections and fields as a tree that can
be folded, and next to it the selected one, with its description and a field for its value.
"""

from collections.abc import Callable
from typing import Any, ClassVar

from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, VerticalScroll
from textual.message import Message
from textual.widgets import Input, OptionList, Static, Tree
from textual.widgets.tree import TreeNode

from xtl.tui.apps import ChoiceList
from xtl.tui.forms.document import NOT_SET, EditError, Field, FieldKind, Node, OptionsDocument, Problem, Section

_CHANGED = '●'
_INVALID = '✗'

# Red, yellow and dim aren't used here, since they mean that something is invalid, changed or not in the text
_SECTION_STYLE = 'bold blue'
_LABEL_STYLE = 'blue'
_VALUE_STYLES: dict[Any, str] = {bool: 'magenta', type(None): 'magenta', int: 'cyan', float: 'cyan', str: 'green'}
_VALUE_CLASSES: dict[Any, str] = {bool: '-bool', int: '-number', float: '-number'}


class _FieldTree(Tree[Node]):
    """
    The sections and fields.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding('enter', 'edit', 'Edit', key_display='Enter'),
        Binding('delete', 'remove', 'Remove', key_display='Del'),
        Binding('right', 'unfold', 'Unfold', show=False),
        Binding('left', 'fold', 'Fold', show=False),
    ]

    class Edit(Message):
        """
        The selected field should be edited.
        """

    class Remove(Message):
        """
        The selected field or section should be removed from the text.
        """

    def render_label(self, node: TreeNode[Node], base_style: Style, style: Style) -> Text:
        # The style of a line has a color, which would replace those of its parts
        label = super().render_label(node, base_style, style.without_color)
        # The selected line is reversed, in which they would become a patchwork
        return Text.assemble((label.plain, style)) if style.reverse else label

    def action_edit(self) -> None:
        node = self.cursor_node
        if node is not None and node.allow_expand:
            node.toggle()
        elif node is not None:
            self.post_message(self.Edit())

    def action_remove(self) -> None:
        self.post_message(self.Remove())

    def action_unfold(self) -> None:
        node = self.cursor_node
        if node is not None and node.allow_expand and not node.is_expanded:
            node.expand()
        elif node is not None and node.children:
            self.move_cursor(node.children[0])

    def action_fold(self) -> None:
        node = self.cursor_node
        if node is not None and node.allow_expand and node.is_expanded:
            node.collapse()
        elif node is not None and node.parent is not None and not node.parent.is_root:
            self.move_cursor(node.parent)


class _TextInput(Input):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding('enter', 'submit', 'Apply', key_display='Enter'),
        Binding('escape', 'cancel', 'Cancel', key_display='Esc'),
    ]

    class Cancelled(Message):
        """
        What was typed in should be forgotten.
        """

    def action_cancel(self) -> None:
        self.post_message(self.Cancelled())


class _ChoiceList(ChoiceList):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding('enter', 'select', 'Choose', key_display='Enter'),
        Binding('space', 'select', 'Choose', show=False),
        Binding('escape', 'cancel', 'Cancel', key_display='Esc'),
    ]

    class Cancelled(Message):
        """
        The value should stay.
        """

    def action_cancel(self) -> None:
        self.post_message(self.Cancelled())


class OptionsForm(Horizontal):
    """
    Shows and changes a document. Changed and invalid values are marked in the tree, also in folded sections.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding('ctrl+r', 'reset', 'Default', key_display='Ctrl+R'),
        Binding('ctrl+z', 'undo', 'Undo', key_display='Ctrl+Z'),
        Binding('ctrl+y', 'redo', 'Redo', key_display='Ctrl+Y'),
    ]

    DEFAULT_CSS = """
    OptionsForm {
        height: 1fr;
        & > _FieldTree { width: 1fr; padding: 0 1; }
        & > VerticalScroll {
            width: 1fr;
            padding: 0 1;
            border-left: solid ansi_bright_black;
        }
        & .facts { margin: 1 0; }
        & .errors { color: $error; }
        & _TextInput, & _ChoiceList {
            display: none;
            &.-bool { color: ansi_magenta; }
            &.-number { color: ansi_cyan; }
            &.-text { color: ansi_green; }
        }
        & _TextInput.-wrong { color: $error; }
        & _TextInput > .input--placeholder { color: ansi_bright_black; }
        & .-shown { display: block; }
        &.-narrow { layout: vertical; }
        &.-narrow > VerticalScroll { border-left: none; border-top: solid ansi_bright_black; }
        &.-narrow > VerticalScroll, &.-narrow > _FieldTree { width: 100%; height: 1fr; }
    }
    """

    MIN_WIDTH: ClassVar[int] = 70
    """In a narrower terminal, the selected field is below the tree"""

    class Changed(Message):
        """
        A value was changed.
        """

    class Failed(Message):
        """
        A value could not be changed.
        """

        def __init__(self, message: str):
            super().__init__()
            self.message = message

    def __init__(self, document: OptionsDocument, *, id: str | None = None):
        """
        :param document: What to edit. Whoever has the form can read it at any time, after :meth:`commit`.
        """
        super().__init__(id=id)
        self.document = document
        self.problems: list[Problem] = document.check()
        """What is wrong with the document now"""

        self._tree_nodes: dict[int, TreeNode[Node]] = {}
        self._shown: Node = document.root
        self._shown_text = ''

    def compose(self) -> ComposeResult:
        tree = _FieldTree('', data=self.document.root)
        tree.show_root = False
        tree.guide_depth = 3
        self._add_children(tree.root, self.document.root)
        yield tree
        with VerticalScroll(can_focus=False):
            yield Static(classes='name', markup=False)
            yield Static(classes='description', markup=False)
            yield Static(classes='facts', markup=False)
            yield _TextInput(select_on_focus=False)
            yield _ChoiceList()
            yield Static(classes='errors', markup=False)

    def _add_children(self, parent: TreeNode[Node], section: Section) -> None:
        self._tree_nodes[id(section)] = parent
        for child in section.children:
            if isinstance(child, Section):
                self._add_children(parent.add(self._label(child), child), child)
            else:
                self._tree_nodes[id(child)] = parent.add_leaf(self._label(child), child)

    def on_mount(self) -> None:
        self.go_to(self.problems[0].node if self.problems else self.document.root)

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < self.MIN_WIDTH, '-narrow')

    # What is shown

    def _label(self, node: Node) -> Text:
        """
        The line of a node in the tree.
        """
        is_invalid = any(node.contains(problem.node) for problem in self.problems)
        label = Text()
        if is_invalid:
            label.append(f'{_INVALID} ', 'red')
        elif self.document.is_changed(node):
            label.append(f'{_CHANGED} ', 'yellow')
        if isinstance(node, Field):
            value = self.document.value(node)
            is_default = value is NOT_SET
            label.append(node.key, 'dim' if is_default else '').append(' = ', 'dim')
            if is_invalid:
                label.append(_format_value(node, value), 'red')
            else:
                label.append_text(_style_value(node, node.default if is_default else value))
        else:
            label.append(node.key, _SECTION_STYLE)
        return label

    def refresh_labels(self) -> None:
        """
        Update the tree after the document was changed, or marked as saved.
        """
        for tree_node in self._tree_nodes.values():
            if not tree_node.is_root and tree_node.data is not None:
                label = self._label(tree_node.data)
                if label != tree_node.label:
                    tree_node.set_label(label)

    def _show(self, node: Node) -> None:
        """
        Show a node next to the tree.
        """
        self._shown = node
        name = Text()
        if len(node.path) > 1:
            name.append('.'.join(node.path[:-1]), 'blue').append('.', 'dim')
        name.append(node.key, 'bold' if isinstance(node, Field) else _SECTION_STYLE)
        self.query_one('.name', Static).update(name)
        self.query_one('.description', Static).update(node.description)

        text_input, choice_list, facts = self.query_one(_TextInput), self.query_one(_ChoiceList), Text()
        is_choice = isinstance(node, Field) and node.kind is FieldKind.CHOICE
        is_text = isinstance(node, Field) and node.kind in (FieldKind.TEXT, FieldKind.LIST)
        if isinstance(node, Field):
            value = self.document.value(node)
            facts.append('Value    ', _LABEL_STYLE).append(node.type_name)
            if node.type_note:
                facts.append(f'  # {node.type_note}', 'dim')
            facts.append('\nDefault  ', _LABEL_STYLE).append_text(_style_value(node, node.default))
            for widget in (text_input, choice_list):
                # By what it takes, whatever its value is now
                widget.remove_class('-bool', '-number', '-text')
                widget.add_class(
                    _VALUE_CLASSES.get(type(node.choices[0]) if node.choices else node.value_type, '-text')
                )
            if value is NOT_SET:
                facts.append('\n\nNot in the file, so the default is used', 'dim')
            if '\n' in str(value):
                is_text = False
                facts.append('\n\nIt has several lines, so it can only be changed in a text editor')
            current = node.default if value is NOT_SET else value
            if is_choice:
                self._show_choices(choice_list, node, current)
            elif is_text:
                self._shown_text = text_input.value = node.to_text(current)
                text_input.placeholder = 'None' if current is None else ''
                text_input.cursor_position = len(self._shown_text)
        else:
            fields = [child for child in node.walk() if isinstance(child, Field)] if isinstance(node, Section) else []
            in_file = sum(self.document.value(field) is not NOT_SET for field in fields)
            facts.append('Settings  ', _LABEL_STYLE).append(str(len(fields)), _VALUE_STYLES[int])
            facts.append('\nIn file   ', _LABEL_STYLE).append(str(in_file), _VALUE_STYLES[int])
        self.query_one('.facts', Static).update(facts)
        text_input.set_class(is_text, '-shown')
        choice_list.set_class(is_choice, '-shown')
        self._show_problems()

    def _choices(self, field: Field) -> list[Any]:
        return [None, *field.choices] if self.document.can_be_none(field) else field.choices

    def _show_choices(self, choice_list: OptionList, field: Field, current: Any) -> None:
        choices = self._choices(field)
        # An invalid value has none of them, and 1 isn't true
        matches = [choice == current and type(choice) is type(current) for choice in choices]
        choice_list.clear_options()
        choice_list.add_options(
            Text(f'({"•" if matched else " "}) {_format_value(field, choice)}')
            for choice, matched in zip(choices, matches)
        )
        choice_list.highlighted = matches.index(True) if any(matches) else 0

    def _show_problems(self) -> None:
        # Those in a section are shown there too, since they may be out of sight
        lines = [
            problem.message if problem.node is self._shown else f'{problem.node.name}: {problem.message}'
            for problem in self.problems
            if self._shown.contains(problem.node)
        ]
        self.query_one('.errors', Static).update('\n'.join(lines))
        # Not `-invalid`, which textual removes when it finds nothing wrong itself
        self.query_one(_TextInput).set_class(bool(lines), '-wrong')

    def go_to(self, node: Node) -> None:
        """
        Select a node, and unfold the sections that it is in.
        """
        tree = self.query_one(_FieldTree)
        tree_node = self._tree_nodes[id(node)]
        if tree_node.is_root:
            tree_node = tree_node.children[0]
        parent = tree_node.parent
        while parent is not None:
            parent.expand()
            parent = parent.parent
        tree.focus()
        # This counts the lines again, which only then have the unfolded ones. Otherwise that waits until the tree is
        # drawn, and keys pressed before would be lost.
        if tree.last_line >= 0:
            tree.move_cursor(tree_node)
            self.call_after_refresh(tree.scroll_to_node, tree_node, animate=False)

    # Changes

    def commit(self) -> bool:
        """
        Take over what is typed in, but wasn't applied yet.

        :return: Whether that was possible.
        """
        node = self._shown
        if not isinstance(node, Field) or not self._is_typed:
            return True
        self._shown_text = text = self.query_one(_TextInput).value
        try:
            value = node.parse(text)
        except EditError as e:
            self.post_message(self.Failed(str(e)))
            return False
        return self._apply(lambda: self.document.set(node, value))

    @property
    def _is_typed(self) -> bool:
        # Whether something was typed in that wasn't applied yet
        node = self._shown
        is_text = isinstance(node, Field) and node.kind in (FieldKind.TEXT, FieldKind.LIST)
        return is_text and self.query_one(_TextInput).value != self._shown_text

    def _apply(self, change: Callable[[], object]) -> bool:
        """
        Change the document, and show what that means for all of it.

        :param change: Makes the change.
        :return: Whether it could be made.
        """
        try:
            change()
        except EditError as e:
            self.post_message(self.Failed(str(e)))
            return False
        finally:
            self.problems = self.document.check()
            self.refresh_labels()
            self._show(self._shown)
            self.refresh_bindings()
        self.post_message(self.Changed())
        return True

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # Only shown if there is something to undo or redo
        if action == 'undo':
            return self.document.can_undo or self._is_typed
        if action == 'redo':
            return self.document.can_redo and not self._is_typed
        return super().check_action(action, parameters)

    def action_undo(self) -> None:
        """
        Forget what was typed in, or else undo the last change, and go to where that was.
        """
        if self._is_typed:
            self._show(self._shown)
        else:
            self._move_in_history(self.document.undo)

    def action_redo(self) -> None:
        """
        Make the last undone change again, and go to where that is.
        """
        self._move_in_history(self.document.redo)

    def _move_in_history(self, move: Callable[[], Node | None]) -> None:
        nodes: list[Node | None] = []
        self._apply(lambda: nodes.append(move()))
        if nodes[0] is not None:
            self.go_to(nodes[0])

    @on(Input.Changed)
    def _on_typed(self, event: Input.Changed) -> None:
        event.stop()
        self.refresh_bindings()

    @on(Tree.NodeHighlighted)
    def _on_highlighted(self, event: Tree.NodeHighlighted[Node]) -> None:
        event.stop()
        if event.node.data is not None and event.node.data is not self._shown:
            self.commit()
            self._show(event.node.data)

    @on(_FieldTree.Edit)
    def _on_edit(self) -> None:
        for widget in self.query('.-shown'):
            widget.focus()

    @on(_FieldTree.Remove)
    def _on_remove(self) -> None:
        self._apply(lambda: self.document.unset(self._shown))

    def action_reset(self) -> None:
        """
        Write the default of the selected field, or of all fields in the section, also while it is being edited.
        """
        self._apply(lambda: self.document.reset(self._shown))
        self.query_one(_FieldTree).focus()

    @on(Input.Submitted)
    def _on_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if self.commit():
            self.query_one(_FieldTree).focus()

    @on(Input.Blurred)
    def _on_blurred(self, event: Input.Blurred) -> None:
        event.stop()
        self.commit()

    @on(OptionList.OptionSelected)
    def _on_chosen(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        field = self._shown
        if isinstance(field, Field):
            value = self._choices(field)[event.option_index]
            if self._apply(lambda: self.document.set(field, value)):
                self.query_one(_FieldTree).focus()

    @on(_TextInput.Cancelled)
    @on(_ChoiceList.Cancelled)
    def _on_cancelled(self) -> None:
        self._show(self._shown)
        self.query_one(_FieldTree).focus()


def _style_value(field: Field, value: Any) -> Text:
    """
    A value as :func:`_format_value` shows it, in the colors of its type. Each item of a list has its own.
    """
    text = _format_value(field, value)
    if value is NOT_SET or not value and isinstance(value, (str, list)):
        # Not a value, but words that say so
        return Text.assemble((text, 'italic'))
    if isinstance(value, list) and not text.startswith('['):
        items = Text()
        for i, item in enumerate(value):
            items.append(', ' if i else '').append(str(item), _VALUE_STYLES.get(type(item), ''))
        return items
    return Text.assemble((text, _VALUE_STYLES.get(type(value), '')))


def _format_value(field: Field, value: Any) -> str:
    """
    A value as it is shown, on one line.
    """
    if value is NOT_SET:
        return '(not set)'
    if value is None:
        return 'None'
    return ' '.join(field.to_text(value).split()) or '(empty)'
