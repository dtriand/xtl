"""
A TOML text and the :class:`~xtl_core.options.Options` model that validates it, as sections and fields that can be
changed one at a time. The comments and the formatting of the text stay.
"""

from collections.abc import Iterator, MutableMapping
import copy
from dataclasses import dataclass, field as dataclass_field
from enum import Enum
import inspect
import re
import types
import typing
from typing import Any, NamedTuple

import tomlkit
from tomlkit.items import InlineTable

from xtl.shared.links import LINKS
from xtl_core.options import Options, VersionedOptions
from xtl_core.options.base import _TOML_SKIP, _schema_extra
from xtl_core.options.exceptions import OptionsValidationError
from xtl_core.options.toml import toml_item
from xtl_core.options.validators import validate_choices
from xtl_core.system.compatibility.py314 import sentinel
from xtl_core.system.os.permissions import FilePermissions

if typing.TYPE_CHECKING:
    from pydantic.fields import FieldInfo


NOT_SET: Any = sentinel('NOT_SET')
"""The value of a field that isn't in the text, or that has no default"""

_CONSTRAINTS = {
    'gt': '> {}',
    'ge': '>= {}',
    'lt': '< {}',
    'le': '<= {}',
    'multiple_of': 'multiple of {}',
    'min_length': 'length >= {}',
    'max_length': 'length <= {}',
    'pattern': 'matches {}',
}


class EditError(ValueError):
    """
    A value can't be changed in the text.
    """


class FieldKind(Enum):
    """
    How the value of a field is given.
    """

    TEXT = 'text'
    CHOICE = 'choice'
    LIST = 'list'
    """Several values, separated by commas"""

    OTHER = 'other'
    """In another way, *e.g.* a dictionary. It can only be changed in the text."""


@dataclass(eq=False)
class Node:
    """
    A part of the text that the model knows.
    """

    path: tuple[str, ...]
    """Its keys in the text"""

    location: tuple[str, ...]
    """The names of its fields in the model, by which errors refer to it"""

    description: str
    """What it is, as plain text"""

    @property
    def key(self) -> str:
        """Its own key"""
        return self.path[-1] if self.path else ''

    @property
    def name(self) -> str:
        """All its keys, *e.g.* ``jobs.resources``"""
        return '.'.join(self.path)

    def contains(self, other: 'Node') -> bool:
        """
        Whether another node is this one, or in it.
        """
        return other.path[: len(self.path)] == self.path


@dataclass(eq=False)
class Section(Node):
    """
    A table: a nested model, or the whole text.
    """

    children: list[Node] = dataclass_field(default_factory=list)

    def walk(self) -> Iterator[Node]:
        """
        This section and all that is in it.
        """
        yield self
        for child in self.children:
            if isinstance(child, Section):
                yield from child.walk()
            else:
                yield child


@dataclass(eq=False)
class Field(Node):
    """
    A single value.
    """

    kind: FieldKind
    type_name: str
    """The type of its values, as in Python, *e.g.* ``list[str]``"""

    type_note: str
    """What else to know about its values, *e.g.* ``> 1, < 10``, or nothing"""

    default: Any
    """The value if it isn't in the text, as it would be written there, or ``None``. ``NOT_SET`` if there is none."""

    choices: list[Any]
    """The values to choose from, as they are written in the text"""

    value_type: Any = str
    """The type of the value, or of the items of a list"""

    is_optional: bool = False
    """Whether it can be ``None``"""

    def parse(self, text: str) -> Any:
        """
        The value that was typed in. It isn't validated: a number that isn't one is returned as text, which the model
        then reports.

        :param text: What was typed in. For a field that can be ``None``, this is ``null`` or ``None``, or also nothing
            if that isn't a value of its own.
        :return: The value, or ``NOT_SET`` if nothing was typed in and that is no value at all.
        """
        text = text.strip()
        if self.is_optional and (text in ('null', 'None') or not text and self._needs_text):
            return None
        if self.kind is FieldKind.LIST:
            if text.startswith('['):
                # For items that have commas
                try:
                    return tomlkit.parse(f'value = {text}').unwrap()['value']
                except ValueError as e:
                    raise EditError(f'Not a valid list: {e}') from e
            return [self._parse_item(item.strip()) for item in text.split(',') if item.strip()]
        if not text and self._needs_text:
            return NOT_SET
        return self._parse_item(text)

    @property
    def _needs_text(self) -> bool:
        # Nothing at all is an empty list or an empty text
        return self.kind is not FieldKind.LIST and self.value_type is not str

    def _parse_item(self, text: str) -> Any:
        if self.value_type in (int, float):
            try:
                return self.value_type(text)
            except ValueError:
                return text
        return text

    def to_text(self, value: Any) -> str:
        """
        A value as it is typed in, which :meth:`parse` can read.
        """
        if value is NOT_SET or value is None:
            return ''
        if isinstance(value, list):
            has_commas = any(not isinstance(item, (str, int, float)) or ',' in str(item) for item in value)
            return toml_item(value).as_string() if has_commas else ', '.join(map(str, value))
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, dict):
            table = tomlkit.inline_table()
            table.update(value)
            return table.as_string()
        return str(value)


def format_value(field: Field, value: Any) -> str:
    """
    A value as it is shown, on one line.
    """
    if value is NOT_SET:
        return '(not set)'
    if value is None:
        return 'None'
    return ' '.join(field.to_text(value).split()) or '(empty)'


class Problem(NamedTuple):
    """
    Something that is wrong with the text.
    """

    node: Node
    """Where. The whole document if it isn't in a single place."""

    message: str


class _State(NamedTuple):
    """
    What a document is at some point: a text that was opened or saved, and the changes made to it since.
    """

    base_text: str
    base_data: dict[str, Any]
    changes: dict[Node, Any]
    text: str
    data: dict[str, Any]
    """The values of the text"""


class _Step(NamedTuple):
    """
    A change that can be undone.
    """

    node: Node
    before: _State
    after: _State


class OptionsDocument:
    """
    A TOML text that is being edited, with the model that validates it.
    """

    def __init__(self, model: type[Options], text: str):
        """
        :param model: What the text is validated by. Its field for the version, if it has one, can't be edited.
        :param text: The text.
        :raises ValueError: If it isn't valid TOML. Invalid values are fine, see :meth:`check`.
        """
        self.model = model
        # Changed as Unix text, since tomlkit doesn't use the line endings of the text for new lines
        self._is_dos = '\r\n' in text and text.count('\r\n') == text.count('\n')
        text = text.replace('\r\n', '\n') if self._is_dos else text
        data = tomlkit.parse(text).unwrap()
        self._state = self._saved = _State(text, data, {}, text, data)
        self._steps: list[_Step] = []
        self._position = 0  # How many of the steps are done, and not undone
        hidden = {model._version_path} if issubclass(model, VersionedOptions) else set()
        self.root = _make_section(model, (), (), '', hidden)
        """The whole document"""

    @property
    def model_name(self) -> str:
        """The name of the model, with the version of its layout if it has one, *e.g.* ``XTLSettings 0.2.0``"""
        version = self.model._current if issubclass(self.model, VersionedOptions) else None
        return self.model.__name__ if version is None else f'{self.model.__name__} {version.pep440}'

    @property
    def text(self) -> str:
        """The text as it is now"""
        return self._state.text.replace('\n', '\r\n') if self._is_dos else self._state.text

    @property
    def has_changes(self) -> bool:
        """Whether the text was changed since it was opened, or since :meth:`mark_saved`"""
        return self._state.text != self._saved.text

    def mark_saved(self) -> None:
        """
        Compare with the text as it is now from now on. The changes before can still be undone.
        """
        text, data = self._state.text, self._state.data
        self._state = self._saved = _State(text, data, {}, text, data)

    def find(self, name: str) -> Node:
        """
        The section or field with a name, *e.g.* ``units.temperature``.

        :raises KeyError: If there is none.
        """
        for node in self.root.walk():
            if node.name == name:
                return node
        raise KeyError(name)

    def value(self, node: Node) -> Any:
        """
        The value in the text, or ``NOT_SET``.
        """
        return _get(self._state.data, node.path)

    def is_changed(self, node: Node) -> bool:
        """
        Whether a value, or any in a section, was changed since the text was opened or saved.
        """
        return not _is_same(_get(self._saved.data, node.path), self.value(node))

    def set(self, field: Field, value: Any) -> None:
        """
        Change a value, whether it is valid or not. If it is new in the text, its description is added as a comment.

        :param field: The field.
        :param value: The value, as it is written in the text. ``NOT_SET`` is the same as :meth:`unset`. So is ``None``,
            which TOML doesn't have.
        :raises EditError: If it can't be changed, or can't be ``None``. The text is then as it was.
        """
        if value is None and not self.can_be_none(field):
            if field.is_optional:
                raise EditError(f"TOML has no None, and leaving {field.name} out doesn't mean None either")
            raise EditError(f"{field.name} can't be None")
        self._change(field, {field: NOT_SET if value is None else value})

    @staticmethod
    def can_be_none(field: Field) -> bool:
        """
        Whether a field can be made ``None``: only if that is its default, since TOML can only leave it out.
        """
        return field.is_optional and field.default is None

    def unset(self, node: Node) -> None:
        """
        Remove a value from the text, so that it is the default. Does nothing if it isn't there.

        :param node: The field. A section is removed with everything in it.
        :raises EditError: If it can't be removed. The text is then as it was.
        """
        self._change(node, {node: NOT_SET})

    def reset(self, node: Node) -> None:
        """
        Write the default of a field to the text, whether the field is there or not. A default of ``None`` removes it,
        since TOML doesn't have that.

        :param node: The field. In a section, all that have a default are written.
        :raises EditError: If the field has no default, or can't be changed. The text is then as it was.
        """
        fields = [child for child in node.walk() if isinstance(child, Field)] if isinstance(node, Section) else [node]
        defaults = {field: field.default for field in fields if field.default is not NOT_SET}
        if not defaults:
            raise EditError(f'{node.name} has no default')
        self._change(node, {field: NOT_SET if value is None else value for field, value in defaults.items()})

    @property
    def can_undo(self) -> bool:
        """Whether there is a change to undo"""
        return self._position > 0

    @property
    def can_redo(self) -> bool:
        """Whether there is an undone change that can be made again"""
        return self._position < len(self._steps)

    def undo(self) -> Node | None:
        """
        Undo the last change, also if it was saved since.

        :return: What was changed, or ``None`` if there is nothing to undo.
        """
        if not self.can_undo:
            return None
        self._position -= 1
        step = self._steps[self._position]
        self._state = step.before
        return step.node

    def redo(self) -> Node | None:
        """
        Make the last undone change again.

        :return: What was changed, or ``None`` if there is nothing to redo.
        """
        if not self.can_redo:
            return None
        step = self._steps[self._position]
        self._position += 1
        self._state = step.after
        return step.node

    def _change(self, node: Node, values: dict[Any, Any]) -> None:
        """
        Change values in one step.

        :param node: What the step is about.
        :param values: The new value of each node.
        """
        values = {changed: value for changed, value in values.items() if not _is_same(value, self.value(changed))}
        if not values:
            return
        state = self._state
        changes = state.changes
        for changed, value in values.items():
            # Removing a section makes the changes in it obsolete
            changes = {other: new for other, new in changes.items() if not changed.contains(other)}
            # Made anew from the first text, so that a change that is taken back leaves no trace. Not in a section that
            # was removed, where the first value is gone too.
            is_in_changed = any(other.contains(changed) for other in changes)
            if is_in_changed or not _is_same(value, _get(state.base_data, changed.path)):
                changes[changed] = value

        document: Any = tomlkit.parse(state.base_text)
        data = copy.deepcopy(state.base_data)
        try:
            for changed_node, new in changes.items():
                _apply_change(document, data, changed_node, new)
            text = tomlkit.dumps(document)
            # Tables can be written in many ways, so make sure that this changed the values, and nothing else
            is_correct = tomlkit.parse(text).unwrap() == data
        except EditError:
            raise
        except Exception as e:
            raise EditError(f'Could not change {node.name}: {e}') from e
        if not is_correct:
            raise EditError(f'Could not change {node.name} because of how the file is written')
        self._state = _State(state.base_text, state.base_data, changes, text, data)
        self._steps[self._position :] = [_Step(node, state, self._state)]
        self._position += 1

    def check(self) -> list[Problem]:
        """
        Everything that the model finds wrong with the text, in the order of its fields.
        """
        problems: list[Problem] = []
        data = copy.deepcopy(self._state.data)
        while True:
            try:
                # Validators may change the data
                self.model.from_dict(copy.deepcopy(data))
                break
            except OptionsValidationError as e:
                found = []
                for error in e.errors:
                    node = self._node_at(error['loc'].split('.')[1:])
                    # Not what is only missing because it was removed below
                    if not any(problem.node.contains(node) for problem in problems):
                        found.append(Problem(node, error['msg'].removeprefix('Value error, ')))
            except ValueError as e:
                found = [Problem(self.root, str(e))]
            problems += found
            # Some checks only run once the others pass, so check again without the invalid values
            removed = [_remove(data, problem.node.path) for problem in found]
            if not any(removed):
                break
        order = {id(node): i for i, node in enumerate(self.root.walk())}
        return sorted(problems, key=lambda problem: order[id(problem.node)])

    def _node_at(self, location: list[str]) -> Node:
        """
        The innermost node that an error is in, *e.g.* the list for an error in one of its items.
        """
        names = tuple(re.sub(r'\[\d+\]$', '', name) for name in location)
        nodes = [node for node in self.root.walk() if names[: len(node.location)] == node.location]
        return max(nodes, key=lambda node: len(node.location))


def _is_same(a: Any, b: Any) -> bool:
    # 1 and true are equal in Python
    return type(a) is type(b) and a == b


def _apply_change(document: Any, data: dict[str, Any], node: Node, value: Any) -> None:
    """
    Change a value, or remove it if it is ``NOT_SET``, in the parsed text and in the same data as plain values.
    """
    container: Any = document
    plain: Any = data
    for i, key in enumerate(node.path[:-1], 1):
        if key not in plain:
            if value is NOT_SET:
                return
            container[key], plain[key] = tomlkit.table(), {}
        container, plain = container[key], plain[key]
        if not isinstance(container, MutableMapping) or not isinstance(plain, dict):
            raise EditError(f'{".".join(node.path[:i])} should be a section, but has a value')
    if value is NOT_SET:
        if node.key in plain:
            del container[node.key], plain[node.key]
        return
    is_new = node.key not in plain and not isinstance(container, InlineTable)
    container[node.key] = toml_item(value, node.description if is_new else None)
    plain[node.key] = value


def _get(data: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return NOT_SET
        data = data[key]
    return data


def _remove(data: dict[str, Any], path: tuple[str, ...]) -> bool:
    """
    Remove a value from nested dictionaries.

    :return: Whether it was there.
    """
    if not path:
        return False
    parent = _get(data, path[:-1])
    if not isinstance(parent, dict) or path[-1] not in parent:
        return False
    del parent[path[-1]]
    return True


def _make_section(
    model: type[Options], path: tuple[str, ...], location: tuple[str, ...], description: str, hidden: set[str]
) -> Section:
    # Of the model itself: not inherited, which would be that of `Options`
    description = description or inspect.cleandoc(model.__dict__.get('__doc__') or '').partition('\n\n')[0]
    section = Section(path, location, plain_text(description))
    for name, info in model.model_fields.items():
        key = model._toml_key(name, info)
        child_path, child_location = (*path, key), (*location, name)
        if info.exclude or '.'.join(child_path) in hidden:
            continue
        type_ = _strip_optional(info.annotation)
        if isinstance(type_, type) and issubclass(type_, Options):
            child: Node = _make_section(type_, child_path, child_location, info.description or '', hidden)
        else:
            child = _make_field(model, info, child_path, child_location)
        section.children.append(child)
    return section


def _make_field(model: type[Options], info: 'FieldInfo', path: tuple[str, ...], location: tuple[str, ...]) -> Field:
    default = NOT_SET
    if not info.is_required():
        default = info.get_default(call_default_factory=True, validated_data={})
        if default is not None:
            item = model._value_to_toml(default, field=info)
            default = NOT_SET if item is _TOML_SKIP else _unwrap(item)
    kind, type_, choices = _describe_type(info)
    notes = []
    if kind is FieldKind.LIST:
        notes.append('separated by commas')
    elif kind is FieldKind.OTHER:
        notes.append('can only be changed in a text editor')
    if type_ is FilePermissions:
        notes.append('octal, e.g. 750')
    notes += [
        text.format(value)
        for constraint in info.metadata
        for name, text in _CONSTRAINTS.items()
        if (value := getattr(constraint, name, None)) is not None
    ]
    return Field(
        path,
        location,
        plain_text(info.description or ''),
        kind=kind,
        type_name=_format_type(info.annotation),
        type_note=', '.join(notes),
        default=default,
        choices=choices,
        value_type=type_,
        is_optional=type(None) in typing.get_args(info.annotation),
    )


def _describe_type(info: 'FieldInfo') -> tuple[FieldKind, Any, list[Any]]:
    """
    How the value of a field is given, its type (of the items, for a list), and the values to choose from.
    """
    type_ = _strip_optional(info.annotation)
    origin, args = typing.get_origin(type_), typing.get_args(type_)
    if origin in (list, set, frozenset, tuple):
        items = {arg for arg in args if arg is not Ellipsis}
        item_type = items.pop() if len(items) == 1 else None
        if isinstance(item_type, type) and item_type is not bool and not issubclass(item_type, (Options, dict, list)):
            return FieldKind.LIST, item_type, []
        return FieldKind.OTHER, type_, []
    if type_ is bool:
        return FieldKind.CHOICE, bool, [True, False]
    if origin is typing.Literal:
        return FieldKind.CHOICE, type_, list(args)
    if not isinstance(type_, type) or issubclass(type_, (dict, list, set, frozenset, tuple)):
        return FieldKind.OTHER, type_, []
    for validator in _schema_extra(info).get('validators', []):
        if getattr(validator.func, 'func', None) is validate_choices:
            choices = validator.func.keywords['choices']
            # Sets have no order of their own
            values = sorted(choices) if isinstance(choices, (set, frozenset)) else choices
            return FieldKind.CHOICE, type_, [_unwrap(toml_item(value)) for value in values]
    if issubclass(type_, Enum):
        return FieldKind.CHOICE, type_, [member.value for member in type_]
    return FieldKind.TEXT, type_, []


def _strip_optional(annotation: Any) -> Any:
    """
    The type in an optional one, *e.g.* ``Path`` for ``Path | None``. Others stay as they are.
    """
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _format_type(annotation: Any) -> str:
    """
    A type as it is written in Python, without its modules, *e.g.* ``dict[str, Path | None]``.
    """
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if annotation is None or annotation is type(None):
        return 'None'
    if annotation is Ellipsis:
        return '...'
    if origin is typing.Annotated:
        return _format_type(args[0])
    if origin in (typing.Union, types.UnionType):
        return ' | '.join(map(_format_type, args))
    if origin is typing.Literal:
        return f'Literal[{", ".join(map(repr, args))}]'
    if origin is not None and args:
        return f'{_format_type(origin)}[{", ".join(map(_format_type, args))}]'
    return getattr(annotation, '__name__', None) or str(annotation)


def _unwrap(item: Any) -> Any:
    return item.unwrap() if hasattr(item, 'unwrap') else item


def plain_text(description: str) -> str:
    """
    A description without the markup of docstrings, on one line: ``:mod:`xtl.jobs``` is ``xtl.jobs``.
    """

    def replace_role(match: re.Match[str]) -> str:
        role, target = match.groups()
        if role == 'ext' and target in LINKS:
            return LINKS[target].text
        # With a title of its own, or the last part only
        target = re.sub(r'\s*<[^>]*>$', '', target)
        return target[1:].rpartition('.')[2] if target.startswith('~') else target

    text = re.sub(r':([\w:-]+):`([^`]+)`', replace_role, ' '.join(description.split()))
    text = re.sub(r'(``|`)(.+?)\1', r'\2', text)
    # Not the stars of `*.py`
    return re.sub(r'(?<![\w*])(\*\*?)(?=\w)(.+?)(?<=[\w.])\1(?![\w*])', r'\2', text)
