"""
A TOML text and the :class:`~xtl_core.options.Options` model that validates it, as sections and fields that can be
changed one at a time. The comments and the formatting of the text stay.
"""

from collections.abc import Callable, Iterator
import copy
from dataclasses import KW_ONLY, dataclass, field as dataclass_field
from enum import Enum
import inspect
import re
import types
import typing
from typing import Any, NamedTuple

from pydantic.fields import FieldInfo
import tomlkit

from xtl.shared.links import LINKS
from xtl.tui.forms.toml import align, is_same, to_inline, update_text
from xtl_core.options import Options, VersionedOptions
from xtl_core.options.base import _TOML_SKIP, VALIDATORS_TAG, _schema_extra
from xtl_core.options.exceptions import OptionsValidationError
from xtl_core.options.toml import toml_item
from xtl_core.options.validators import validate_choices
from xtl_core.system.compatibility.py314 import sentinel
from xtl_core.system.os.permissions import FilePermissions

NodePath = tuple[str | int, ...]
"""Where something is: the keys, and the positions in lists"""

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

    path: NodePath
    """Its keys in the text"""

    location: NodePath
    """The names of its fields in the model, by which errors refer to it"""

    description: str
    """What it is, as plain text"""

    @property
    def key(self) -> str:
        """Its own key, or its position in a list, *e.g.* ``[0]``"""
        return _join_path(self.path[-1:])

    @property
    def name(self) -> str:
        """All its keys, *e.g.* ``jobs.resources`` or ``items[0].name``"""
        return _join_path(self.path)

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
class Collection(Section):
    """
    A list of tables, or a dictionary. Its children are its items, which can be added and removed: sections, fields, or
    other collections.
    """

    _: KW_ONLY

    is_list: bool
    make_item: Callable[[NodePath, NodePath], Node]
    """Makes the item with a path and a location"""

    type_name: str
    """As for a :class:`Field`, *e.g.* ``dict[str, int]``"""

    type_note: str
    default: Any
    _items: dict[str | int, Node] = dataclass_field(default_factory=dict, repr=False)

    def item(self, key: str | int) -> Node:
        """
        The item with a key or a position, whether there is one or not. It is always the same object.
        """
        if key not in self._items:
            self._items[key] = self.make_item((*self.path, key), (*self.location, key))
        return self._items[key]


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


def to_text(value: Any) -> str:
    """
    A value as it is typed in, which :meth:`Field.parse` can read.
    """
    if value is NOT_SET or value is None:
        return ''
    if isinstance(value, list):
        has_commas = any(not isinstance(item, (str, int, float)) or ',' in str(item) for item in value)
        return to_inline(value) if has_commas else ', '.join(map(str, value))
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, dict):
        return to_inline(value) if value else ''
    return str(value)


def format_value(value: Any) -> str:
    """
    A value as it is shown, on one line.
    """
    if value is NOT_SET:
        return '(not set)'
    if value is None:
        return 'None'
    return ' '.join(to_text(value).split()) or '(empty)'


class Problem(NamedTuple):
    """
    Something that is wrong with the text.
    """

    node: Node
    """Where. The whole document if it isn't in a single place."""

    message: str


class _State(NamedTuple):
    """
    What a document is at some point: a text, and the one that was opened or saved before.
    """

    base_text: str
    base_data: dict[str, Any]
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
        self._state = self._saved = _State(text, data, text, data)
        self._steps: list[_Step] = []
        self._position = 0  # How many of the steps are done, and not undone
        hidden = {model._version_path} if issubclass(model, VersionedOptions) else set()
        self.root = _make_section(model, (), (), '', hidden)
        """The whole document"""

        self._update_items(self.root)

    def _update_items(self, section: Section) -> None:
        """
        Give the collections in a section the items that they have now.
        """
        if isinstance(section, Collection):
            value = self.current(section)
            keys: list[Any] = []
            if isinstance(value, list if section.is_list else dict):
                keys = list(range(len(value)) if section.is_list else value)
            section.children = [section.item(key) for key in keys]
        for child in section.children:
            if isinstance(child, Section):
                self._update_items(child)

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
        self._state = self._saved = _State(text, data, text, data)

    def find(self, name: str) -> Node:
        """
        The section or field with a name, *e.g.* ``units.temperature``.

        :raises KeyError: If there is none.
        """
        for node in self.root.walk():
            if node.name == name:
                return node
        raise KeyError(name)

    def nearest(self, node: Node) -> Node:
        """
        The node itself if it is still in the document, or else the innermost one that it was in.
        """
        return self._chain(node.path)[-1]

    def collection_at(self, node: Node) -> Collection | None:
        """
        The collection that a node is, or that it is in, if any. The innermost one if there are several.
        """
        collections = [parent for parent in self._chain(node.path) if isinstance(parent, Collection)]
        return collections[-1] if collections else None

    def is_item(self, node: Node) -> bool:
        """
        Whether a node is directly in a collection, so that it can be removed for good.
        """
        chain = self._chain(node.path[:-1])
        return bool(node.path) and len(chain) == len(node.path) and isinstance(chain[-1], Collection)

    def _chain(self, path: NodePath) -> list[Node]:
        """
        The nodes on the way to a path, from the root, as far as they exist.
        """
        chain: list[Node] = [self.root]
        for key in path:
            node = chain[-1]
            children = node.children if isinstance(node, Section) else []
            child = next((child for child in children if child.path[-1] == key), None)
            if child is None:
                break
            chain.append(child)
        return chain

    def value(self, node: Node) -> Any:
        """
        The value in the text, or ``NOT_SET``.
        """
        return _get(self._state.data, node.path)

    def current(self, node: Node) -> Any:
        """
        The value that is used: the one in the text, or else the default. ``NOT_SET`` if there is neither.
        """
        value: Any = self._state.data
        for i, key in enumerate(node.path, 1):
            value = _get(value, (key,))
            if value is NOT_SET:
                # An item of a collection may be in the default of that
                parent = node if i == len(node.path) else self._chain(node.path[:i])[-1]
                value = parent.default if isinstance(parent, (Field, Collection)) else NOT_SET
        return value

    def is_changed(self, node: Node) -> bool:
        """
        Whether a value, or any in a section, was changed since the text was opened or saved. An item of a list that
        only moved wasn't.
        """
        saved, current = self._saved.data, self._state.data
        for key in node.path:
            old_key: Any = key
            if isinstance(key, int) and isinstance(saved, list) and isinstance(current, list):
                old_key = next((old for old, new in align(saved, current) if new == key), None)
            saved, current = _get(saved, (old_key,)), _get(current, (key,))
        return not is_same(saved, current)

    def set(self, field: Field, value: Any) -> None:
        """
        Change a value, whether it is valid or not. If it is new in the text, its description is added as a comment,
        except in the items of a collection, which would all have the same.

        :param field: The field.
        :param value: The value, as it is written in the text. ``NOT_SET`` is the same as :meth:`unset`. So is ``None``,
            which TOML doesn't have.
        :raises EditError: If it can't be changed, or can't be ``None``. The text is then as it was.
        """
        if value is NOT_SET and self.is_item(field):
            raise EditError(f'{field.name} needs a value. To have no such item, remove it')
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

        :param node: The field. A section is removed with everything in it, and an item of a collection for good. In a
            list, the items after it move up.
        :raises EditError: If it can't be removed. The text is then as it was.
        """
        self._change(node, {node: NOT_SET})

    def add(self, collection: Collection, key: str | None = None) -> Node:
        """
        Add an item without any values to a collection.

        :param collection: The collection.
        :param key: The key of the item. Not for a list, where it becomes the last one.
        :return: The item.
        :raises EditError: If the key is missing or already there, or the item can't be added. The text is then as it
            was.
        """
        current = self.current(collection)
        if collection.is_list:
            item = collection.item(len(current) if isinstance(current, list) else 0)
        else:
            key = (key or '').strip()
            if not key:
                raise EditError('The new item needs a name')
            if isinstance(current, dict) and key in current:
                raise EditError(f'{collection.name} already has {key}')
            item = collection.item(key)
        value: Any = {}
        if isinstance(item, Collection) and item.is_list or isinstance(item, Field) and item.kind is FieldKind.LIST:
            value = []
        elif isinstance(item, Field):
            value = item.choices[0] if item.choices else ''
        self._change(item, {item: value})
        return item

    def reset(self, node: Node) -> None:
        """
        Write the default of a field to the text, whether the field is there or not. A default of ``None`` removes it,
        since TOML doesn't have that.

        :param node: The field. In a section, all that have a default are written. A collection gets the items that it
            has by default, instead of those that it has now.
        :raises EditError: If the field has no default, or can't be changed. The text is then as it was.
        """
        defaults: dict[Node, Any] = {}

        def collect(node: Node) -> None:
            if isinstance(node, (Field, Collection)):
                if node.default is not NOT_SET:
                    defaults[node] = NOT_SET if node.default is None else node.default
            elif isinstance(node, Section):
                for child in node.children:
                    collect(child)

        collect(node)
        if not defaults:
            raise EditError(f'{node.name} has no default')
        self._change(node, defaults)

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
        self._update_items(self.root)
        return step.node

    def redo(self) -> Node | None:
        """
        Make the last undone change again.

        :return: What was changed, or ``None`` if there is nothing to redo. As after :meth:`undo`, it may be an item
            that isn't there anymore, see :meth:`nearest`.
        """
        if not self.can_redo:
            return None
        step = self._steps[self._position]
        self._position += 1
        self._state = step.after
        self._update_items(self.root)
        return step.node

    def _change(self, node: Node, values: dict[Any, Any]) -> None:
        """
        Change values in one step.

        :param node: What the step is about.
        :param values: The new value of each node.
        """
        state = self._state
        data = copy.deepcopy(state.data)
        for changed, value in values.items():
            self._put(data, changed, value)
        if is_same(data, state.data):
            return
        try:
            # Made anew from the first text, so that a change that is taken back leaves no trace
            text = update_text(state.base_text, state.base_data, data, self._comment)
        except ValueError as e:
            raise EditError(f'Could not change {node.name} because of how the file is written') from e
        # Read again, for the order of the keys
        self._state = _State(state.base_text, state.base_data, text, tomlkit.parse(text).unwrap())
        self._steps[self._position :] = [_Step(node, state, self._state)]
        self._position += 1
        self._update_items(self.root)

    def _put(self, data: dict[str, Any], node: Node, value: Any) -> None:
        """
        Change a value in the data, or remove it if it is ``NOT_SET``. The sections that it is in are added, or removed
        if nothing is left of them.
        """
        parents = self._chain(node.path[:-1])
        containers: list[Any] = [data]
        for parent in parents[1:]:
            container, key = containers[-1], parent.path[-1]
            is_list = isinstance(parent, Collection) and parent.is_list
            if _get(container, (key,)) is NOT_SET:
                default = parent.default if isinstance(parent, Collection) else None
                if value is NOT_SET and _get(default, node.path[len(parent.path) :]) is NOT_SET:
                    return
                container[key] = copy.deepcopy(default) if default else [] if is_list else {}
            container = container[key]
            if not isinstance(container, list if is_list else dict):
                raise EditError(f'{parent.name} should be a {"list" if is_list else "section"}, but has a value')
            containers.append(container)

        container, key = containers[-1], node.path[-1]
        if value is not NOT_SET:
            if isinstance(container, list) and key == len(container):
                container.append(copy.deepcopy(value))
            else:
                container[key] = copy.deepcopy(value)
            return
        if _get(container, (key,)) is NOT_SET:
            return
        del container[key]
        while len(containers) > 1 and not containers.pop():
            parent = parents[len(containers)]
            if isinstance(parent, Collection):
                # Without it, there would be the default
                is_needed = parent.default not in ([], {})
            else:
                is_needed = self.is_item(parent)
            is_new = _get(self._state.base_data, parent.path) is NOT_SET
            if is_needed or not is_new and not (isinstance(parent, Collection) and parent.is_list):
                break
            del containers[-1][parent.path[-1]]

    def _comment(self, path: NodePath) -> str:
        """
        What is written next to a new value.
        """
        chain = self._chain(path)
        is_field = len(chain) == len(path) + 1 and isinstance(chain[-1], Field)
        in_collection = any(isinstance(node, Collection) for node in chain)
        return chain[-1].description if is_field and not in_collection else ''

    def check(self) -> list[Problem]:
        """
        Everything that the model finds wrong with the text, in the order of its fields.
        """
        problems: list[Problem] = []
        removed: list[NodePath] = []
        data = copy.deepcopy(self._state.data)
        while True:
            try:
                # Validators may change the data
                self.model.from_dict(copy.deepcopy(data))
                break
            except OptionsValidationError as e:
                found = []
                for error in e.errors:
                    # Without the name of the model
                    node = self._node_at(error['loc'].partition('.')[2])
                    # Not what is only missing because it was removed below
                    is_known = any(problem.node.contains(node) for problem in problems)
                    if not is_known and not any(node.path[: len(path)] == path for path in removed):
                        found.append(Problem(node, error['msg'].removeprefix('Value error, ')))
            except ValueError as e:
                found = [Problem(self.root, str(e))]
            problems += found
            # Some checks only run once the others pass, so check again without the invalid values
            paths = [path for problem in found if (path := _remove(data, problem.node.path))]
            if not paths:
                break
            removed += paths
        order = {id(node): i for i, node in enumerate(self.root.walk())}
        return sorted(problems, key=lambda problem: order[id(problem.node)])

    def _node_at(self, location: str) -> Node:
        """
        The innermost node that an error is in, *e.g.* the list for an error in one of its values.
        """
        found = self.root
        for node in self.root.walk():
            name = _join_path(node.location)
            # Compared as text, since keys with dots aren't quoted in it
            if location == name or location.startswith((f'{name}.', f'{name}[')):
                found = max(found, node, key=lambda node: len(_join_path(node.location)))
        return found


def _join_path(path: NodePath) -> str:
    return ''.join(f'[{key}]' if isinstance(key, int) else f'.{key}' for key in path).removeprefix('.')


def _get(data: Any, path: tuple[Any, ...]) -> Any:
    for key in path:
        if isinstance(data, dict) and key in data or isinstance(data, list) and key in range(len(data)):
            data = data[key]
        else:
            return NOT_SET
    return data


def _remove(data: dict[str, Any], path: NodePath) -> NodePath:
    """
    Remove a value from nested dictionaries. For an item of a list, this is the whole list, since the others would
    otherwise move up.

    :return: The path of what was removed. Empty if there was nothing.
    """
    while path and isinstance(path[-1], int):
        path = path[:-1]
    parent = _get(data, path[:-1])
    if not path or not isinstance(parent, dict) or path[-1] not in parent:
        return ()
    del parent[path[-1]]
    return path


def _make_section(
    model: type[Options], path: NodePath, location: NodePath, description: str, hidden: set[str]
) -> Section:
    # Of the model itself: not inherited, which would be that of `Options`
    description = description or inspect.cleandoc(model.__dict__.get('__doc__') or '').partition('\n\n')[0]
    section = Section(path, location, plain_text(description))
    for name, info in model.model_fields.items():
        child_path = (*path, model._toml_key(name, info))
        if not info.exclude and _join_path(child_path) not in hidden:
            section.children.append(_make_node(model, info, child_path, (*location, name), hidden))
    return section


def _make_node(model: type[Options], info: FieldInfo, path: NodePath, location: NodePath, hidden: set[str]) -> Node:
    """
    What a field of a model is in the text, or an item of a collection.
    """
    type_ = _strip_optional(info.annotation)
    if _is_options(type_):
        return _make_section(type_, path, location, info.description or '', hidden)
    if (item_type := _item_type(type_)) is not None:

        def make_item(path: NodePath, location: NodePath) -> Node:
            return _make_node(model, FieldInfo.from_annotation(item_type), path, location, hidden)

        return Collection(
            path,
            location,
            plain_text(info.description or ''),
            is_list=typing.get_origin(type_) is list,
            make_item=make_item,
            type_name=_format_type(info.annotation),
            type_note=', '.join(_describe_constraints(info)),
            default=_get_default(model, info),
        )
    return _make_field(model, info, path, location)


def _is_class(type_: Any) -> bool:
    # `dict[str, int]` is one for `isinstance` in Python 3.10, and `Any` since 3.11
    return isinstance(type_, type) and typing.get_origin(type_) is None and type_ is not Any


def _is_options(type_: Any) -> bool:
    return _is_class(type_) and issubclass(type_, Options)


def _item_type(type_: Any) -> Any | None:
    """
    The type of the items of a list or a dictionary, if they can be shown one by one. Lists of plain values can't: they
    are typed in as a whole.
    """
    origin, args = typing.get_origin(type_), typing.get_args(type_)
    if origin not in (list, dict) or origin is dict and args[0] is not str:
        return None
    info = FieldInfo.from_annotation(args[-1])
    item_type = _strip_optional(info.annotation)
    is_table = _is_options(item_type) or typing.get_origin(item_type) is dict and _item_type(item_type) is not None
    if origin is list:
        return args[-1] if is_table else None
    is_editable = is_table or _item_type(item_type) is not None or _describe_type(info)[0] is not FieldKind.OTHER
    return args[-1] if is_editable else None


def _get_default(model: type[Options], info: FieldInfo) -> Any:
    """
    The default as it would be written in the text, or ``NOT_SET``.
    """
    if info.is_required():
        return NOT_SET
    default = info.get_default(call_default_factory=True, validated_data={})
    if default is None:
        return None
    item = model._value_to_toml(default, field=info)
    return NOT_SET if item is _TOML_SKIP else _unwrap(item)


def _describe_constraints(info: FieldInfo) -> list[str]:
    return [
        text.format(value)
        for constraint in info.metadata
        for name, text in _CONSTRAINTS.items()
        if (value := getattr(constraint, name, None)) is not None
    ]


def _make_field(model: type[Options], info: FieldInfo, path: NodePath, location: NodePath) -> Field:
    kind, type_, choices = _describe_type(info)
    notes = []
    if kind is FieldKind.LIST:
        notes.append('separated by commas')
    elif kind is FieldKind.OTHER:
        notes.append('can only be changed in a text editor')
    if type_ is FilePermissions:
        notes.append('octal, e.g. 750')
    return Field(
        path,
        location,
        plain_text(info.description or ''),
        kind=kind,
        type_name=_format_type(info.annotation),
        type_note=', '.join([*notes, *_describe_constraints(info)]),
        default=_get_default(model, info),
        choices=choices,
        value_type=type_,
        is_optional=type(None) in typing.get_args(info.annotation),
    )


def _describe_type(info: FieldInfo) -> tuple[FieldKind, Any, list[Any]]:
    """
    How the value of a field is given, its type (of the items, for a list), and the values to choose from.
    """
    type_ = _strip_optional(info.annotation)
    origin, args = typing.get_origin(type_), typing.get_args(type_)
    if origin in (list, set, frozenset, tuple):
        items = {arg for arg in args if arg is not Ellipsis}
        item_type = items.pop() if len(items) == 1 else None
        if _is_class(item_type) and item_type is not bool and not issubclass(item_type, (Options, dict, list)):
            return FieldKind.LIST, item_type, []
        return FieldKind.OTHER, type_, []
    if type_ is bool:
        return FieldKind.CHOICE, bool, [True, False]
    if origin is typing.Literal:
        return FieldKind.CHOICE, type_, list(args)
    if not _is_class(type_) or issubclass(type_, (dict, list, set, frozenset, tuple)):
        return FieldKind.OTHER, type_, []
    for validator in _schema_extra(info).get(VALIDATORS_TAG, []):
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
