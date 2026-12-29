"""
Changes the values in a TOML text, and leaves the rest of it as it is: comments, formatting and order.
"""

from collections.abc import Callable
import re
from typing import Any

import tomlkit
from tomlkit.items import Array, InlineTable, Item

from xtl_core.options.toml import toml_item

_NEW_TABLE = '__new_table__'
"""Marks the headers of new tables until the text is complete"""

_COMMENTS = re.compile(r' # __comments_(\d+)__$')
"""Marks the headers of tables that have comments right above them"""


def update_text(text: str, old: dict[str, Any], new: dict[str, Any], describe: Callable[[tuple[Any, ...]], str]) -> str:
    """
    Change what differs between two sets of values.

    :param text: The text.
    :param old: Its values.
    :param new: The values that it should have.
    :param describe: The description of the value with these keys. It is written as a comment next to a new value, unless
        it is empty.
    :raises ValueError: If that isn't possible.
    """
    error: Exception | None = None
    marked, comments = _mark_comments(text, old)
    # Some tables can't have others in them, e.g. those with dotted keys, but only values
    for is_inline in (False, True):
        document = tomlkit.parse(marked)
        try:
            _update_table(document, old, new, (), describe, is_inline)
            changed = _finish_tables(tomlkit.dumps(document), comments)
            if not text.endswith('\n\n') and changed.endswith('\n\n'):
                # From before the last table, which was removed
                changed = changed.rstrip('\n') + '\n'
            # Tables can be written in many ways, so make sure that this changed the values, and nothing else
            if is_same(tomlkit.parse(changed).unwrap(), new):
                return changed
        except Exception as e:
            # Whatever tomlkit stumbles over
            error = e
    raise ValueError('Not possible because of how the text is written') from error


def to_inline(value: Any) -> str:
    """
    A value as TOML on a single line, also a table.
    """
    return _make_item(value, (), lambda path: '', is_inline=True).as_string()


def is_same(a: Any, b: Any) -> bool:
    """
    Whether two values are written in the same way, unlike ``1`` and ``true``, which are equal in Python.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(is_same(value, b[key]) for key, value in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(map(is_same, a, b))
    # NaN isn't equal to itself
    return a == b or (a != a and b != b)


def align(old: list[Any], new: list[Any]) -> list[tuple[int | None, int | None]]:
    """
    Find which items of a list became which, with as few changes as possible.

    :return: The index of each item in the old and in the new list, in order. One of them is ``None`` for an item that
        was removed or added.
    """
    start, end = 0, 0
    while start < min(len(old), len(new)) and is_same(old[start], new[start]):
        start += 1
    while end < min(len(old), len(new)) - start and is_same(old[-1 - end], new[-1 - end]):
        end += 1
    a, b = old[start : len(old) - end], new[start : len(new) - end]

    # The costs of making the first items of one from those of the other. Adding or removing one costs 1.
    changes = [[_cost(x, y) for y in b] for x in a]
    costs = [[float(i + j) for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            costs[i][j] = min(costs[i - 1][j] + 1, costs[i][j - 1] + 1, costs[i - 1][j - 1] + changes[i - 1][j - 1])

    pairs: list[tuple[int | None, int | None]] = []
    i, j = len(a), len(b)
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + changes[i - 1][j - 1]:
            i, j = i - 1, j - 1
            pairs.append((start + i, start + j))
        elif j and costs[i][j] == costs[i][j - 1] + 1:
            j -= 1
            pairs.append((None, start + j))
        else:
            i -= 1
            pairs.append((start + i, None))
    before: list[tuple[int | None, int | None]] = [(k, k) for k in range(start)]
    after = [(len(old) - k, len(new) - k) for k in range(end, 0, -1)]
    return [*before, *reversed(pairs), *after]


def _cost(a: Any, b: Any) -> float:
    """
    What it costs to change an item into another: less than to replace it, but more than to only add or remove one.
    """
    if is_same(a, b):
        return 0
    if not isinstance(a, dict) or not isinstance(b, dict):
        return 1.9
    keys = a.keys() | b.keys()
    different = [key for key in keys if key not in a or key not in b or not is_same(a[key], b[key])]
    return 1 + 0.9 * len(different) / len(keys)


def _is_table_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, dict) for item in value)


def _update_table(
    table: Any,
    old: dict[str, Any],
    new: dict[str, Any],
    path: tuple[Any, ...],
    describe: Callable[[tuple[Any, ...]], str],
    is_inline: bool,
) -> None:
    is_inline = is_inline or isinstance(table, InlineTable)
    for key in old:
        if key not in new:
            del table[key]
    for key, value in new.items():
        child_path = (*path, key)
        if key in old:
            before = old[key]
            if is_same(before, value):
                continue
            if isinstance(before, dict) and isinstance(value, dict):
                _update_table(table[key], before, value, child_path, describe, is_inline)
                continue
            if _is_table_list(before) and _is_table_list(value):
                _update_list(table[key], before, value, child_path, describe, is_inline)
                continue
            if any(isinstance(item, dict) or _is_table_list(item) for item in (before, value)):
                # Tables come after the values
                del table[key]
        table[key] = _make_item(value, child_path, describe if key not in old else lambda path: '', is_inline)


def _update_list(
    items: Any,
    old: list[Any],
    new: list[Any],
    path: tuple[Any, ...],
    describe: Callable[[tuple[Any, ...]], str],
    is_inline: bool,
) -> None:
    is_inline = is_inline or isinstance(items, Array)
    position = len(old)
    # From the end, so that the positions of the others stay
    for i, j in reversed(align(old, new)):
        if i is None:
            item = _make_item(new[j], (*path, j), describe, is_inline)  # type: ignore[index]
            if position == len(items):
                items.append(item)
            else:
                items.insert(position, item)
            continue
        position = i
        if j is None:
            del items[i]
        elif not is_same(old[i], new[j]):
            _update_table(items[i], old[i], new[j], (*path, j), describe, is_inline)


def _make_item(value: Any, path: tuple[Any, ...], describe: Callable[[tuple[Any, ...]], str], is_inline: bool) -> Item:
    if isinstance(value, dict):
        table = tomlkit.inline_table() if is_inline else tomlkit.table().comment(_NEW_TABLE)
        # Tables come after the values
        for key in sorted(value, key=lambda key: isinstance(value[key], dict) or _is_table_list(value[key])):
            table[key] = _make_item(value[key], (*path, key), describe, is_inline)
        return table
    if _is_table_list(value):
        tables = tomlkit.array() if is_inline else tomlkit.aot()
        for i, item in enumerate(value):
            tables.append(_make_item(item, (*path, i), describe, is_inline))
        return tables
    return toml_item(value, None if is_inline else describe(path))


def _mark_comments(text: str, data: dict[str, Any]) -> tuple[str, list[list[str]]]:
    """
    Replace the comments right above the header of a table by a mark in its line, so that they stay with it, or are
    removed with it. ``tomlkit`` has them in the table before it.

    :param text: The text.
    :param data: Its values.
    :return: The text, and the comments for each mark.
    """
    result: list[str] = []
    comments: list[list[str]] = []
    for line in text.split('\n'):
        if line.lstrip().startswith('['):
            above: list[str] = []
            while result and result[-1].lstrip().startswith('#'):
                above.insert(0, result.pop())
            if above:
                line += f' # __comments_{len(comments)}__'
                comments.append(above)
        result.append(line)
    marked = '\n'.join(result)
    try:
        if is_same(tomlkit.parse(marked).unwrap(), data):
            return marked, comments
    except ValueError:
        pass
    # Not all were headers, but e.g. lines in a text
    return text, []


def _finish_tables(text: str, comments: list[list[str]]) -> str:
    """
    Put an empty line before and after each new table, and replace all marks.

    :param text: The text.
    :param comments: The comments for the marks.
    """
    result: list[str] = []
    is_new = False
    for line in text.split('\n'):
        above: list[str] = []
        if mark := _COMMENTS.search(line):
            line, above = line[: mark.start()], comments[int(mark[1])]
        was_new, is_new = is_new, line.endswith(f'# {_NEW_TABLE}')
        if is_new:
            line = line.removesuffix(f'# {_NEW_TABLE}').rstrip()
        if is_new or was_new and line.lstrip().startswith('['):
            if not any(other.strip() for other in result):
                result.clear()
            elif result[-1].strip():
                result.append('')
        elif was_new:
            # Still in it
            is_new = True
        result += [*above, line]
    return '\n'.join(result)
