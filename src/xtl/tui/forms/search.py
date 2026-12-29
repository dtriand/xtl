"""
Finds the sections and fields of an :class:`~xtl.tui.forms.document.OptionsDocument`.
"""

from enum import IntEnum
import re
from typing import NamedTuple

from xtl.tui.forms.document import NOT_SET, Field, Node, OptionsDocument, Section, format_value

_SEPARATORS = re.compile(r'[\s._\[\]-]+')
_MAX_STRETCH = 1.5
"""How much longer than what was typed in a name can be that only has the same letters in the same order"""


class MatchKind(IntEnum):
    """
    What was found, from the best to the worst.
    """

    KEY = 0
    """Exactly its key"""

    KEY_START = 1
    KEY_PART = 2
    NAME_PART = 3
    NAME_WORDS = 4
    """The first letters of words in its name, *e.g.* ``depatpath`` for ``dependencies.atsas.path``"""

    VALUE = 5
    DESCRIPTION = 6
    """All words, in the description or also in the name and the value"""

    KEY_LETTERS = 7
    """Letters of its key, with a few left out"""


class Match(NamedTuple):
    """
    A section or field that was found.
    """

    node: Node
    kind: MatchKind

    positions: tuple[int, ...] = ()
    """The letters in its name that were found"""


def find_matches(document: OptionsDocument, query: str) -> list[Match]:
    """
    Search the names, values and descriptions, regardless of case.

    :param document: What to search.
    :param query: What to look for.
    :return: The best matches first, and else in the order of the document.
    """
    query = query.strip().lower()
    if not query:
        return []
    matches = [_match(document, node, query) for node in document.root.walk() if node is not document.root]
    return sorted((match for match in matches if match is not None), key=lambda match: match.kind)


def _match(document: OptionsDocument, node: Node, query: str) -> Match | None:
    name, key = node.name.lower(), node.key.lower()
    key_start = len(name) - len(key)
    in_key, in_name = key.find(query), name.find(query)
    if in_key >= 0:
        kind = MatchKind.KEY if key == query else MatchKind.KEY_START if in_key == 0 else MatchKind.KEY_PART
        return Match(node, kind, _span(key_start + in_key, query))
    if in_name >= 0:
        return Match(node, MatchKind.NAME_PART, _span(in_name, query))

    letters = _SEPARATORS.sub('', query)
    if positions := _find_words(name, letters):
        # Else a section would be found with everything that is in it
        if isinstance(node, Section) or positions[-1] >= key_start:
            return Match(node, MatchKind.NAME_WORDS, positions)

    value = _value_text(document, node).lower()
    if query in value:
        return Match(node, MatchKind.VALUE)
    text = f'{name} {value} {node.description.lower()}'
    if all(word in text for word in query.split()):
        return Match(node, MatchKind.DESCRIPTION)
    if positions := _find_letters(key, letters):
        return Match(node, MatchKind.KEY_LETTERS, tuple(key_start + i for i in positions))
    return None


def _value_text(document: OptionsDocument, node: Node) -> str:
    value = document.current(node) if isinstance(node, Field) else NOT_SET
    # Not the words that are shown when there is none
    return '' if value is NOT_SET or value in ('', [], {}) else format_value(value)


def _span(start: int, query: str) -> tuple[int, ...]:
    return tuple(range(start, start + len(query)))


def _find_words(name: str, letters: str) -> tuple[int, ...]:
    """
    Find letters that each follow the one before, or start a word.
    """
    if not letters:
        return ()
    starts = {i for i in range(len(name)) if i == 0 or _SEPARATORS.fullmatch(name[i - 1])}
    # The ways to find the letters so far, by where the last one is
    found: dict[int, tuple[int, ...]] = {i: (i,) for i in sorted(starts) if name[i] == letters[0]}
    for letter in letters[1:]:
        longer: dict[int, tuple[int, ...]] = {}
        for last, positions in found.items():
            for i in (last + 1, *sorted(start for start in starts if start > last + 1)):
                if i < len(name) and name[i] == letter:
                    longer.setdefault(i, (*positions, i))
        found = longer
    return found[min(found)] if found else ()


def _find_letters(key: str, letters: str) -> tuple[int, ...]:
    """
    Find letters in the same order, close to each other and from the start of a word.
    """
    # Fewer are in nearly every name
    if len(letters) < 4:
        return ()
    for start in (match.start(1) for match in re.finditer(r'(?:^|_)(.)', key)):
        positions: list[int] = []
        for letter in letters:
            i = key.find(letter, positions[-1] + 1 if positions else start)
            if i < 0:
                break
            positions.append(i)
        if len(positions) < len(letters) or positions[0] != start:
            continue
        if positions[-1] + 1 - start <= _MAX_STRETCH * len(letters):
            return tuple(positions)
    return ()
