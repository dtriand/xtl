"""
Helpers for strings.
"""

import re
from typing import Literal


def shorten(text: str, limit: int = 200) -> str:
    """
    Cut a string to ``limit`` characters, ending with ``...`` if it was cut. For values
    in error messages (e.g. ``shorten(repr(value))``), so that a huge input doesn't end
    up in full in messages and logs.
    """
    return text if len(text) <= limit else f'{text[: limit - 3]}...'


def count_noun(number: int, noun: str, plural: str | None = None) -> str:
    """
    A number with its noun in the right form, e.g. ``1 run`` and ``2 runs``.

    :param number: How many there are.
    :param noun: The noun for one.
    :param plural: The noun for any other number (default: with an ``s`` at the end).
    """
    if number != 1:
        noun = plural if plural is not None else f'{noun}s'
    return f'{number} {noun}'


def format_duration(seconds: float) -> str:
    """
    A duration in its two largest units, e.g. ``1.5 s``, ``22 min 28 s`` or ``27 h 5 min``.

    :param seconds: The duration in seconds.
    """
    if seconds < 59.95:
        return f'{seconds:.1f} s'
    minutes, rest = divmod(round(seconds), 60)
    if minutes < 60:
        return f'{minutes} min {rest} s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours} h {minutes} min'


_SECONDS = {'s': 1, 'min': 60, 'h': 3600, 'd': 86400, 'w': 604800}


def parse_duration(text: str) -> float:
    """
    The seconds in a duration with one unit, as it is typed: ``30min``, ``12h`` or ``1.5 d``.

    :param text: The duration, in ``s``, ``min``, ``h``, ``d`` or ``w``.
    :raises ValueError: If it isn't a duration.
    """
    match = re.fullmatch(rf'([0-9]+(?:\.[0-9]+)?) *({"|".join(_SECONDS)})', text.strip().lower())
    if match is None:
        raise ValueError(f'Not a duration: {text!r} (a number and one of {", ".join(_SECONDS)}, e.g. 12h)')
    return float(match[1]) * _SECONDS[match[2]]


def split_words(text: str) -> list[str]:
    """
    The words of a name in any style (``PascalCase``, ``camelCase``, ``snake_case``, ``kebab-case``) or of plain text,
    as they are written. Anything but letters and digits separates words, and so does a capital after a lowercase letter
    or a digit. Capitals in a row are one word, up to the one that starts the next: ``HTTPServer`` gives ``HTTP`` and
    ``Server``.

    :param text: The name or text.
    """
    text = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', text)
    text = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', text)
    return [word for word in re.split(r'[\W_]+', text) if word]


def change_case(text: str, case: Literal['snake', 'kebab', 'camel', 'pascal']) -> str:
    """
    A name or text in another style, e.g. ``TwoWords`` as ``two_words``. See :func:`split_words` for what counts as a
    word. Acronyms become ordinary words, so they don't survive a round trip: ``HTTPServer`` gives ``http_server``,
    which gives ``HttpServer``.

    :param text: The name or text, in any style.
    :param case: The style: ``snake`` (``two_words``), ``kebab`` (``two-words``), ``camel`` (``twoWords``) or ``pascal``
        (``TwoWords``).
    :raises ValueError: If the style is unknown.
    """
    words = [word.lower() for word in split_words(text)]
    match case:
        case 'snake':
            return '_'.join(words)
        case 'kebab':
            return '-'.join(words)
        case 'camel':
            return ''.join(words[:1] + [word.capitalize() for word in words[1:]])
        case 'pascal':
            return ''.join(word.capitalize() for word in words)
        case _:
            raise ValueError(f'Unknown case: {case!r}')
