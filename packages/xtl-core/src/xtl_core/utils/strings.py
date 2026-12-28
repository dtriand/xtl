"""
Helpers for strings.
"""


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
