"""
The colors of diffs.
"""

from collections.abc import Iterator

_STYLES = {'+': 'success', '-': 'error', '@': 'primary'}


def style_diff(lines: list[str]) -> Iterator[tuple[str, str]]:
    """
    The lines of a unified diff, each with its style: one of :class:`~xtl.tui.styles.Styles`, ``bold``, or none.

    :param lines: The lines, as from :func:`difflib.unified_diff`.
    """
    for i, line in enumerate(lines):
        # The names of the files
        yield line, 'bold' if i < 2 else _STYLES.get(line[:1], '')
