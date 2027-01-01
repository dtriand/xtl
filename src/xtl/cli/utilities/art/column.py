"""
Puts a picture on the left of what is printed.
"""

from collections.abc import Iterator

from rich.console import Console, ConsoleOptions, ConsoleRenderable, RenderHook
from rich.segment import Segment
from rich.style import Style
from rich.text import Text

_LEFT, _RIGHT = 1, 2
"""The columns on both sides of the picture"""


class PictureColumn(RenderHook):
    """
    A picture in a column of its own, on the left of the text. Adds a line of the picture to each line that a console
    prints, which has less space for its text then. It can be given to more than one console with
    ``console.push_render_hook()``, and continues where the one before has stopped.
    """

    def __init__(self, lines: list[Text]) -> None:
        """
        :param lines: The lines of the picture.
        """
        self._lines = list(lines)
        self._width = max(line.cell_len for line in lines)

    def process_renderables(self, renderables: list[ConsoleRenderable]) -> list[ConsoleRenderable]:
        return [_WithPicture(self, renderable) for renderable in renderables]

    def finish(self, console: Console) -> None:
        """
        Print what is left of the picture, if the text was shorter.

        :param console: A console with this hook.
        """
        while self._lines:
            console.print()

    def render(self, renderable: ConsoleRenderable, console: Console, options: ConsoleOptions) -> Iterator[Segment]:
        """
        What is printed for something, together with the next lines of the picture.
        """
        margin = _LEFT + self._width + _RIGHT
        for line in console.render_lines(renderable, options.update(width=options.max_width - margin), pad=False):
            if self._lines:
                picture = self._lines.pop(0)
                yield Segment(' ' * _LEFT)
                for segment in console.render_lines(picture, options.update(width=self._width))[0]:
                    # What is printed as a whole in bold, such as the usage, has no effect on the picture
                    yield Segment(segment.text, (segment.style or Style.null()) + Style(bold=False))
                yield Segment(' ' * _RIGHT)
            elif line:
                yield Segment(' ' * margin)
            yield from line
            yield Segment.line()


class _WithPicture:
    def __init__(self, picture: PictureColumn, renderable: ConsoleRenderable) -> None:
        self._picture, self._renderable = picture, renderable

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> Iterator[Segment]:
        return self._picture.render(self._renderable, console, options)
