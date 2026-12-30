"""
A live display that doesn't flicker.
"""

from collections.abc import Iterable, Iterator
from typing import Any

from rich.console import Console, ConsoleDimensions, ConsoleOptions, ConsoleRenderable, RenderResult
from rich.control import Control
from rich.live import Live
from rich.segment import ControlType, Segment

# Terminals that know these show what is between them at once, the others ignore them. Rich has no control code for
#  them: any will do, since only the text is written.
_BEGIN_UPDATE = Segment('\x1b[?2026h', None, [(ControlType.CARRIAGE_RETURN,)])
_END_UPDATE = Segment('\x1b[?2026l', None, [(ControlType.CARRIAGE_RETURN,)])


class _Segments:
    """
    Segments to be written as they are, whatever the options of the ``print()`` that they are part of.
    """

    def __init__(self, segments: Iterable[Segment]) -> None:
        self._segments = list(segments)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield from self._segments


class SteadyLive(Live):
    """
    A live display of rich's that is written over itself. Rich erases all lines of the display before it writes them
    again, on each refresh, which flickers, the more so the taller the display is.

    It is also never as tall as the terminal, or it couldn't be removed again: the lines at the top are left out, where
    rich leaves out those at the bottom.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        :param args: Arguments of :class:`rich.live.Live`.
        :param kwargs: Keyword arguments of :class:`rich.live.Live`.
        """
        super().__init__(*args, **kwargs)
        # The lines on the screen, and the size of the terminal when they were written. No lines if they aren't known.
        self._frame: list[list[Segment]] | None = None
        self._frame_size: ConsoleDimensions | None = None

    def process_renderables(self, renderables: list[ConsoleRenderable]) -> list[ConsoleRenderable]:
        """
        Add the display to what is printed. Rich calls it for all that the console prints, and for each refresh, which
        prints an empty control code.

        :param renderables: What is printed, above the display.
        """
        if self._alt_screen or not self.console.is_interactive:
            return super().process_renderables(renderables)

        with self._lock:
            options = self.console.options
            size = options.size
            lines = self.console.render_lines(self.renderable, options, pad=False)
            lines = lines[-max(1, size.height - 1) :]

            is_refresh = all(isinstance(renderable, Control) for renderable in renderables)
            is_resized = size != self._frame_size
            if is_refresh and not is_resized and lines == self._frame:
                return renderables

            if is_refresh and not is_resized and self._frame is not None:
                frame = [_Segments(self._overwrite(self._frame, lines, size.width))]
            else:
                # What is printed may be shorter than the lines that it replaces, and a terminal that was resized may
                #  have folded them
                frame = [self._live_render.position_cursor(), *renderables, _Segments(self._write(lines))]

            # What is printed can have a style, which the display then gets too: write it again next time
            self._frame = lines if is_refresh else None
            self._frame_size = size
            # For rich, to erase the display
            self._live_render._shape = Segment.get_shape(lines)

        if self.console.legacy_windows:
            return frame
        return [_Segments([_BEGIN_UPDATE]), *frame, _Segments([_END_UPDATE])]

    @staticmethod
    def _write(lines: list[list[Segment]]) -> Iterator[Segment]:
        """
        Write the lines, and leave the cursor in the last one.
        """
        for i, line in enumerate(lines):
            if i:
                yield Segment.line()
            yield from line

    @staticmethod
    def _overwrite(old: list[list[Segment]], new: list[list[Segment]], width: int) -> Iterator[Segment]:
        """
        Write lines over others, and leave the cursor in the last one.

        :param old: The lines on the screen, with the cursor in the last one.
        :param new: The lines to write.
        :param width: The width of the terminal.
        """

        def control(*codes: Any) -> Segment:
            return Control(*codes).segment

        up = (ControlType.CURSOR_UP, 1)
        yield control(ControlType.CARRIAGE_RETURN, *[up] * (len(old) - 1))
        for i, line in enumerate(new):
            if i:
                yield Segment.line()
            yield from line
            # NB: After a full line, the cursor is still on its last character, which would be erased
            if Segment.get_line_length(line) < width:
                yield control((ControlType.ERASE_IN_LINE, 0))
        if (extra := len(old) - len(new)) > 0:
            for _ in range(extra):
                yield Segment.line()
                yield control((ControlType.ERASE_IN_LINE, 2))
            yield control(*[up] * extra)
