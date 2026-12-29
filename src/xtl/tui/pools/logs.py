"""
The messages of the jobs in pools: how they are kept, formatted, and shown in a panel.
"""

from collections import deque
from collections.abc import Iterable
from datetime import datetime
import logging
from typing import TYPE_CHECKING

import rich.console
import rich.highlighter
import rich.panel
import rich.segment
import rich.table
import rich.text
import rich.traceback
from rich._log_render import LogRender

if TYPE_CHECKING:
    from xtl.tui.console import ConsoleIO


JOB_STYLES: dict[str, str] = {
    'xtl.jobs.jobs.Job.job_id': 'blue',
    'xtl.jobs.pool.BasePool.pool_id': 'magenta',
}
"""Style for formatting job and pool log messages."""


class JobHighlighter(rich.highlighter.RegexHighlighter):
    """
    Highlighter for xtl.jobs.job.Job loggers.
    """

    base_style = 'xtl.jobs.jobs.Job.'
    highlights = [
        r'(?P<job_id>\[([^\]]+)\])',
    ]

    def highlight(self, text: rich.text.Text) -> None:
        if 'Job' not in text.plain:
            return
        super().highlight(text)


class PoolHighlighter(rich.highlighter.RegexHighlighter):
    """
    Highlighter for xtl.jobs.pools.BasePool loggers.
    """

    base_style = 'xtl.jobs.pool.BasePool.'
    highlights = [
        r'(?P<pool_id>\[([^\]]+)\])',
    ]

    def highlight(self, text: rich.text.Text) -> None:
        if 'Pool' not in text.plain:
            return
        super().highlight(text)


class BufferingHandler(logging.Handler):
    def __init__(self, tail_size: int = 20):
        """
        Keeps the latest records, and all errors.

        :param tail_size: How many of the latest records to keep.
        """
        super().__init__(level=logging.NOTSET)
        self._tail: deque[logging.LogRecord] = deque(maxlen=tail_size)
        # Kept separately, since many later records would push them out of the others
        self._errors: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        record.getMessage()
        if not getattr(record, 'not_live', False):
            self._tail.append(record)
        if record.levelno >= logging.ERROR:
            self._errors.append(record)

    def clear(self) -> None:
        self._tail.clear()
        self._errors.clear()

    def tail_records(self) -> list[logging.LogRecord]:
        """The latest records, without those that aren't for live displays (:data:`~xtl.jobs.logging.NOT_LIVE`)."""
        return list(self._tail)

    def errors(self) -> list[logging.LogRecord]:
        """All records of errors."""
        return list(self._errors)


class LogRenderer:
    def __init__(
        self,
        console: 'ConsoleIO',
        *,
        log_fmt: str = '[%(name)s] %(message)s',
        highlighters: dict[str, rich.highlighter.Highlighter] | None = None,
        **kwargs,
    ) -> None:
        self._console = console
        self._formatter = logging.Formatter(fmt=log_fmt)

        self._highlighters: dict[str, rich.highlighter.Highlighter] = {}
        if highlighters is not None:
            self._highlighters.update(highlighters)

        self._render = LogRender(
            show_time=kwargs.get('show_time', True),
            show_level=kwargs.get('show_level', True),
            show_path=kwargs.get('show_path', False),
            time_format=kwargs.get('time_format', '%X'),
            omit_repeated_times=kwargs.get('omit_repeated_times', True),
            level_width=kwargs.get('level_width', 8),
        )

    def _create_renderables(self, record: logging.LogRecord, pool: str | None = None):
        if record.exc_info:
            # The rich traceback below shows the exception, so the text leaves it out
            plain = logging.makeLogRecord(record.__dict__)
            plain.exc_info, plain.exc_text = None, None
            formatted = self._formatter.format(plain)
        else:
            # Records relayed from worker processes carry their traceback as text only
            formatted = self._formatter.format(record)
        message = rich.text.Text(formatted)

        for highlighter in self._highlighters.values():
            message = highlighter(message)
        if pool:
            message = rich.text.Text.assemble((f'[{pool}]', 'xtl.jobs.pool.BasePool.pool_id'), message)

        renderables: list[rich.console.ConsoleRenderable] = [message]
        if record.exc_info:
            renderables.append(rich.traceback.Traceback.from_exception(*record.exc_info, show_locals=False))

        return renderables

    def _create_level(self, record: logging.LogRecord) -> rich.text.Text:
        return rich.text.Text(
            f'{record.levelname:<{self._render.level_width}}',
            style=f'logging.level.{record.levelname.lower()}',
        )

    def reset_time(self) -> None:
        """
        Show the time of the next record, also if it is the same as that of the last one.
        """
        self._render._last_time = None

    def render(self, record: logging.LogRecord, *, pool: str | None = None, **kwargs) -> rich.table.Table:
        """
        Format a record.

        :param record: The record.
        :param pool: The name of the pool that it is from, to be written before the message.
        :param kwargs: Only ``time_format``, to replace that of the renderer.
        """
        level = self._create_level(record)
        renderables = self._create_renderables(record, pool)
        return self._render(
            console=self._console,
            renderables=renderables,
            log_time=datetime.fromtimestamp(record.created),
            time_format=kwargs.get('time_format', self._render.time_format),
            level=level,
            path=record.pathname if self._render.show_path else None,
            line_no=record.lineno if self._render.show_path else None,
            link_path=record.pathname if self._render.show_path else None,
        )


class _LastLines:
    """
    Only the last lines of something.
    """

    def __init__(self, renderable: rich.console.RenderableType, count: int) -> None:
        self._renderable = renderable
        self._count = count

    def __rich_console__(
        self, console: rich.console.Console, options: rich.console.ConsoleOptions
    ) -> rich.console.RenderResult:
        lines = console.render_lines(self._renderable, options)
        yield rich.segment.SegmentLines(lines[-self._count :], new_lines=True)


class LogPanel:
    MAX_LINES = 20
    """The most lines of messages in the panel, and so also the most messages"""

    def __init__(
        self,
        handler: BufferingHandler,
        console: 'ConsoleIO',
        *,
        title: str | None = None,
        subtitle: str | None = None,
        lines_below: int = 0,
        **kwargs,
    ) -> None:
        """
        A panel with the latest messages, which always fits in the terminal: of long messages, it shows the last lines.

        :param handler: The handler that has the messages.
        :param console: The console to render the panel in.
        :param title: The title of the panel.
        :param subtitle: What is written in its lower border.
        :param lines_below: The lines that the terminal must have left below the panel, *e.g.* for a progress bar.
        :param kwargs: Arguments of :class:`LogRenderer`.
        """
        self._handler = handler
        self._console = console
        self.title = title
        self.subtitle = subtitle
        self.lines_below = lines_below
        self.pool_labels: dict[str, str] = {}
        """The labels of the pools by their ids, written before their messages"""
        self._renderer = LogRenderer(
            console=console,
            log_fmt=kwargs.pop('log_fmt', None),
            highlighters={
                'job': JobHighlighter(),
                'pool': PoolHighlighter(),
            },
            **kwargs,
        )

    @property
    def max_lines(self) -> int:
        """How many lines of messages fit in the terminal, as it is now."""
        # Without the borders, and the line that a live display leaves free
        return max(1, min(self.MAX_LINES, self._console.height - self.lines_below - 3))

    def _render(self, record: logging.LogRecord, **kwargs) -> rich.console.RenderableType:
        return self._renderer.render(record, pool=self.pool_labels.get(getattr(record, 'live_pool', '')), **kwargs)

    def __rich__(self):
        # Otherwise the first message would lose its time if it's the same as that of the last one, drawn before it
        self._renderer.reset_time()
        logs = [self._render(record) for record in self._handler.tail_records()]

        if not logs:
            logs = [rich.text.Text('Waiting for logs...', style='dim italic', justify='center')]

        return rich.panel.Panel(
            _LastLines(rich.console.Group(*logs), self.max_lines),
            title=self.title,
            border_style='dim',
            subtitle=self.subtitle,  # Updated from LivePool.__aenter__
            subtitle_align='right',
        )

    def replay(self, records: Iterable[logging.LogRecord]) -> None:
        """
        Print records to stderr, with their full time.

        :param records: The records.
        """
        # The command's log has them since they were made
        with self._console.dont_log():
            for record in records:
                self._console.print(self._render(record, time_format='%Y-%m-%d %H:%M:%S,%f'), stderr=True)
