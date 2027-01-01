"""
The live display that the pools of a console share.
"""

from dataclasses import dataclass
import logging
import threading
from typing import TYPE_CHECKING

import rich.console

from xtl.jobs.logging import JobNameFilter
from xtl.shared.cli.logging import current_log
from xtl.tui.live import SteadyLive
from xtl.tui.pools.logs import BufferingHandler, LogPanel
from xtl.tui.pools.progress import PoolProgress

if TYPE_CHECKING:
    from xtl.tui.console import ConsoleIO
    from xtl.tui.pools.live_pool import LivePool


@dataclass(frozen=True)
class PoolReport:
    """
    What went wrong in a pool.
    """

    pool_id: str
    label: str
    """Of the pool, if it has one of its own"""
    failed: int
    """How many of its jobs have failed"""
    total: int
    has_error: bool
    """Whether something else than a job has failed"""


class _PoolHandler(logging.Handler):
    """
    Passes the records of a pool on to the display, marked with the pool.
    """

    def __init__(self, buffer: BufferingHandler, pool_id: str) -> None:
        super().__init__()
        self._buffer = buffer
        self._pool_id = pool_id

    def emit(self, record: logging.LogRecord) -> None:
        record.live_pool = self._pool_id
        self._buffer.handle(record)


class PoolDisplay:
    """
    What the pools of a console are shown in while they run: a panel with the latest messages of all, and a progress
    bar for each. The first pool opens it, and the last one to leave closes it, whichever that is.

    For as long as it is open, it also gets the records that reach the root logger (*e.g.* warnings from libraries), in
    place of the root's own handlers, which would print over the display. The command's log, if it has one, gets
    everything too.
    """

    LOG_FILE_FORMAT = '%(asctime)s %(levelname)-8s [%(name)s] %(message)s'
    """How the command's log gets each record: plain text, one line per record (and its traceback, if any)"""

    # Pools can run in several threads
    _lock = threading.RLock()

    def __init__(self, console: 'ConsoleIO') -> None:
        """
        :param console: The console to render the display in.
        """
        from xtl import settings

        self._console = console
        self.buffer = BufferingHandler(tail_size=LogPanel.MAX_LINES)
        """The latest messages, and all errors"""

        # Log formatting: names relative to the pool, or the full logger names when debugging
        if settings.jobs.threading_debug:
            name_fmt = '[%(name)s<%(processName)s:%(threadName)s>]'
        elif console.verbose >= 2:
            name_fmt = '[%(name)s]'
        else:
            name_fmt = '[%(job)s]'
        self.log_panel = LogPanel(console=console, handler=self.buffer, name_fmt=name_fmt)
        self.live = SteadyLive(self, console=console, refresh_per_second=settings.cli.max_fps, transient=True)

        self._pools: dict[str, 'LivePool'] = {}
        self._labels: dict[str, str] = {}  # Of pools with one of their own, also once they have left
        self._is_shared = False
        self._reports: list[PoolReport] = []
        self.is_interrupted = False
        """Whether a pool has said that it is stopping its jobs"""
        self._handlers: dict[str | None, list[logging.Handler]] = {}  # Of each pool, and None for the root logger's
        self._root_handlers: list[logging.Handler] = []  # The root logger's own ones, while the display is open

    @classmethod
    def join(cls, pool: 'LivePool') -> 'PoolDisplay':
        """
        Show a pool in the display of its console, which is opened if there is none.

        :param pool: The pool.
        """
        console = pool._console
        with cls._lock:
            display = console._pool_display
            if display is None:
                display = cls(console)
                display._open()
                console._pool_display = display
            display._add(pool)
            return display

    def leave(self, pool: 'LivePool', report: PoolReport | None = None) -> bool:
        """
        Remove a pool. If it was the last one, close the display, and print what went wrong in all pools.

        :param pool: The pool.
        :param report: What went wrong in it, if anything.
        :return: Whether the display is closed now.
        """
        with self._lock:
            pool_id = pool._pool.pool_id
            del self._pools[pool_id]
            self._update_lines()
            for handler in self._handlers.pop(pool_id):
                pool._pool.remove_handler(handler)
            if report is not None:
                self._reports.append(report)
            if self._pools:
                return False

            self._console._pool_display = None
            try:
                self.live.stop()
                self._print_reports()
            finally:
                self._close()
            return True

    def get_prefix(self, label: str) -> str:
        """
        What a line about a pool starts with: its label, if it has one and shares the display with other pools.

        :param label: The label of the pool.
        """
        return f'{label}: ' if label and self._is_shared else ''

    def _open(self) -> None:
        self.live.start()

        root = logging.getLogger()
        self._root_handlers = list(root.handlers)
        for handler in self._root_handlers:
            root.removeHandler(handler)
        self._handlers[None] = self._make_handlers(self.buffer)
        for handler in self._handlers[None]:
            # For the format: these have no pool that their names would be relative to
            handler.addFilter(JobNameFilter(base=''))
            # As for the pools
            handler.setLevel(logging.DEBUG if self._console.debug else logging.INFO)
            root.addHandler(handler)

    def _close(self) -> None:
        """
        Undo :meth:`_open`, and give the root logger back its handlers, in their order.
        """
        root = logging.getLogger()
        for handler in self._handlers.pop(None):
            root.removeHandler(handler)
            handler.filters.clear()
        for handler in self._root_handlers:
            root.addHandler(handler)
        self._root_handlers = []
        self.buffer.clear()

    @classmethod
    def _make_handlers(cls, handler: logging.Handler) -> list[logging.Handler]:
        """
        A handler for the display, and one for the command's log, if it has one.
        """
        handlers = [handler]
        if (log := current_log()) is not None:
            log_handler = logging.StreamHandler(log)
            log_handler.setFormatter(logging.Formatter(cls.LOG_FILE_FORMAT))
            handlers.append(log_handler)
        return handlers

    def _add(self, pool: 'LivePool') -> None:
        pool_id = pool._pool.pool_id
        self._pools[pool_id] = pool
        if pool._own_label:
            self._labels[pool_id] = pool._own_label
        self._update_lines()

        # From the second pool on, also once it has left: the messages stay the same
        self._is_shared = self._is_shared or len(self._pools) > 1
        if self._is_shared:
            self.log_panel.pool_labels = self._labels
        else:
            self.log_panel.title = pool._title

        # NB: Each pool has its own: they name the jobs relative to the pool
        self._handlers[pool_id] = self._make_handlers(_PoolHandler(self.buffer, pool_id))
        for handler in self._handlers[pool_id]:
            pool._pool.add_handler(handler)

    def _update_lines(self) -> None:
        self.log_panel.lines_below = sum(pool._progress is not None for pool in self._pools.values())

    def __rich__(self) -> rich.console.RenderableType:
        bars = [(pool._label, pool._progress) for pool in list(self._pools.values()) if pool._progress is not None]
        if not bars:
            return self.log_panel
        return rich.console.Group(self.log_panel, PoolProgress.make_table(bars))

    def _print_reports(self) -> None:
        """
        Print how many jobs have failed, and how to see their errors in the command's log. Without one, print the errors.
        All of it goes to stderr, since another program may read the output.
        """
        from xtl import settings

        if not self._reports:
            return

        # Pools with the same label together, e.g. those that were opened in a loop
        jobs: dict[str, tuple[int, int]] = {}
        for report in self._reports:
            failed, total = jobs.get(report.label, (0, 0))
            jobs[report.label] = (failed + report.failed, total + report.total)
        for label, (failed, total) in jobs.items():
            if failed:
                self._console.print_plain(
                    f'{self.get_prefix(label)}{failed:,} of {total:,} jobs failed', style='error', stderr=True
                )
        if any(report.has_error for report in self._reports):
            self._console.print('An error occurred while executing jobs', style='error', stderr=True)

        if (log := current_log()) is not None:
            # The log doesn't need to say it
            with self._console.dont_log():
                self._console.print_plain('To see the errors:', stderr=True)
                self._console.print_plain(f'  {log.show_command("--errors")}', stderr=True)
            return
        # Those of the root logger can be of any pool
        reported = {None, *(report.pool_id for report in self._reports)}
        self.log_panel.replay(r for r in self.buffer.errors() if getattr(r, 'live_pool', None) in reported)
        if settings.cli.job_logs and any(failed for failed, _ in jobs.values()):
            self._console.print('The full log of a job is in xtl.log, in its directory', style='muted', stderr=True)
