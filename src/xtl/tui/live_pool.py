import asyncio
from dataclasses import dataclass
import logging
import threading
from typing import Literal, Type, Union, TYPE_CHECKING, Iterable

import rich.console
import rich.logging
import rich.panel
import rich.segment
import rich.table
import rich.text
import rich.theme
from typer import BadParameter

from xtl.jobs.logging import JobFileHandlerConfig, JobNameFilter, LoggerConfig
from xtl.jobs.pools import PoolProtocol, JobPool, BasePool, PoolType
from xtl.jobs.results import JobStatus
from xtl.shared.cli.logging import current_log
from xtl_core.system.compatibility.py310 import Self
from xtl.tui.highlighters import JobHighlighter, PoolHighlighter
from xtl.tui.live import SteadyLive
from xtl.tui.logging.handlers import BufferingHandler
from xtl.tui.renderers import LogRenderer
from xtl.tui.pool_progress import PoolProgress
from xtl.tui.styles import JOB_STYLES

if TYPE_CHECKING:
    from xtl.jobs import Job, JobConfig
    from xtl.tui.console import ConsoleIO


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
        :param kwargs: Arguments of :class:`~xtl.tui.renderers.LogRenderer`.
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
        Print records to the console, with their full time.

        :param records: The records.
        """
        # The command's log has them since they were made
        with self._console.dont_log():
            for record in records:
                self._console.print(self._render(record, time_format='%Y-%m-%d %H:%M:%S,%f'))


@dataclass(frozen=True)
class _PoolReport:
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
            log_fmt = '[%(name)s<%(processName)s:%(threadName)s>] %(message)s'
        elif console.verbose >= 2:
            log_fmt = '[%(name)s] %(message)s'
        else:
            log_fmt = '[%(job)s] %(message)s'
        self.log_panel = LogPanel(console=console, handler=self.buffer, log_fmt=log_fmt)
        self.live = SteadyLive(self, console=console, refresh_per_second=settings.cli.max_fps, transient=True)

        self._pools: dict[str, 'LivePool'] = {}
        self._labels: dict[str, str] = {}  # Of pools with one of their own, also once they have left
        self._is_shared = False
        self._reports: list[_PoolReport] = []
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

    def leave(self, pool: 'LivePool', report: _PoolReport | None = None) -> bool:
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

    def _open(self) -> None:
        self._console.push_theme(rich.theme.Theme(JOB_STYLES))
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
        self._console.pop_theme()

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
                prefix = f'{label}: ' if label and self._is_shared else ''
                self._console.print_plain(f'{prefix}{failed:,} of {total:,} jobs failed', style='red')
        if any(report.has_error for report in self._reports):
            self._console.print('An error occurred while executing jobs', style='red')

        if (log := current_log()) is not None:
            # The log doesn't need to say it
            with self._console.dont_log():
                self._console.print_plain('To see the errors:')
                self._console.print_plain(f'  {log.show_command("--errors")}')
            return
        # Those of the root logger can be of any pool
        reported = {None, *(report.pool_id for report in self._reports)}
        self.log_panel.replay(r for r in self.buffer.errors() if getattr(r, 'live_pool', None) in reported)
        if settings.cli.job_logs and any(failed for failed, _ in jobs.values()):
            self._console.print('The full log of a job is in xtl.log, in its directory', style='dim')


class LivePool(PoolProtocol):
    DEFAULT_LABEL = 'Running'
    """The label of pools that don't have one of their own"""

    def __init__(
        self,
        console: 'ConsoleIO',
        pool_type: PoolType | None = None,
        max_jobs: int = 1,
        progress: bool = True,
        title: str = 'Job logs',
        label: str = DEFAULT_LABEL,
        print_job_errors: bool = True,
    ) -> None:
        """
        A job pool with interactive rich elements on the console. Pools that run at the same time on a console share
        them (see :class:`PoolDisplay`).

        :param console: The console to render the pool in.
        :param pool_type: The type of the pool to use. If None, a simple pool is created.
        :param max_jobs: The maximum number of jobs to run concurrently in the pool.
        :param progress: Whether or not to display a progress bar.
        :param title: The title of the panel with the messages. Pools that share it have that of the first.
        :param label: What this pool does, *e.g.* ``'Merging'``: written at its progress bar and, if several pools share
            the panel, before its messages and at its number of failed jobs. The default one is only at the bar.
        :param print_job_errors: Whether to say that jobs have failed, and where their errors are, once the display is
            closed. The errors themselves are only printed if the command has no log. Turn it off if the caller reports
            the failures itself; an exception within the pool context is still reported.
        """
        self._print_job_errors = print_job_errors
        self._console: 'ConsoleIO' = console
        self._title = title
        self._label = label
        self._pool = self._create_pool(pool_type, max_jobs)
        self._progress = PoolProgress(console=self._console, pool=self._pool) if progress else None
        self._display: PoolDisplay | None = None

    def _create_pool(self, pool_type: PoolType | None = None, max_jobs: int = 1) -> BasePool:
        """
        Create a preconfigured job pool.

        :param pool_type: The type of the pool to use. If None, a simple pool is created.
        :param max_jobs: The maximum number of jobs to run concurrently in the pool.
        """
        from xtl import settings

        logger_config = LoggerConfig(
            level=logging.DEBUG if self._console.debug else logging.INFO, propagate=False, handlers=[]
        )
        if pool_type is None:
            pool_type = JobPool.SIMPLE
        pool_cls = JobPool(pool_type).get()
        pool = pool_cls(max_jobs=max_jobs, logger_config=logger_config)

        # Each job keeps a log file in its directory, which stays if the job fails
        if settings.cli.job_logs:
            pool.add_job_handler(JobFileHandlerConfig(), name='file')
        return pool

    async def __aenter__(self) -> Self:
        self._display = display = PoolDisplay.join(self)

        # Enter the actual pool; if it can't start, undo the display
        try:
            await self._pool.__aenter__()
        except BaseException:
            display.leave(self)
            raise

        # Resources allocation: those of the first pool, since the others can only have a part of them
        #  NB: This is only available from within the pool context
        rc = self._pool.resources
        if rc is not None and self._console.verbose >= 1 and display.log_panel.subtitle is None:
            display.log_panel.subtitle = f'J:{rc.jobs}|T:{rc.threads}|P:{rc.processes}'

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        assert self._display is not None
        # Check if the exit was caused by Ctrl+C
        interrupted = bool(exc_type and issubclass(exc_type, (KeyboardInterrupt, asyncio.CancelledError)))

        # The pool stops its running jobs, which can take a while: say so at once, and keep the display up meanwhile,
        #  with the jobs' messages
        if interrupted and not self._display.is_interrupted:
            self._display.is_interrupted = True
            self._console.print('Ctrl+C received: stopping the running jobs...', style='yellow')
        if exc_val and self._progress:
            self._progress.cancel()

        try:
            suppressed = await self._pool.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            # Once the jobs have stopped, so that nothing else competes for the console
            is_closed = self._display.leave(self, None if interrupted else self._make_report(exc_val))

        # Inform about manual interruption
        if interrupted:
            if is_closed:
                self._console.print('User cancelled the job execution.', style='yellow')
            return False  # never suppress Ctrl+C/cancel

        return suppressed

    @property
    def _own_label(self) -> str:
        """The label, or an empty string for the default one, which doesn't tell pools apart."""
        return '' if self._label == self.DEFAULT_LABEL else self._label

    def _make_report(self, error: BaseException | None) -> _PoolReport | None:
        """
        What went wrong in the pool. None if it's nothing, or if the caller reports it.

        :param error: What was raised within the pool context.
        """
        counts = self._pool.counts()
        failed = counts[JobStatus.FAILED] if self._print_job_errors else 0
        if not failed and error is None:
            return None
        return _PoolReport(
            pool_id=self._pool.pool_id,
            label=self._own_label,
            failed=failed,
            total=sum(counts.values()),
            has_error=error is not None,
        )

    def submit(
        self,
        job_cls: Type['Job'],
        configs: Union['JobConfig', None, Iterable[Union['JobConfig', None]]] = None,
        *,
        job_ids: Iterable[str | None] | None = None,
    ) -> list['Job']:
        """
        Submit one or more jobs to the pool.

        :param job_cls: Job class to submit to.
        :param configs: Job configs to iterate over.
        :param job_ids: Optional, the IDs of the submitted jobs, as for the pool's `submit()`.
        """
        return self._pool.submit(job_cls, configs=configs, job_ids=job_ids)

    async def launch(self, mode: Literal['all', 'stream'] = 'all'):
        """
        Launch the jobs submitted since the last launch, as the pool does; the progress bar follows the pool's job
        status.

        :param mode: Whether to return all results together, in submission order (`'all'`), or yield them as each job
            completes (`'stream'`).
        """
        if mode not in ['all', 'stream']:
            raise BadParameter("`mode` must be one of: 'all', 'stream'")

        if self._progress is None:
            return await self._pool.launch(mode)
        self._progress.start()
        if mode == 'stream':
            return await self._pool.launch(mode)

        # A cancelled launch ends once the first of its jobs has stopped, which can take a while. In a task of its own,
        #  so that the display can say at once that they are being cancelled
        task = asyncio.ensure_future(self._pool.launch(mode))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self._progress.cancel()
            task.cancel()
            await asyncio.wait({task})
            raise

    def get_lock(self, name: str | None = None):
        return self._pool.get_lock(name)

    def get_queue(self, name: str, maxsize: int = 0):
        return self._pool.get_queue(name, maxsize=maxsize)

    def get_state(self, name: str):
        return self._pool.get_state(name)
