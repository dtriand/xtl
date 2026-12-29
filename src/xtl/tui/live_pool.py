import asyncio
from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Any, Literal, Type, Union, TYPE_CHECKING, Iterable

import rich.console
import rich.logging
import rich.panel
import rich.progress
import rich.segment
import rich.text
import rich.theme
from typer import BadParameter

from xtl.jobs.logging import JobFileHandlerConfig, LoggerConfig
from xtl.jobs.pools import PoolProtocol, JobPool, BasePool, PoolType
from xtl.jobs.results import JobStatus
from xtl.shared.cli.logging import current_log
from xtl_core.system.compatibility.py310 import Self
from xtl.tui.highlighters import JobHighlighter, PoolHighlighter
from xtl.tui.live import SteadyLive
from xtl.tui.logging.handlers import BufferingHandler
from xtl.tui.renderers import LogRenderer
from xtl.tui.progress import ProgressBar
from xtl.tui.styles import JOB_STYLES

if TYPE_CHECKING:
    from xtl.jobs import Job, JobConfig
    from xtl.tui.console import ConsoleIO


class JobOverviewColumn(rich.progress.ProgressColumn):
    def __init__(self, sep: str = '/'):
        super().__init__()
        self._sep = sep

    def render(self, task: rich.progress.Task) -> rich.console.RenderableType:
        fmt = ','
        completed = int(task.completed)
        total = f'{int(task.total):{fmt}}' if task.total is not None else '?'

        success = int(task.fields.get('success', 0))
        failed = int(task.fields.get('failed', 0))
        running = int(task.fields.get('running', 0))
        text = f'[dim]({running:{fmt}} running)[/dim] ' if running else ''
        if (success + failed != completed) or (completed == 0):
            # Assume the fields are not getting updated properly
            text += f'[dim]{completed}{self._sep}{total}[/dim]'
        else:
            if success:
                text += f'[green]{success:{fmt}}[/green][dim]{self._sep}[/dim]'
            if failed:
                text += f'[red]{failed:{fmt}}[/red][dim]{self._sep}[/dim]'
            text += f'[dim]{total}[/dim]'

        return rich.text.Text.from_markup(text)


class PoolProgress(ProgressBar):
    def __init__(self, *, console: 'ConsoleIO', pool: BasePool) -> None:
        """
        A progress bar of a pool's jobs, drawn from the pool's job counts each time it is rendered.

        :param console: The console to render the bar in.
        :param pool: The pool whose jobs to show.
        """
        # Setting transient=False, since it's managed by the Live instance
        super().__init__(console=console, transient=False)
        self._pool = pool

        # Expand the BarColumn to the console width
        col: rich.progress.BarColumn = self.columns[2]  # type: ignore
        if isinstance(col, rich.progress.BarColumn):
            col.bar_width = self._console.width

        # Create single task
        self._job_task = self.add_task(
            name='jobs',
            description='Waiting for jobs...',
            success=0,
            failed=0,
            running=0,
        )

    @classmethod
    def get_default_columns(cls) -> tuple[rich.progress.ProgressColumn, ...]:
        return (
            rich.progress.SpinnerColumn(),
            rich.progress.TextColumn('[progress.description]{task.description}'),
            rich.progress.BarColumn(),
            rich.progress.TaskProgressColumn(),
            JobOverviewColumn(),
            rich.progress.TimeElapsedColumn(),
        )

    def start(self):
        self._job_task.description = 'Running jobs'
        self._job_task.start()

    def sync(self) -> None:
        """
        Update the bar from the pool's job counts. Called on every render, from the display's thread.
        """
        counts = self._pool.counts()
        failed = counts[JobStatus.FAILED] + counts[JobStatus.CANCELLED]
        self._job_task.update(
            total=sum(counts.values()) or None,
            completed=counts[JobStatus.DONE] + failed,
            success=counts[JobStatus.DONE],
            failed=failed,
            running=counts[JobStatus.RUNNING],
        )

    def __rich__(self):
        self.sync()
        return super().__rich__()

    @property
    def description(self) -> str:
        return self._job_task.description

    @description.setter
    def description(self, description: str) -> None:
        self._job_task.description = description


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
        title: str = None,
        subtitle: str = None,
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
        self._title = title
        self._subtitle = subtitle
        self._lines_below = lines_below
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
        return max(1, min(self.MAX_LINES, self._console.height - self._lines_below - 3))

    def __rich__(self):
        # Otherwise the first message would lose its time if it's the same as that of the last one, drawn before it
        self._renderer.reset_time()
        logs = [self._renderer.render(record) for record in self._handler.tail_records()]

        if not logs:
            logs = [rich.text.Text('Waiting for logs...', style='dim italic', justify='center')]

        return rich.panel.Panel(
            _LastLines(rich.console.Group(*logs), self.max_lines),
            title=self._title,
            border_style='dim',
            subtitle=self._subtitle,  # Updated from LivePool.__aenter__
            subtitle_align='right',
        )

    def replay(self, *, errors_only: bool = False) -> None:
        """
        Print the logs that are still in memory.

        :param errors_only: Print only the errors, of which all are kept.
        """
        records = self._handler._errors if errors_only else self._handler._records
        limit = self._handler._records.maxlen

        if len(records) >= limit and not errors_only:
            self._console.print(
                f'[dim italic]Displaying the latest {limit:,} records[/]', justify='center', highlight=False
            )

        # The command's log has them since they were made
        with self._console.dont_log():
            for record in records:
                log = self._renderer.render(record, time_format='%Y-%m-%d %H:%M:%S,%f')
                self._console.print(log)


class LivePool(PoolProtocol):
    def __init__(
        self,
        console: 'ConsoleIO',
        pool_type: PoolType | None = None,
        max_jobs: int = 1,
        progress: bool = True,
        title: str = 'Job logs',
        print_job_errors: bool = True,
    ) -> None:
        """
        Α job pool with interactive rich elements on the console.

        :param console: The console to render the pool in.
        :param pool_type: The type of the pool to use. If None, a simple pool is created.
        :param max_jobs: The maximum number of jobs to run concurrently in the pool.
        :param progress: Whether or not to display a progress bar.
        :param title: The title of the panel with the jobs' logs.
        :param print_job_errors: Whether to print the errors of failed jobs once the pool has exited. Turn it off if
            the caller reports the failures itself; an exception within the pool context is still reported.
        """
        from xtl import settings

        self._print_job_errors = print_job_errors
        self._console: 'ConsoleIO' = console
        self._theme = rich.theme.Theme(JOB_STYLES)
        self._buffer = BufferingHandler(tail_size=LogPanel.MAX_LINES)

        # Log formatting: names relative to the pool, or the full logger names when debugging
        if settings.jobs.threading_debug:
            log_fmt = '[%(name)s<%(processName)s:%(threadName)s>] %(message)s'
        elif self._console.verbose >= 2:
            log_fmt = '[%(name)s] %(message)s'
        else:
            log_fmt = '[%(job)s] %(message)s'

        # Rich components
        self._log_panel = LogPanel(
            console=self._console, handler=self._buffer, title=title, lines_below=1 if progress else 0, log_fmt=log_fmt
        )
        self._pool = self._create_pool(pool_type, max_jobs)
        self._progress = PoolProgress(console=self._console, pool=self._pool) if progress else None
        self._live: SteadyLive | None = None

        # Loggers
        self._handlers: list[logging.Handler] = []  # The same, for the pool and the root logger
        self._root_handlers: list[logging.Handler] | None = None  # Managed by _install_buffer and _remove_buffer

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
        from xtl import settings

        # Update the console theme
        self._console.push_theme(self._theme)

        # Create renderables
        components: list[Any] = [self._log_panel]
        if self._progress:
            components.append(self._progress)

        renderable = rich.console.Group(*components)

        # Create Live instance and start
        live = SteadyLive(
            renderable=renderable, console=self._console, refresh_per_second=settings.cli.max_fps, transient=True
        )
        self._live = live
        live.start()

        # Install special buffer handler for redirecting logs
        self._install_buffer()

        # Enter the actual pool; if it can't start, undo the display, the buffer and the theme
        try:
            await self._pool.__aenter__()
        except BaseException:
            live.stop()
            self._remove_buffer()
            self._console.pop_theme()
            raise

        # Resources allocation
        #  NB: This is only available from within the pool context
        rc = self._pool.resources
        if rc is not None and self._console.verbose >= 1:
            subtitle = f'J:{rc.jobs}|T:{rc.threads}|P:{rc.processes}'
            self._log_panel._subtitle = subtitle

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # Check if the exit was caused by Ctrl+C
        interrupted = bool(exc_type and issubclass(exc_type, (KeyboardInterrupt, asyncio.CancelledError)))

        suppressed = False
        try:
            # The pool stops its running jobs, which can take a while: say so at once, and keep the display up
            #  meanwhile, with the jobs' messages
            if interrupted:
                self._console.print('Ctrl+C received: stopping the running jobs...', style='yellow')
            if exc_val and self._progress:
                self._progress.description = 'Cancelling jobs'

            # Let the pool exit, then stop rich.Live and clear output
            try:
                suppressed = await self._pool.__aexit__(exc_type, exc_val, exc_tb)
            finally:
                if live := self._live:
                    live.stop()

            # Print the errors of the jobs, once these have stopped, so that nothing else competes for the console.
            #  Within another live display (an outer pool's), all logs are written to a file instead, since they would
            #  scroll that display away
            job_errors = self._print_job_errors and self._pool.counts()[JobStatus.FAILED] > 0
            if exc_val or job_errors:
                self._console.print('An error occurred while executing jobs', style='red')
                if self._console.is_live:
                    self._write_logs()
                elif not interrupted:
                    self._print_errors()
        finally:
            # Empty the handler's buffer
            self._buffer.clear()

            # Detach the buffer and give the root logger back its handlers
            self._remove_buffer()

            # Remove console theme
            self._console.pop_theme()

        # Inform about manual interruption
        if interrupted:
            self._console.print('User cancelled the job execution.', style='yellow')
            return False  # never suppress Ctrl+C/cancel

        return suppressed

    def _install_buffer(self) -> None:
        """
        Collect the records of the pool, its jobs and their steps in the buffer, and, for as long as the live
        display runs, also the records that reach the root logger (e.g. warnings from libraries), in place of the
        root's own handlers, which would print over the display. The command's log, if it has one, gets the same.
        """
        self._handlers = [self._buffer]
        if (log := current_log()) is not None:
            handler = logging.StreamHandler(log)
            handler.setFormatter(logging.Formatter(self._LOG_FILE_FORMAT))
            self._handlers.append(handler)

        root = logging.getLogger()
        self._root_handlers = list(root.handlers)
        for handler in self._root_handlers:
            root.removeHandler(handler)
        for handler in self._handlers:
            self._pool.add_handler(handler)
            root.addHandler(handler)

    def _remove_buffer(self) -> None:
        """
        Undo :meth:`_install_buffer`: detach the buffer, and give the root logger back its handlers, in their order.
        """
        root = logging.getLogger()
        for handler in self._handlers:
            self._pool.remove_handler(handler)
            root.removeHandler(handler)
        self._handlers = []
        if self._root_handlers is not None:
            for handler in self._root_handlers:
                root.addHandler(handler)
            self._root_handlers = None

    def _print_errors(self) -> None:
        """
        Print the errors in the logs to the console, and where the rest of the logs is.
        """
        from xtl import settings

        self._log_panel.replay(errors_only=True)
        if settings.cli.job_logs and self._pool.counts()[JobStatus.FAILED]:
            self._console.print('The full log of a job is in xtl.log, in its directory', style='dim')

    _LOG_FILE_FORMAT = '%(asctime)s %(levelname)-8s [%(name)s] %(message)s'
    """
    How :meth:`_write_logs` and the command's log write each record: plain text, one line per record (and its
    traceback, if any).
    """

    def _write_logs(self) -> Path | None:
        """
        Write all logs to a file in the working directory, ``xtl-<title>-<date>-<time>-<pool id>.log``, and say where
        on the console.

        :return: The file, or None if there were no records.
        """
        if not self._buffer.has_records:
            return None

        title = re.sub(r'[^0-9A-Za-z]+', '_', self._log_panel._title or '').strip('_').lower() or 'pool'
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        path = Path.cwd() / f'xtl-{title}-{stamp}-{self._pool.pool_id}.log'
        formatter = logging.Formatter(self._LOG_FILE_FORMAT)
        records = self._buffer._records
        with path.open('w', encoding='utf-8') as file:
            if len(records) >= records.maxlen:
                file.write(f'(The latest {records.maxlen:,} records)\n')
            for record in records:
                file.write(formatter.format(record) + '\n')
        self._console.print_plain(f'Job logs written to {path}', style='red')
        return path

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

        # Start progress bar
        if self._progress:
            self._progress.start()

        return await self._pool.launch(mode)

    def get_lock(self, name: str | None = None):
        return self._pool.get_lock(name)

    def get_queue(self, name: str, maxsize: int = 0):
        return self._pool.get_queue(name, maxsize=maxsize)

    def get_state(self, name: str):
        return self._pool.get_state(name)
