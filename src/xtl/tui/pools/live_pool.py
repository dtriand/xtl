import asyncio
import logging
from typing import Literal, Type, Union, TYPE_CHECKING, Iterable

from typer import BadParameter

from xtl.jobs.logging import JobFileHandlerConfig, LoggerConfig
from xtl.jobs.pools import PoolProtocol, JobPool, BasePool, PoolType
from xtl.jobs.results import JobStatus
from xtl_core.system.compatibility.py310 import Self
from xtl.tui.pools.display import PoolDisplay, PoolReport
from xtl.tui.pools.progress import PoolProgress
from xtl.tui.pools.runs import RunReporter

if TYPE_CHECKING:
    from xtl.jobs import Job, JobConfig
    from xtl.tui.console import ConsoleIO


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
        report_jobs: bool = False,
    ) -> None:
        """
        A job pool with interactive rich elements on the console. Pools that run at the same time on a console share
        them (see :class:`~xtl.tui.pools.display.PoolDisplay`).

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
        :param report_jobs: Whether to print how each job ended, as it ends, and at the end how many ended in which way.
            This goes to stdout, as the output of the command, and has the errors, so ``print_job_errors`` is off then.

        The runs of jobs that are recorded, and keep their directory, are always added to the list of runs of the
        console (see :class:`~xtl.tui.pools.runs.RunList`).
        """
        self._print_job_errors = print_job_errors and not report_jobs
        self._report_jobs = report_jobs
        self._console: 'ConsoleIO' = console
        self._title = title
        self._label = label
        self._pool = self._create_pool(pool_type, max_jobs)
        self._progress = PoolProgress(console=self._console, pool=self._pool) if progress else None
        self._display: PoolDisplay | None = None
        self._reporter = RunReporter(
            console, self._pool, prints=report_jobs, get_prefix=lambda: self._display.get_prefix(self._own_label)
        )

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
            self._console.print('Ctrl+C received: stopping the running jobs...', style='warning')
        if exc_val and self._progress:
            self._progress.cancel()

        try:
            suppressed = await self._pool.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            # Also those that the caller reports itself: they can change the exit code of the command
            self._console.failed_jobs += self._pool.counts()[JobStatus.FAILED]
            self._console.missing_dependencies |= self._pool.missing_dependencies
            # Once the jobs have stopped, so that nothing else competes for the console
            is_closed = self._display.leave(self, None if interrupted else self._make_report(exc_val))

        # Inform about manual interruption
        if interrupted and is_closed:
            self._console.print('User cancelled the job execution.', style='warning')
        self._reporter.finish()
        if is_closed:
            # To stderr if the command didn't ask for it, since another program may read its output
            self._console.run_list.announce(stderr=not self._report_jobs)

        return False if interrupted else suppressed  # never suppress Ctrl+C/cancel

    @property
    def _own_label(self) -> str:
        """The label, or an empty string for the default one, which doesn't tell pools apart."""
        return '' if self._label == self.DEFAULT_LABEL else self._label

    def _make_report(self, error: BaseException | None) -> PoolReport | None:
        """
        What went wrong in the pool. None if it's nothing, or if the caller reports it.

        :param error: What was raised within the pool context.
        """
        counts = self._pool.counts()
        failed = counts[JobStatus.FAILED] if self._print_job_errors else 0
        if not failed and error is None:
            return None
        return PoolReport(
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
        jobs = self._pool.submit(job_cls, configs=configs, job_ids=job_ids)
        self._reporter.add(jobs)
        return jobs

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
