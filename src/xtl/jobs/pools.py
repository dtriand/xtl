from __future__ import annotations

import abc
import asyncio
import contextlib
import copy
import logging
import multiprocessing
import pickle
import re
import threading
import traceback
from concurrent.futures import Executor, Future, ThreadPoolExecutor, ProcessPoolExecutor
from typing import Any, AsyncIterator, Literal, overload, Type, Iterable, Protocol, Union, runtime_checkable

from xtl import settings
from xtl_core.system.compatibility.py310 import Self, StrEnum
from xtl.jobs.config import JobConfig
from xtl.jobs.jobs import HOUSEKEEPING_LOCK, Job
from xtl.jobs.dependencies import ensure_dependencies
from xtl.jobs.exceptions import DependencyError, WorkerError
from xtl.jobs.results import JobResults, JobStatus, SteppedJobResults
from xtl.jobs.logging import (
    HandlerConfig,
    JobNameFilter,
    LoggerConfig,
    RelayHandler,
    _remove_xtl_handlers,
    clear_default_level,
    get_logger_config,
    pass_through,
    set_default_level,
    register_pool_class,
)
from xtl.jobs.ipc import (
    IPCBackend,
    IPCHandle,
    IPCHandleNames,
    IPCLock,
    IPCQueue,
    IPCState,
    AsyncIPCBackend,
    ThreadedIPCBackend,
    ProcessIPCBackend,
)
from xtl.jobs.ipc.processes import ignore_interrupts, shielded_context
from xtl.jobs.resources import CURRENT_LEASE, Resources, ResourcesLease, ResourceManager, get_rc_manager
from xtl.jobs.submissions import JobSubmission
from xtl.math.uuid import UUIDFactory


__all__ = [
    'PoolProtocol',
    'JobPool',
    'BasePool',
    'SimplePool',
    'AsyncPool',
    'ThreadedPool',
    'MultiprocessPool',
    'PoolType',
]


uuid = UUIDFactory()


def _dependency_errors(jobs: list[Job]) -> dict[str, Exception]:
    """
    Check the dependencies of jobs, each on the compute site and in the shell that it would run them (see
    :meth:`BasePool._check_dependencies`).

    :return: The errors of the jobs that can't run, by job id.
    """
    errors = {}
    for job in jobs:
        dependencies = job.dependencies()
        if not dependencies:
            continue
        try:
            site, shell = job._select_site_and_shell()
            ensure_dependencies(dependencies, site, shell, programs=job.programs())
        except (DependencyError, ValueError) as error:
            errors[job.job_id] = error
    return errors


class JobPool(StrEnum):
    """
    Enum for available job pools.
    """

    SIMPLE = 'simple'
    ASYNC = 'async'
    THREADS = 'threads'
    PROCESSES = 'processes'

    def get(self) -> Type[BasePool]:
        """
        Get the class of the requested job pool.
        """
        if self == JobPool.SIMPLE:
            return SimplePool
        if self == JobPool.ASYNC:
            return AsyncPool
        if self == JobPool.THREADS:
            return ThreadedPool
        if self == JobPool.PROCESSES:
            return MultiprocessPool
        raise ValueError(f'Unsupported {JobPool.__name__} type: {self!r}')


PoolType = Union[JobPool, Literal['simple', 'async', 'threads', 'processes']]
"""A pool type, as a :class:`JobPool` or its value. The strings match the members of :class:`JobPool` (tested)."""


@runtime_checkable
class PoolProtocol(Protocol):
    """
    Protocol for pools.
    """

    def get_lock(self, name: str | None = None) -> IPCLock: ...
    def get_queue(self, name: str) -> IPCQueue: ...
    def get_state(self, name: str) -> IPCState: ...

    @property
    def pool_id(self) -> str: ...


def _get_job_logger(name: str) -> logging.Logger:
    """
    Get the logger of a job in a worker, from the logging manager rather than ``logging.getLogger``, which a worker
    started with fork may inherit patched by the application (e.g. to give every logger its own handler).

    :param name: The full name of the job's logger.
    """
    return logging.Logger.manager.getLogger(name)


def _round_trips(obj: Any) -> bool:
    """
    Whether an object survives pickling, there and back.
    """
    try:
        pickle.loads(pickle.dumps(obj))
    except Exception:
        return False
    return True


def _worker_error(error: BaseException) -> WorkerError:
    """
    A :class:`WorkerError` in place of an error that doesn't survive pickling, with its type, text and traceback.
    """
    error_type = f'{type(error).__module__}.{type(error).__qualname__}'
    text = ''.join(traceback.format_exception(type(error), error, error.__traceback__))
    return WorkerError(str(error), error_type=error_type, traceback=text)


def _picklable_results(results: JobResults | None, logger: logging.Logger) -> JobResults | None:
    """
    The results of a job in a worker process, made fit to go back to the parent: an error that doesn't survive pickling
    becomes a :class:`WorkerError`, and data that doesn't is dropped, which fails the job. A stepped job's steps are
    checked the same way.

    :param results: The job's results.
    :param logger: The job's logger, for a warning about each replacement.
    """
    if results is None or _round_trips(results):
        return results

    fixed = copy.copy(results)
    if isinstance(fixed, SteppedJobResults):
        fixed.steps = {name: _picklable_results(step, logger) for name, step in fixed.steps.items()}
    if fixed.error is not None and not _round_trips(fixed.error):
        logger.warning(
            "The job's error (%s) can't be sent back from its worker process; it is replaced by a %s",
            type(fixed.error).__name__,
            WorkerError.__name__,
        )
        fixed.error = _worker_error(fixed.error)
    if not _round_trips(fixed.data):
        message = f"The job's data ({type(fixed.data).__name__}) can't be sent back from its worker process; dropped"
        logger.error(message)
        fixed.data = None
        if fixed.error is None:
            fixed.error = WorkerError(message)
    if not _round_trips(fixed):
        # E.g. a field added by a subclass of the results
        message = f"The job's results ({type(results).__name__}) can't be sent back from its worker process"
        logger.error(message)
        fixed = JobResults(job_id=results.job_id, error=WorkerError(message), job_directory=results.job_directory)
    return fixed


_CANCEL_STATE = '_xtl_cancel'
"""Name of the shared state where a pool flags the jobs it cancels in its workers, by job id, with the reason."""

_CANCEL_POLL = 0.25
"""Seconds between two looks of a worker at its job's cancel flag."""


async def _run_watched(job: Job, ipc: IPCBackend | None) -> JobResults | None:
    """
    Run a job in a worker thread or process, and cancel it once its pool flags it as cancelled: a cancellation in the
    pool can't reach the worker's event loop otherwise. The worker looks at the flag every :data:`_CANCEL_POLL`
    seconds, as long as the job gives its event loop a chance; a job that blocks it isn't cancelled (see
    :attr:`BasePool._CANCEL_GRACE`).

    :param job: The job, rebuilt in the worker.
    :param ipc: The worker's view of the pool's IPC backend, with the cancel flags.
    """
    run = asyncio.ensure_future(job.run())
    try:
        flags = ipc.get_state(_CANCEL_STATE) if ipc is not None else None
    except KeyError:
        flags = None
    if flags is None:
        return await run

    async def watch() -> None:
        try:
            while job.job_id not in flags:
                await asyncio.sleep(_CANCEL_POLL)
            reason = flags[job.job_id]
        except Exception:
            # E.g. the pool's manager is gone; nothing to watch any more
            return
        job.logger.warning('Cancellation received, stopping')
        run.cancel(reason or None)

    watcher = asyncio.ensure_future(watch())
    try:
        return await run
    finally:
        watcher.cancel()


class BasePool(PoolProtocol, abc.ABC):
    _logging_level = logging.INFO
    """Default logging level for the pool's logger configuration. Setting after initialization has no effect"""

    _executor_cls: Executor | None = None
    """The executor class to use for this pool. If None, the pool does not use an executor and runs jobs in the
    main thread."""

    _ipc_cls: type[IPCBackend]
    """The IPCBackend class to use for this pool."""

    _CANCEL_GRACE: float = 15.0
    """Seconds that a pool with workers waits, on exit, for its cancelled jobs to stop: a batch job takes up to 10 s to
    stop its programs. A process pool then ends the workers that are still busy; a thread pool can only wait."""

    def __init__(
        self,
        name: str | None = None,
        max_jobs: int = 1,
        logger_config: LoggerConfig = None,
        resources: Resources | None = None,
        resources_manager: ResourceManager | None = None,
        parent_logger: logging.Logger | None = None,
        **kwargs,
    ):
        """
        Abstract base class for job pools.

        The pool's logger is the root of a tree: the jobs' loggers are its children (``<pool logger>.<job_id>``), and
        steps hang under their job. Jobs' loggers have no handlers and propagate, so that the pool's handlers get every
        record. The pool's logger doesn't propagate further.

        :param name: Optional name for pool; it can't contain dots or #
        :param max_jobs: The maximum number of concurrent jobs to run. This is capped by the available quota
            (default: 1).
        :param logger_config: Optional configuration for the pool's logger.
        :param resources: Optional resources to request for this pool. This is capped by the available quota
            (default: None, get all available)
        :param resources_manager: Optional ResourceManager to use for resource allocation. If not provided, the default
            global ResourceManager will be used.
        :param parent_logger: Optional, the logger of the job that creates this pool. The pool's logger then hangs
            under it and passes its records up, with no handlers of its own, unless a `logger_config` is passed.
        :param kwargs: Additional keyword arguments.
        :raises ValueError: If an invalid `max_jobs` is provided, or if `name` contains dots or #
        :raises TypeError: If `logger_config` is not of the correct type
        """
        if max_jobs < 1:
            raise ValueError(f'`max_jobs` must be at least 1, got {max_jobs}')
        if logger_config and not isinstance(logger_config, LoggerConfig):
            raise TypeError(
                f'Expected a {LoggerConfig.__name__} instance for `logger_config`, got {type(logger_config).__name__}'
            )

        if name is not None and ('.' in str(name) or '#' in str(name)):
            raise ValueError(f'Pool names cannot contain dots or #, got {name!r}')

        # Set up pool_id and name
        self._pool_id = uuid.random(settings.jobs.job_digits)
        self._name = name

        # Configure logger for this pool
        #  NB: A named pool's logger is `<Cls>|<name>#<pool_id>`, an unnamed one's `<Cls>#<pool_id>`: the id keeps
        #  pools of the same name apart, and isn't shown on screen (see `label`)
        cls_name = self.__class__.__name__
        logger_id = f'{cls_name}|{name}#{self._pool_id}' if name is not None else f'{cls_name}#{self._pool_id}'
        self._logger_config: LoggerConfig = logger_config or self._default_logger_config()
        self._job_handlers: dict[str, HandlerConfig] = {}  # Managed by add_job_handler()
        self._added_handlers: list[logging.Handler] = []  # Managed by add_handler() and remove_handler()
        if parent_logger is None:
            self._logger = self.get_logger(logger_id=logger_id, config=self._logger_config, label=self.label)
        else:
            self._logger = parent_logger.getChild(logger_id)
            if logger_config is not None:
                logger_config.configure(self._logger, label=self.label)
            else:
                pass_through(self._logger)

        # Resources allocation
        self._rc_requested: Resources = self._resolve_resources(max_jobs=max_jobs, requested=resources)
        self._rc_manager: ResourceManager | None = resources_manager
        self._rc_lease: ResourcesLease | None = None
        self._resources: Resources | None = None

        # Pool executor backend
        self._executor = None  # Managed by __aenter__ and __aexit__

        # Initialize inter-process communication
        self._ipc: IPCBackend | None = None  # Managed by __aenter__ and __aexit__
        self._ipc_handle_names: IPCHandleNames = IPCHandleNames()

        # Concurrency control
        self._semaphore: asyncio.Semaphore | None = None

        # Context manager
        self._in_ctx: bool = False  # Managed by __aenter__ and __aexit__
        self._used: bool = False  # Pools are single-use; set by __aenter__

        # Job tracking
        self._jobs: dict[str, Job] = {}
        self._status: dict[str, JobStatus] = {}  # Managed by _set_status(); kept after exit
        self._counts: dict[JobStatus, int] = {status: 0 for status in JobStatus}
        self.missing_dependencies: set[str] = set()
        """The names of the dependencies that kept jobs of this pool from running. Kept after exit"""

        # Task tracking
        self._tasks: dict[str, asyncio.Task] = {}  # Managed by __aexit__ and launchers
        self._workers: dict[str, Future] = {}  # Jobs sent to a worker, by job id; managed by _send_to_worker()

        # Submission tracking
        self._submissions: dict[str, JobSubmission] = {}  # Managed by submit() and launchers

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        register_pool_class(cls.__name__)
        if not hasattr(cls, '_ipc_cls') or not issubclass(cls._ipc_cls, IPCBackend):
            raise TypeError(
                f'Subclasses of {BasePool.__name__} must define an `_ipc_cls` attribute that is a '
                f'subclass of {IPCBackend.__name__}'
            )

    @abc.abstractmethod
    def _resolve_resources(self, max_jobs: int, requested: Resources | None) -> Resources:
        """
        Translate a ``max_jobs`` count and an optional explicit ``Resources`` request in the
        resources to request from the ``ResourceManager``. Subclasses define their own
        behaviour depending on their intent.
        """
        ...

    @property
    def pool_id(self) -> str:
        """
        Unique identifier for this pool.
        """
        return self._pool_id

    @property
    def name(self) -> str | None:
        """
        Name of this pool.
        """
        return self._name

    @property
    def label(self) -> str:
        """
        How this pool's own records are named on screen: its class, plus ``|<name>`` if it was named.
        """
        cls_name = self.__class__.__name__
        return f'{cls_name}|{self._name}' if self._name is not None else cls_name

    @property
    def resources(self) -> Resources | None:
        """
        The resources granted to this pool. Allocation happens within the context manager.
        """
        return self._resources

    @property
    def max_jobs(self) -> int:
        """
        Get the maximum number of concurrent jobs allowed in this pool.
        """
        if self._resources is None:
            return self._rc_requested.jobs
        return self._resources.jobs

    @property
    def logger(self) -> logging.Logger:
        """
        Get the logger associated with this pool.
        """
        return self._logger

    @property
    def status(self) -> dict[str, JobStatus]:
        """
        The status of each job submitted to this pool, by job id, in submission order. It is a copy, so it can be read
        from another thread (e.g. a display's), and it stays readable after the pool exits.
        """
        return dict(self._status)

    def counts(self) -> dict[JobStatus, int]:
        """
        How many of this pool's jobs are in each status, with every status present (0 if none).
        """
        return dict(self._counts)

    def active_jobs(self) -> set[str]:
        """
        The ids of the jobs that are running, and of those that were cancelled but still run in a worker. Can be called
        from any thread.
        """
        active = {job_id for job_id, status in list(self._status.items()) if status == JobStatus.RUNNING}
        return active | {job_id for job_id, future in list(self._workers.items()) if not future.done()}

    def _set_status(self, job_id: str, status: JobStatus) -> None:
        """
        Set the status of a job and keep the counts up to date. Only called from the pool's event loop.
        """
        previous = self._status.get(job_id)
        if previous is not None:
            self._counts[previous] -= 1
        self._status[job_id] = status
        self._counts[status] += 1

    def add_handler(self, handler: logging.Handler) -> None:
        """
        Add a handler to the pool's logger. It gets the records of the pool, of every job and of every step, also from
        worker processes. The handler gets a filter that sets ``record.job``, the logger's name relative to this pool,
        for formats to use as ``%(job)s``.

        :param handler: The handler to add.
        """
        if not any(isinstance(f, JobNameFilter) for f in handler.filters):
            handler.addFilter(JobNameFilter(base=self._logger.name, label=self.label))
        # A handler without a level gets the pool's, so that it doesn't show what only a job's own handlers want;
        #  it gets NOTSET back when it's removed
        set_default_level(handler, self._logger_config.level)
        if handler.level < self._logger.getEffectiveLevel():
            self._logger.setLevel(handler.level)
        self._logger.addHandler(handler)
        if handler not in self._added_handlers:
            self._added_handlers.append(handler)

    def add_job_handler(self, spec: HandlerConfig, name: str) -> None:
        """
        Give every job submitted from now on its own handler, built from `spec` where the job runs, attached to the
        job's logger while it runs, and closed before its directory is cleaned up. String fields of the spec (except
        its format) and string values of its options may hold placeholders that each job fills in:
        ``{job_directory}``, ``{job_id}``, ``{job_class}`` and ``{pool}`` (this pool's label). A job's config can
        replace the spec, or switch it off, by its name (``JobConfig.log_handlers``).

        Example:

            .. code-block:: python

                pool.add_job_handler(JobFileHandlerConfig(), name='file')  # `<job_directory>/xtl.log`

        :param spec: The handler's config. It travels with each job, so it must survive JSON.
        :param name: The spec's name; a second spec with the same name replaces the first.
        """
        if not isinstance(spec, HandlerConfig):
            raise TypeError(f'Expected a {HandlerConfig.__name__} instance, got {type(spec).__name__}')
        self._job_handlers[name] = spec

    def remove_job_handler(self, name: str) -> None:
        """
        Stop giving jobs submitted from now on the handler added with :meth:`add_job_handler` under `name`.
        """
        self._job_handlers.pop(name, None)

    def remove_handler(self, handler: logging.Handler) -> None:
        """
        Remove a handler added with :meth:`add_handler`, the name filter it got from this pool, and the level, if it
        got the pool's.

        :param handler: The handler to remove.
        """
        self._logger.removeHandler(handler)
        with contextlib.suppress(ValueError):
            self._added_handlers.remove(handler)
        for f in list(handler.filters):
            if isinstance(f, JobNameFilter) and f.base == self._logger.name:
                handler.removeFilter(f)
        clear_default_level(handler)

    @classmethod
    def _default_logger_config(cls) -> LoggerConfig:
        """
        The default logging configuration of this pool type, built from the current settings.
        """
        return get_logger_config(level=cls._logging_level)

    @classmethod
    def get_logger(cls, logger_id: str, config: LoggerConfig | None = None, label: str | None = None) -> logging.Logger:
        """
        Get or create a logger for the pool with the specified ID. If a `config` is not specified, the default
        configuration of this pool type is chosen.

        :param logger_id: The ID for the logger (e.g., pool name)
        :param config: Optional logging configuration.
        :param label: Optional, how the pool's own records are named on screen (default: `logger_id`).
        """
        logger = logging.getLogger(str(logger_id))

        if config is not None:
            if not isinstance(config, LoggerConfig):
                raise TypeError(f'Expected a {LoggerConfig.__name__} instance, got {type(config).__name__}')
            config.configure(logger, label=label or str(logger_id))
        else:
            cls._default_logger_config().configure(logger, label=label or str(logger_id))
        return logger

    async def __aenter__(self) -> Self:
        """
        Enter the context manager.
        """
        if self._in_ctx:
            raise RuntimeError(
                f'{self.__class__.__name__} is already in a context manager and cannot be entered multiple times'
            )
        if self._used:
            raise RuntimeError(f'{self.__class__.__name__} objects are single-use; create a new pool instead')
        self._used = True

        # Acquire resources for this pool
        self.logger.debug('Requesting resources for the pool: %s', self._rc_requested.__dict__)
        if (manager := self._rc_manager) is None:
            manager = get_rc_manager()
            self._rc_manager = manager

        lease = await manager.acquire(self._rc_requested)
        self._rc_lease = lease
        self._resources = lease.granted
        self.logger.debug('Resources granted for the pool: %s', lease.granted.__dict__)
        self._semaphore = asyncio.Semaphore(lease.granted.jobs)

        # Start the IPC backend
        ipc = self._ipc_cls()
        ipc.start()
        self._ipc = ipc
        # Jobs in workers can only use what the pool has registered
        self.get_lock(None)
        self.get_lock(HOUSEKEEPING_LOCK)
        if self._executor_cls is not None:
            self.get_state(_CANCEL_STATE)

        self._in_ctx = True
        self.logger.debug('Entering the pool context manager')
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """
        Exit the context manager and handle any exceptions. Last, the pool removes its loggers (see
        :meth:`_release_loggers`).
        """
        try:
            return await self._exit_context(exc_type, exc_val, exc_tb)
        finally:
            self._release_loggers()

    async def _exit_context(self, exc_type, exc_val, exc_tb):
        """
        Handle any exceptions, cancel the running tasks and drain the pool.
        """
        interrupted = bool(exc_type and issubclass(exc_type, (KeyboardInterrupt, asyncio.CancelledError)))
        # Exception handling
        if exc_val:
            # We use logger.error here instead of logger.exception to avoid
            #   printing the traceback
            if interrupted:
                self.logger.error('Pool execution was interrupted by user')
            else:
                self.logger.error(
                    'An exception occurred within the pool context: %s',
                    exc_type.__name__,
                    exc_info=settings.jobs.tracebacks,
                )

            # Request cancellation of all running tasks, and say so at once, since stopping takes a while
            #  NB: A cancelled `launch()` has already cancelled the tasks (a `gather()` waits for them), but jobs in
            #  workers may still be stopping
            running = len(self.active_jobs())
            if running and self._executor is not None:
                self.logger.warning(
                    'Cancelling %d running jobs; waiting up to %g s for them to stop', running, self._CANCEL_GRACE
                )
            elif running:
                self.logger.warning('Cancelling %d running jobs', running)
            for job_id, task in list(self._tasks.items()):
                if interrupted:
                    task.cancel('Execution interrupted by user')
                else:
                    task.cancel('An exception occurred in the pool context')

            # Await cancellation
            pending = [t for t in self._tasks.values() if not t.done()]
            if pending:
                done, pending = await asyncio.wait(pending, timeout=5)
                if pending:
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)

            self._in_ctx = False
            await self._stop_workers(cancelled=True)
            await self._drain_pool()
            # NB: Exceptions propagate, interrupts too, so that cancellation (e.g. `asyncio.timeout()`) and Ctrl+C
            #  stop the caller; an application decides what to show (as `LivePool` does)
            return False

        # Normal exit; jobs cancelled meanwhile (e.g. by a timeout the caller caught) may still be stopping
        self._in_ctx = False
        await self._stop_workers(cancelled=self._counts[JobStatus.CANCELLED] > 0)
        await self._drain_pool()
        self.logger.debug('Exiting the pool context')
        return False

    def _release_loggers(self) -> None:
        """
        Remove this pool's logger and every logger under it (jobs, steps, nested pools, names relayed from workers)
        from ``logging``, so that a long session doesn't pile them up. Handlers the pool built from its config are
        closed; handlers added with :meth:`add_handler` are detached, but not closed, since their owner closes them;
        other handlers stay attached to the logger objects, which remain usable but are no longer registered.
        """
        for handler in list(self._added_handlers):
            self.remove_handler(handler)

        name = self._logger.name
        prefix = f'{name}.'
        manager = logging.Logger.manager
        # NB: The module lock guards `loggerDict`, as in `logging.getLogger()`
        with logging._lock:  # type: ignore[attr-defined]
            removed = [manager.loggerDict.pop(k) for k in list(manager.loggerDict) if k == name or k.startswith(prefix)]
            manager._clear_cache()
        for logger in removed:
            if isinstance(logger, logging.Logger):  # Not a placeholder
                _remove_xtl_handlers(logger)

    async def _stop_workers(self, cancelled: bool = False) -> None:
        """
        Shut down the pool's executor, if it has one, once its tasks are done or cancelled. The wait happens in another
        thread, so that the event loop goes on meanwhile.

        :param cancelled: Whether jobs were cancelled: their workers get :attr:`_CANCEL_GRACE` seconds to stop them,
            then :meth:`_end_workers`. Otherwise, the running jobs finish.
        """
        if self._executor is None:
            return
        executor, self._executor = self._executor, None
        shutdown = asyncio.ensure_future(asyncio.to_thread(executor.shutdown, wait=True))
        if cancelled:
            await asyncio.wait({shutdown}, timeout=self._CANCEL_GRACE)
            busy = sum(not future.done() for future in self._workers.values())
            if not shutdown.done() and busy:
                await self._end_workers(executor, busy)
        await shutdown
        self._workers.clear()

    async def _end_workers(self, executor: Executor, busy: int) -> None:
        """
        Deal with workers whose jobs didn't stop within :attr:`_CANCEL_GRACE` seconds of their cancellation, e.g.
        because they block their event loop. A thread can't be ended from outside, so the pool warns and keeps waiting.

        :param executor: The pool's executor, shutting down.
        :param busy: How many workers still run a job.
        """
        self.logger.warning(
            "%d jobs didn't stop within %g s; waiting for their workers to finish", busy, self._CANCEL_GRACE
        )

    async def _drain_pool(self):
        """
        Pool tear down procedure.
        """
        self._tasks.clear()
        self._workers.clear()
        self._jobs.clear()
        self._submissions.clear()

        # Tear down IPC backend
        if self._ipc is not None:
            self._ipc.stop()
            self._ipc = None
        self._ipc_handle_names = IPCHandleNames()

        # Release resources
        if self._rc_lease is not None:
            self.logger.debug('Releasing resources from pool: %s', self._rc_lease.granted.__dict__)
            await self._rc_lease.release()
            self._rc_lease = None
        self._resources = None
        self._semaphore = None

    def _generate_job_ids(self, job_cls: Type[Job], n: int) -> list[str]:
        """
        Generate a list of `n` unique sequential job ids while preventing semantic collisions upon multiple calls for
        the same `job_cls`.

        :param job_cls: the job class to generate job ids for
        :param n: the number of job ids to generate
        """
        prefix = f'{job_cls.__name__}-'
        pattern = re.compile(rf'^{re.escape(prefix)}(\d+)$')

        # Find the indices of all existing job ids
        taken: set[int] = set()
        for job_id in self._jobs:
            # NB: Any job's id counts, since a job of another type can be given an id of this pattern
            m = pattern.match(job_id)
            if not m:
                # Skip for randomized or user-provided job_ids
                continue
            taken.add(int(m.group(1)))

        digits = len(str(max(1, n)))

        def make_job_id(x: int) -> str:
            return f'{prefix}{str(x).zfill(digits)}'

        # Generate new job_ids
        job_ids: list[str] = []
        i = 1
        for _ in range(n):
            job_id = make_job_id(i)
            while i in taken:
                i += 1
                job_id = make_job_id(i)
            job_ids.append(job_id)
            taken.add(i)
            i += 1
        return job_ids

    def submit(
        self,
        job_cls: Type[Job],
        configs: JobConfig | None | Iterable[JobConfig | None] = None,
        *,
        job_ids: Iterable[str | None] | None = None,
    ) -> list[Job]:
        """
        Submit a job to the pool for execution. This method must be called from within the pool's context manager.

        Example:

            .. code-block:: python

                async with pool:
                    pool.submit(MyJob, configs=[config1, config2])
                    results = pool.launch()

        :param job_cls: The job type to submit. Must be a subclass of `Job`.
        :param configs: The configs to submit to the pool.
        :param job_ids: Optional, the IDs of the submitted jobs, one per config (None for a random one). If not
            provided, IDs are generated as ``<job_cls>-<i>``, where ``i`` is an incrementing index; such a job is
            shown as ``<job_cls>|<i>`` (its :attr:`~xtl.jobs.jobs.base.Job.label`). Given IDs must be usable in file
            names and commands (no ``| / \\ : * ? " < >``).
        :raises RuntimeError: If the method is called outside the pool's context manager
        :raises TypeError: If `job_cls` is not a subclass of `Job`.
        :raises TypeError: If one of the `configs` is not a `JobConfig` instance or None.
        :raises ValueError: If `job_ids` is provided but does not have the same length as `configs`
        :raises ValueError: If a job id is already in the pool, given twice, or not usable in file names and commands
        :return: A list of the configured submitted jobs.
        """
        if not self._in_ctx:
            raise RuntimeError('Jobs submitted outside the pool context')

        if not issubclass(job_cls, Job):
            raise TypeError(f'Expected a subclass of {Job.__name__} for `job_cls`, got {job_cls}')

        # Cast configs to a list
        if configs is None:
            configs_list: list[JobConfig | None] = [None]
        elif isinstance(configs, JobConfig):
            configs_list = [configs]
        elif isinstance(configs, Iterable) and not isinstance(configs, (str, bytes, bytearray)):
            configs_list = list(configs)
        else:
            raise TypeError(f'Invalid `configs` type: {type(configs).__name__}')

        # Generate job IDs if not provided
        if job_ids is None:
            job_ids = self._generate_job_ids(job_cls, len(configs_list))
        job_ids = list(job_ids)

        # Check for length consistency
        if len(job_ids) != len(configs_list):
            raise ValueError(
                f'Length of `job_ids` ({len(job_ids)}) must match length of `configs` ({len(configs_list)})'
            )

        # In case None was passed explicitly in job_ids
        job_ids = [str(job_id) if job_id is not None else uuid.random(settings.jobs.job_digits) for job_id in job_ids]

        # Job ids can be used in file names and commands, and are unique within the pool
        for job_id in job_ids:
            Job.check_job_id(job_id)
        taken = sorted({job_id for job_id in job_ids if job_id in self._jobs or job_ids.count(job_id) > 1})
        if taken:
            raise ValueError(f'Job ids must be unique within the pool, got duplicates: {", ".join(taken)}')

        # Create and register jobs
        created_jobs: list[Job] = []
        for job_id, config in zip(job_ids, configs_list):
            # The job's logger hangs under the pool's and passes its records up to the pool's handlers
            logger = self._logger.getChild(job_cls.label_of(job_id))
            pass_through(logger)

            # Create job instance
            job = job_cls(config, job_id=job_id, logger=logger)
            job.pool = self
            job._log_handlers = dict(self._job_handlers)
            job._pool_label = self.label

            # Create submission
            submission = JobSubmission.from_job(job)

            # Allocate resources
            job_request = job.get_resources()
            if job_request and self._resources:
                # Ensure the granted resources for the submission are capped by the pool's resources
                submission.resources = job_request.cap_to(self._resources)
            elif job_request:
                # If the pool has no limit, then grant whatever has been requested
                submission.resources = job_request
            else:
                # If the job has no requirement, then give everything the pool has
                submission.resources = self._resources

            # Register submission and job
            self._submissions[submission.submission_id] = submission
            self._jobs[job.job_id] = job
            self._set_status(job.job_id, JobStatus.SUBMITTED)
            created_jobs.append(job)
            self.logger.debug('Submitted job %s to %s', job.job_id, self.__class__.__name__)

        return created_jobs

    @abc.abstractmethod
    async def _execute_submission(self, submission: JobSubmission) -> JobResults | None:
        """
        Execute a job submission.

        :param submission: The submission to execute.
        """
        ...

    async def _process_submission(self, submission: JobSubmission) -> JobResults | None:
        """
        Process a job submission and ensure that the concurrency limit is respected.

        :param submission: The submission to execute.
        :raises RuntimeError: If the method is called outside the pool's context manager.
        :return: The result of the job execution.
        """
        if self._semaphore is None:
            raise RuntimeError('Pool semaphore is not initialized')

        job_id = submission.data.job_id
        try:
            async with self._semaphore:
                self._set_status(job_id, JobStatus.RUNNING)
                # Everything registered until the job starts is shared with it
                submission.ipc = self._build_ipc_handle()
                try:
                    result = await self._execute_submission(submission)
                except Exception as exc:
                    self.logger.error(
                        'Job %s failed with exception: %s', job_id, exc, exc_info=settings.jobs.tracebacks
                    )
                    result = JobResults(job_id=job_id, data=None, error=exc)
        except asyncio.CancelledError as e:
            # Waiting for a slot or running; a job in a worker is told to stop
            self._set_status(job_id, JobStatus.CANCELLED)
            self._flag_cancelled(job_id, str(e.args[0]) if e.args else '')
            raise
        self._set_status(job_id, JobStatus.DONE if result is not None and result.success else JobStatus.FAILED)
        return result

    async def _send_to_worker(self, job_id: str, fn, *args) -> Any:
        """
        Run ``fn(*args)`` in the pool's executor, for the job `job_id`, and wait for its result. The pool keeps the
        worker's future, so that it can tell which workers are still busy after a cancellation.
        """
        future = self._executor.submit(fn, *args)
        self._workers[job_id] = future
        return await asyncio.wrap_future(future)

    def _flag_cancelled(self, job_id: str, reason: str) -> None:
        """
        Tell the worker that runs a job to cancel it (see :func:`_run_watched`). Nothing happens for a job that hasn't
        reached a worker, or has finished there.

        :param job_id: The job's id.
        :param reason: The reason of the cancellation, passed on to the job's task, or an empty string.
        """
        future = self._workers.get(job_id)
        if future is None or future.done() or self._ipc is None:
            return
        with contextlib.suppress(Exception):
            # NB: A process pool's manager may be unreachable; then the worker is ended on exit
            self._ipc.get_state(_CANCEL_STATE)[job_id] = reason

    @overload
    async def launch(self, mode: Literal['stream']) -> AsyncIterator[JobResults]: ...

    @overload
    async def launch(self, mode: Literal['all']) -> list[JobResults]: ...

    @overload
    async def launch(self) -> list[JobResults]: ...

    async def launch(self, mode: Literal['stream', 'all'] = 'all') -> AsyncIterator[JobResults] | list[JobResults]:
        """
        Launch all submitted jobs in the pool. By default, the results are returned only when all jobs have completed.
        If `mode` is set to `'stream'`, then the results are yielded as soon as each job completes.

        :param mode: How to return the results from the running jobs:
            - `'all'`: Return all results after all jobs have completed (default)
            - `'stream'`: Yield results as soon as they become available
        :raises RuntimeError: If called outside the pool's context manager.
        :raises ValueError: If an invalid `mode` is passed.
        :return: The results of the job execution.
        """
        if not self._in_ctx:
            raise RuntimeError(f'{self.__class__.__name__}.launch() must be used within the context manager.')
        if mode == 'all':
            return await self._launch_all()
        elif mode == 'stream':
            return self._launch_stream()
        raise ValueError(f"Invalid mode: {mode!r}. Expected 'all' or 'stream'.")

    async def _start_tasks(self) -> list[asyncio.Task]:
        """
        Start a task for each job submitted since the last launch, in submission order, after checking their
        dependencies (see :meth:`_check_dependencies`). Jobs launched before don't run again.

        :return: The new tasks, in submission order.
        """
        pending = [s for s in self._submissions.values() if s.submission_id not in self._tasks]
        if not pending:
            if self._submissions:
                self.logger.warning('No jobs submitted to pool since the last launch')
            else:
                self.logger.warning('No jobs submitted to pool')
            return []

        self.logger.debug('Launching %d jobs', len(pending))
        for submission in pending:
            self._set_status(submission.data.job_id, JobStatus.QUEUED)
        try:
            errors = await self._check_dependencies([self._jobs[s.data.job_id] for s in pending])
        except asyncio.CancelledError:
            # Cancelled while checking: none of the jobs started
            for submission in pending:
                self._set_status(submission.data.job_id, JobStatus.CANCELLED)
            raise

        tasks = []
        for submission in pending:
            error = errors.get(submission.data.job_id)
            if error is None:
                task = asyncio.create_task(self._process_submission(submission))
            else:
                task = asyncio.create_task(self._fail_submission(submission, error))
            self._tasks[submission.submission_id] = task
            tasks.append(task)
        return tasks

    async def _check_dependencies(self, jobs: list[Job]) -> dict[str, Exception]:
        """
        Check the dependencies of jobs about to launch, once for the pool: each dependency is checked once per
        compute site and shell, and the outcome is remembered in its settings, where the jobs find it when they start
        (workers of a process pool receive it with the settings), so that they don't check again. Nothing is checked if
        ``settings.dependencies.check`` is off.

        :param jobs: The jobs.
        :return: The errors of the jobs that can't run, by job id: a missing dependency, or dependencies that ask for
            different compute sites or shells.
        """
        if not settings.dependencies.check or not any(job.dependencies() for job in jobs):
            return {}
        # NB: In a thread, since checks run shells; one job after the other, so that each dependency is checked once
        return await asyncio.to_thread(_dependency_errors, jobs)

    async def _fail_submission(self, submission: JobSubmission, error: Exception) -> JobResults:
        """
        Fail a job without running it, e.g. for a missing dependency.

        :param submission: The job's submission.
        :param error: Why it can't run.
        """
        job_id = submission.data.job_id
        if isinstance(error, DependencyError):
            self.missing_dependencies.update(error.dependencies)
        self.logger.error('Job %s not run: %s', job_id, error)
        self._set_status(job_id, JobStatus.FAILED)
        return JobResults(job_id=job_id, data=None, error=error)

    async def _launch_all(self) -> list[JobResults]:
        """
        Launch the jobs submitted since the last launch and return their results, in submission order.
        """
        tasks = await self._start_tasks()
        if not tasks:
            return []

        # No exception handling at this stage, this is managed by __aexit__
        results = list(await asyncio.gather(*tasks))
        self.logger.debug('All jobs completed')
        return results

    async def _launch_stream(self) -> AsyncIterator[JobResults]:
        """
        Launch the jobs submitted since the last launch and yield their results as each job completes.
        """
        tasks = await self._start_tasks()
        if not tasks:
            return

        # No exception handling at this stage, this is managed by __aexit__
        for task in asyncio.as_completed(tasks):
            yield await task
        self.logger.debug('All jobs completed')

    def get_lock(self, name: str | None = None) -> IPCLock:
        """
        Get a lock from the pool. If the requested lock does not exist, it will be created.
        If a name is not specified, the default lock will be returned.

        :param name: The name of the lock to retrieve, or None for the default lock.
        :raises RuntimeError: If the pool is not currently active (i.e., not within the context manager).
        :return: An IPCLock instance corresponding to the requested lock.
        """
        if self._ipc is None:
            raise RuntimeError('Locks are only available from within the pool context manager')
        lock = self._ipc.get_lock(name)
        self._ipc_handle_names.locks.add(lock.name)
        return lock

    def get_queue(self, name: str, maxsize: int = 0) -> IPCQueue:
        """
        Get a queue from the pool. If the requested queue does not exist, it will be created.

        :param name: The name of the queue to retrieve.
        :param maxsize: The maximum size of the queue (default: 0 for unlimited).
        :raises RuntimeError: If the pool is not currently active (i.e., not within the context manager).
        :return: An IPCQueue instance corresponding to the requested queue.
        """
        if self._ipc is None:
            raise RuntimeError('Queues are only available from within the pool context manager')
        queue = self._ipc.get_queue(name, maxsize=maxsize)
        self._ipc_handle_names.queues.add(name)
        return queue

    def get_state(self, name: str) -> IPCState:
        """
        Get a shared state dict from the pool. If the requested state does not exist, it will be created.
        Per-operation atomicity is guaranteed. Any compound read-modify-write (RMW) operations (e.g. in-place
        modification) are NOT atomic and must be protected with an explicit lock.

        Example usage:

        .. code-block:: python

            state = pool.get_state('my_state')
            # Atomic operation
            state['counter'] = 0
            # Compound RMW - unsafe
            state['counter'] += 1  # 3 separate operations: get, modify, set - not atomic!
            # Compound RMW - safe with lock
            async with pool.get_lock():
                state['counter'] += 1  # Protected by lock, safe to perform compound RMW

        :param name: The name of the state to retrieve.
        :raises RuntimeError: If the pool is not currently active (i.e., not within the context manager).
        :return: An IPCState instance corresponding to the requested state.
        """
        if self._ipc is None:
            raise RuntimeError('Shared states are only available from within the pool context manager')
        state = self._ipc.get_state(name)
        self._ipc_handle_names.states.add(name)
        return state

    def _build_ipc_handle(self) -> IPCHandle | None:
        """
        Build a picklable IPCHandle from all registered IPC primitives.
        """
        if self._ipc is None:
            return None
        return self._ipc.to_handle(self._ipc_handle_names)


class ProxyPool(PoolProtocol):
    _PROXY_SENTINEL = '<proxy>'

    def __init__(self, ipc: IPCBackend):
        """
        A minimal pool shim injected as Job.pool inside a worker process or thread.
        It exposes only the methods needed for a Job to run, backed by the ProxyIPCBackend.

        :param ipc: An IPCBackend instance.
        """
        self._ipc = ipc

    @property
    def pool_id(self) -> str:
        """
        Sentinel pool_id for logging. Returns \'<proxy>\' to indicate this is a
        worker-side shim rather than a live BasePool.
        """
        return self._PROXY_SENTINEL

    def get_lock(self, name: str | None = None) -> IPCLock:
        return self._ipc.get_lock(name)

    def get_queue(self, name: str, maxsize: int = 0) -> IPCQueue:
        return self._ipc.get_queue(name, maxsize=maxsize)

    def get_state(self, name: str) -> IPCState:
        return self._ipc.get_state(name)


class AsyncPool(BasePool):
    """
    A pool for running jobs asynchronously. The jobs are executed within the same process and same thread (and event
    loop). This is well suited for running I/O-bound task, e.g. fetching data over network, executing batch jobs. It is
    the most responsive pool type, since it does not add any IPC overhead.
    """

    _ipc_cls = AsyncIPCBackend

    def _resolve_resources(self, max_jobs: int, requested: Resources | None) -> Resources:
        return requested or Resources(jobs=max_jobs, threads=1, processes=1)

    async def _execute_submission(self, submission: JobSubmission) -> JobResults | None:
        job = self._jobs.get(submission.data.job_id)
        if job is None:
            raise KeyError(f'No job found for submission with job_id={submission.data.job_id!r}')
        return await job.run()


class SimplePool(AsyncPool):
    """
    A pool for running jobs synchronously. This is a thin wrapper around AsyncPool, that enforces a sequential job
    execution (`max_jobs=1`). Suitable for running a single job, or when concurrency is risky. It can also be used for
    debugging, since it enforces a deterministic operations order.
    """

    # NB: With one job at a time, the jobs run in submission order (a semaphore wakes its waiters first in, first
    #  out), so both launch modes give the results in submission order

    def _resolve_resources(self, max_jobs: int, requested: Resources | None) -> Resources:
        # Hard cap max_jobs to 1, since this pool is meant for sequential execution
        r = requested or Resources(jobs=1, threads=1, processes=1)
        return Resources(jobs=1, threads=r.threads, processes=r.processes)


class ThreadedPool(BasePool):
    """
    A pool for running jobs in separate threads. The jobs are executed within the same process but in separate threads.
    This pool is well suited for running I/O-blocking tasks, e.g. non-async APIs, filesystem I/O. Not ideal for
    CPU-bound tasks, since Python (at least < 3.14) is not truly threaded. Internally, the spawned threads are managed
    by a ThreadPoolExecutor.
    """

    _executor_cls = ThreadPoolExecutor
    _executor: ThreadPoolExecutor | None
    _ipc_cls = ThreadedIPCBackend

    def _resolve_resources(self, max_jobs: int, requested: Resources | None) -> Resources:
        return requested or Resources(jobs=max_jobs, threads=max_jobs, processes=1)

    async def __aenter__(self):
        await super().__aenter__()
        self._executor = self._executor_cls(max_workers=self._resources.jobs)  # type: ignore
        return self

    @staticmethod
    def _rename_current_thread() -> None:
        """
        Rename the current thread to Thread<N>, where N is a unique index extracted from the original thread name.
        """
        thread = threading.current_thread()

        # Grab the trailing digits
        match = re.compile(r'.*?(\d+)$').match(thread.name)
        if match:
            idx = int(match.group(1))
        else:
            idx = 0

        # Rename the thread
        new_name = f'Thread{idx}'
        if thread.name != new_name:
            thread.name = new_name

    @staticmethod
    async def _bootstrap_thread(submission: JobSubmission) -> JobResults | None:
        # Initialize the worker thread's ResourceManager with the granted budget.
        get_rc_manager(total=submission.resources)

        # Deserialize the job; threads share the parent's loggers, so the job's logger is used as it is
        job = submission.to_job(logger=_get_job_logger(submission.job_logger_name))

        # Reconstruct the IPC backend
        ipc = None
        if submission.ipc is not None:
            ipc = ThreadedPool._ipc_cls.from_handle(submission.ipc)
            job._pool = ProxyPool(ipc)

        return await _run_watched(job, ipc)

    @staticmethod
    def _run_in_thread(submission: JobSubmission) -> JobResults | None:
        ThreadedPool._rename_current_thread()
        return asyncio.run(ThreadedPool._bootstrap_thread(submission))

    async def _execute_submission(self, submission: JobSubmission) -> JobResults | None:
        return await self._send_to_worker(submission.data.job_id, self._run_in_thread, submission)


class MultiprocessPool(BasePool):
    """
    A pool for running jobs in separate processes. This pool is well suited for running CPU-bound tasks, e.g. heavy
    numerical calculations. It can also be used to impose stronger isolation between worker processes. It has the
    highest overhead among the pool types upon initialization. Internally, the spawned subprocesses are managed by
    a ProcessPoolExecutor.
    """

    _executor_cls = ProcessPoolExecutor
    _executor: ProcessPoolExecutor | None
    _ipc_cls = ProcessIPCBackend

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Listener that relays the records of worker processes to the loggers of this process
        self._listener: asyncio.Task | None = None  # Managed by __aenter__ and __aexit__
        self._log_qname = f'{self.pool_id}_log_queue'
        self._flushes: dict[str, asyncio.Event] = {}  # Managed by _flush_logs and the listener

    _FLUSH_KEY = '_xtl_flush'
    """Key of the marker that :meth:`_flush_logs` puts on the log queue."""

    def _resolve_resources(self, max_jobs: int, requested: Resources | None) -> Resources:
        return requested or Resources(jobs=max_jobs, threads=1, processes=max_jobs)

    async def _flush_logs(self, timeout: float = 10.0) -> None:
        """
        Wait until the listener has relayed every record that is on the log queue now. A worker puts its records on
        the queue before its job returns, so, after a job's result, this brings in all of that job's records.

        :param timeout: How long to wait, in seconds; a warning is logged if the listener doesn't get there in time.
        """
        if self._listener is None or self._listener.done():
            return
        token = uuid.random(settings.jobs.job_digits)
        event = self._flushes[token] = asyncio.Event()
        await self.get_queue(self._log_qname).put({self._FLUSH_KEY: token})
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            self._flushes.pop(token, None)
            self.logger.warning('Log listener did not catch up within %.0f s', timeout)

    def _start_listener(self) -> None:
        """
        Start an asynchronous task that takes the records that worker processes put on the log queue and passes them
        to :meth:`_relay_log`, which re-emits them through the loggers of this process.
        """
        log_queue = self.get_queue(self._log_qname)

        async def _listen() -> None:
            while True:
                data = await log_queue.get()
                if data is None:
                    # Sentinel value indicating shutdown
                    break
                if flush := data.get(self._FLUSH_KEY):
                    # Every record put on the queue before this marker has been relayed
                    if event := self._flushes.pop(flush, None):
                        event.set()
                    continue
                self._relay_log(data)

        self.logger.debug('Starting the log listener')
        self._listener = asyncio.create_task(_listen(), name=f'{self.__class__.__name__}:{self.pool_id}-LogListener')

    @staticmethod
    def _relay_log(data: dict[str, Any]) -> None:
        """
        Re-emit a record that a worker sent as a dict through the logger of the same name in this process, if that
        logger is enabled for its level. From there, the logger tree takes it to the handlers.

        :param data: A dict from :meth:`RelayHandler.record_to_dict`.
        """
        record = logging.makeLogRecord(data)
        logger = logging.getLogger(record.name)
        if logger.isEnabledFor(record.levelno):
            logger.handle(record)

    async def _stop_listener(self) -> None:
        """
        Stop the log listener, once it has relayed the records already on the queue.
        """
        if self._listener is None:
            return

        self.logger.debug('Stopping the log listener')
        with contextlib.suppress(Exception):
            # The sentinel goes after the records that are already on the queue
            await self.get_queue(self._log_qname).put(None)

        # NB: The listener's error isn't raised here: with Python 3.10, a Ctrl+C that interrupted it is also raised to
        #  `asyncio.run()`, which then cancels the task that exits the pool
        await asyncio.wait({self._listener}, timeout=10.0)

        if not self._listener.done():
            self.logger.warning('Log listener did not shut down within timeout')
            self._listener.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._listener
        elif not self._listener.cancelled() and (error := self._listener.exception()) is not None:
            level = logging.DEBUG if isinstance(error, KeyboardInterrupt) else logging.WARNING
            self.logger.log(level, 'Log listener stopped early: %r', error)

        self._listener = None

    async def __aenter__(self):
        await super().__aenter__()

        # The log queue must exist before the workers start
        self.get_queue(self._log_qname)
        self._start_listener()

        # Initialize the process pool executor
        self._executor = self._executor_cls(
            max_workers=self._resources.jobs,  # type: ignore
            initializer=self._init_worker,
            initargs=(self._ipc._raw_queue(self._log_qname),),
            # The workers ignore Ctrl+C from their start, not only once `_init_worker` runs
            mp_context=shielded_context(),
        )
        return self

    async def _stop_workers(self, cancelled: bool = False) -> None:
        # Stop the listener once the workers are gone, so that they have sent all their records
        await super()._stop_workers(cancelled=cancelled)
        await self._stop_listener()

    async def _end_workers(self, executor: Executor, busy: int) -> None:
        """
        End the worker processes, since some still run a job that didn't stop after its cancellation: ``terminate()``,
        then ``kill()`` for those still alive after a few seconds. The executor's processes are private
        (``ProcessPoolExecutor._processes``); if they can't be found, the pool warns and keeps waiting.
        """
        processes = getattr(executor, '_processes', None)
        if not isinstance(processes, dict):
            await super()._end_workers(executor, busy)
            return

        self.logger.warning("Ending %d workers that didn't stop", busy)
        alive = [process for process in list(processes.values()) if process.is_alive()]
        for process in alive:
            process.terminate()
        for process in alive:
            await asyncio.to_thread(process.join, 5)
            if process.is_alive():
                process.kill()

    @staticmethod
    def _init_worker(log_queue) -> None:
        """
        Set up a worker process: rename it and make the queue of the parent its only log sink.

        :param log_queue: The raw log queue of the pool.
        """
        # Ctrl+C is the parent's to handle: it cancels the jobs, which their workers then stop (see `_run_watched`)
        ignore_interrupts()
        MultiprocessPool._rename_current_process()

        # Workers started with fork inherit the parent's loggers: reset them, so that the tree only passes records
        #  up to the sink
        for logger in list(logging.root.manager.loggerDict.values()):
            if isinstance(logger, logging.Logger):
                logger.handlers.clear()
                logger.setLevel(logging.NOTSET)
                logger.propagate = True
        root = logging.root
        root.handlers.clear()
        root.addHandler(RelayHandler(log_queue))

    @staticmethod
    def _rename_current_process() -> None:
        """
        Rename the current process to Process<N>, where N is a unique index extracted from the original process name.
        """
        process = multiprocessing.current_process()
        identity = process._identity[0] if process._identity else 1
        idx = max(0, identity - 1)

        # Rename the process
        new_name = f'Process{idx}'
        if process.name != new_name:
            process.name = new_name

    @staticmethod
    async def _bootstrap_process(submission: JobSubmission) -> JobResults | None:
        # Initialize the worker process's ResourceManager with the granted budget.
        get_rc_manager(total=submission.resources)

        # The job's logger only filters by level; its records propagate to the sink on the root logger, which
        #  sends only what the pool's handlers want (the job may lower its logger for handlers of its own)
        logger = _get_job_logger(submission.job_logger_name)
        logger.setLevel(submission.log_level)
        for handler in logging.root.handlers:
            if isinstance(handler, RelayHandler):
                handler.setLevel(submission.log_level)

        # Deserialize the job
        job = submission.to_job(logger=logger)

        # Reconstruct the IPC backend
        ipc = None
        if submission.ipc is not None:
            ipc = MultiprocessPool._ipc_cls.from_handle(submission.ipc)
            job._pool = ProxyPool(ipc)

        return await _run_watched(job, ipc)

    @staticmethod
    def _run_in_process(payload: dict) -> JobResults | None:
        submission = JobSubmission.from_dict(payload)

        # A worker started with spawn reads the settings from `xtl.toml`; the job runs with the parent's instead
        submission.apply_settings()

        # A worker started with fork inherits the context of the thread that started it, including the lease of
        #  the parent's pool, which belongs to another ResourceManager. Pools opened by the job must start a new tree.
        CURRENT_LEASE.set(None)

        # What goes back to the parent must survive pickling: the executor marks itself broken, for every job, if the
        #  parent can't unpickle a result or an exception
        logger = _get_job_logger(submission.job_logger_name)
        try:
            results = asyncio.run(MultiprocessPool._bootstrap_process(submission))
        except Exception as error:
            if _round_trips(error):
                raise
            raise _worker_error(error) from None
        return _picklable_results(results, logger)

    async def _execute_submission(self, submission: JobSubmission) -> JobResults | None:
        # The job runs with the settings as they are when it starts, as in the other pools, and with the dependency
        #  checks made so far, so that it doesn't check again
        submission.xtl_settings = settings.to_dict()
        submission.dependency_checks = settings.dependencies.checks_to_dict()

        result = await self._send_to_worker(submission.data.job_id, self._run_in_process, submission.to_dict())

        # Relay the job's records before reporting its result, e.g. while a live display still shows them
        await self._flush_logs()
        return result
