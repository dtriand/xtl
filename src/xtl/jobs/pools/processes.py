from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import multiprocessing
import pickle
import traceback
from concurrent.futures import Executor, ProcessPoolExecutor
from typing import Any

from xtl import settings
from xtl.jobs.exceptions import WorkerError
from xtl.jobs.ipc import ProcessIPCBackend
from xtl.jobs.ipc.processes import ignore_interrupts, shielded_context
from xtl.jobs.logging import RelayHandler
from xtl.jobs.pools.base import BasePool, ProxyPool, _get_job_logger, _run_watched
from xtl.jobs.pools.submissions import JobSubmission
from xtl.jobs.resources import CURRENT_LEASE, Resources, get_rc_manager
from xtl.jobs.results import JobResults, SteppedJobResults
from xtl.math.uuid import UUIDFactory


__all__ = ['MultiprocessPool']


uuid = UUIDFactory()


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
    becomes a :class:`WorkerError`, and data that doesn't is dropped, which fails the job. A summary that doesn't is
    dropped too, but the job's outcome stands, since the summary is saved. A stepped job's steps are checked the same
    way.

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
    if not _round_trips(fixed.summary):
        logger.warning(
            "The job's summary (%s) can't be sent back from its worker process; dropped", type(fixed.summary).__name__
        )
        fixed.summary = None
    if not _round_trips(fixed):
        # E.g. a field added by a subclass of the results
        message = f"The job's results ({type(results).__name__}) can't be sent back from its worker process"
        logger.error(message)
        fixed = JobResults(job_id=results.job_id, error=WorkerError(message), job_directory=results.job_directory)
    return fixed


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
