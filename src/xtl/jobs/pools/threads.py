from __future__ import annotations

import asyncio
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from xtl.jobs.ipc import ThreadedIPCBackend
from xtl.jobs.pools.base import BasePool, ProxyPool, _get_job_logger, _run_watched
from xtl.jobs.pools.submissions import JobSubmission
from xtl.jobs.resources import Resources, get_rc_manager
from xtl.jobs.results import JobResults


__all__ = ['ThreadedPool']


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
