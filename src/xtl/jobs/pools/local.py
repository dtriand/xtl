from __future__ import annotations

from xtl.jobs.ipc import AsyncIPCBackend
from xtl.jobs.pools.base import BasePool
from xtl.jobs.pools.submissions import JobSubmission
from xtl.jobs.resources import Resources
from xtl.jobs.results import JobResults


__all__ = ['AsyncPool', 'SimplePool']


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
