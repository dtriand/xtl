"""
Tests for the pools that run their jobs in the event loop of the caller.
"""

import asyncio
import os
import threading

import pytest

from tests.jobs.helpers import Naps, Talker
from tests.jobs.pools.helpers import WhereAmI
from xtl.jobs.pools import AsyncPool, SimplePool
from xtl.jobs.resources import Resources
from xtl.jobs.results import JobStatus


class TestSimplePool:
    def test_resources(self):
        assert SimplePool(max_jobs=4)._rc_requested == Resources(jobs=1, threads=1, processes=1)
        requested = SimplePool(resources=Resources(jobs=3, threads=2, processes=2))._rc_requested
        assert requested == Resources(jobs=1, threads=2, processes=2)

    @pytest.mark.asyncio
    async def test_one_job_at_a_time(self):
        async with SimplePool(max_jobs=4) as pool:
            assert pool.max_jobs == 1
            pool.submit(Naps, configs=[None] * 3, job_ids=['slow1', 'slow2', 'slow3'])
            launch = asyncio.create_task(pool.launch())
            await asyncio.sleep(0.05)
            assert list(pool.status.values()).count(JobStatus.RUNNING) == 1
            await launch


class TestAsyncPool:
    def test_resources(self):
        assert AsyncPool(max_jobs=4)._rc_requested == Resources(jobs=4, threads=1, processes=1)
        requested = Resources(jobs=3, threads=2, processes=2)
        assert AsyncPool(max_jobs=4, resources=requested)._rc_requested == requested

    @pytest.mark.asyncio
    async def test_jobs_run_in_this_thread(self):
        async with AsyncPool(max_jobs=2) as pool:
            pool.submit(WhereAmI)
            (result,) = await pool.launch()
        assert result.data == (os.getpid(), threading.current_thread().name)

    @pytest.mark.asyncio
    async def test_submission_without_a_job(self):
        async with AsyncPool() as pool:
            pool.submit(Talker, job_ids=['a'])
            submission = next(iter(pool._submissions.values()))
            pool._jobs.clear()
            with pytest.raises(KeyError, match="No job found for submission with job_id='a'"):
                await pool._execute_submission(submission)
