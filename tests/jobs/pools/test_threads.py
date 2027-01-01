"""
Tests for the pool of threads.
"""

import os
import threading

import pytest

from tests.jobs.pools.helpers import WhereAmI
from xtl.jobs.pools import ThreadedPool
from xtl.jobs.resources import Resources


class TestThreadedPool:
    def test_resources(self):
        assert ThreadedPool(max_jobs=4)._rc_requested == Resources(jobs=4, threads=4, processes=1)

    @pytest.mark.asyncio
    async def test_jobs_run_in_worker_threads(self):
        async with ThreadedPool(max_jobs=2) as pool:
            assert pool._executor is not None
            pool.submit(WhereAmI, configs=[None, None])
            results = await pool.launch()
        assert pool._executor is None
        assert {r.data[0] for r in results} == {os.getpid()}
        assert all(r.data[1].startswith('Thread') for r in results)
        assert threading.current_thread().name not in {r.data[1] for r in results}

    @pytest.mark.parametrize('name, renamed', [('ThreadPoolExecutor-0_3', 'Thread3'), ('worker', 'Thread0')])
    def test_rename_current_thread(self, name, renamed):
        names = []

        def run():
            ThreadedPool._rename_current_thread()
            names.append(threading.current_thread().name)

        thread = threading.Thread(target=run, name=name)
        thread.start()
        thread.join()
        assert names == [renamed]
