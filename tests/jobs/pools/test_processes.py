"""
Tests for the pool of processes: its workers, what they send back, and the listener that relays their records.
"""

import asyncio
import logging
import os
import pickle
import time

import pytest

from tests.jobs.helpers import Naps, until
from tests.jobs.pools.helpers import Blocks, MarksConfig, WhereAmI, recorded, run_ctrl_c_script
from xtl.jobs.config import JobConfig, SteppedJobConfig
from xtl.jobs.exceptions import WorkerError
from xtl.jobs.ipc.processes import _ShieldedStart
from xtl.jobs.jobs import Job, SteppedJob, StepSpec
from xtl.jobs.pools import JobSubmission, MultiprocessPool
from xtl.jobs.pools.processes import _picklable_results
from xtl.jobs.resources import Resources
from xtl.jobs.results import JobResults, JobStatus, SteppedJobResults


class Dies(Job[JobConfig]):
    """Ends its worker process."""

    async def _execute(self):
        os._exit(3)


class Picky(Exception):
    """Pickles, but can't be unpickled: pickling calls the class again with `args` only."""

    def __init__(self, text: str, code: int):
        self.code = code
        super().__init__(text)


class RaisesPicky(Job[JobConfig]):
    async def _execute(self):
        raise Picky('picky failure', code=7)


class ReturnsPicky(Job[JobConfig]):
    async def _execute(self):
        return Picky('picky data', code=7)


class SteppedPicky(SteppedJob[SteppedJobConfig]):
    _steps = (
        StepSpec(name='fine', job_cls=Naps, config_cls=JobConfig),
        StepSpec(name='picky', job_cls=RaisesPicky, config_cls=JobConfig),
    )


class TestMultiprocessPool:
    def test_resources(self):
        assert MultiprocessPool(max_jobs=4)._rc_requested == Resources(jobs=4, threads=1, processes=4)

    @pytest.mark.asyncio
    async def test_jobs_run_in_worker_processes(self):
        async with MultiprocessPool(max_jobs=2) as pool:
            assert pool._executor is not None
            assert pool._listener is not None
            pool.submit(WhereAmI, configs=[None, None])
            results = await pool.launch()
        assert (pool._executor, pool._listener) == (None, None)
        assert all(r.error is None for r in results), [r.error for r in results]
        assert os.getpid() not in {r.data[0] for r in results}

    @pytest.mark.asyncio
    async def test_a_dying_worker_fails_its_job(self):
        async with MultiprocessPool(max_jobs=1) as pool:
            pool.submit(Dies, job_ids=['dies'])
            (result,) = await pool.launch()
        assert result.error is not None
        assert pool.status == {'dies': JobStatus.FAILED}

    @pytest.mark.asyncio
    async def test_an_error_that_cannot_be_unpickled(self):
        pool, records = recorded(MultiprocessPool, max_jobs=1)
        async with pool:
            pool.submit(RaisesPicky, job_ids=['picky'])
            pool.submit(Naps, job_ids=['next'])
            picky, following = await pool.launch()
        # The job fails with a stand-in, and the pool goes on
        assert isinstance(picky.error, WorkerError)
        assert str(picky.error) == 'tests.jobs.pools.test_processes.Picky: picky failure'
        assert picky.error.error_type == 'tests.jobs.pools.test_processes.Picky'
        assert 'Picky: picky failure' in picky.error.traceback
        assert following.success and following.data == 'next'
        assert pool.status == {'picky': JobStatus.FAILED, 'next': JobStatus.DONE}
        assert any("error (Picky) can't be sent back" in m for m in records.messages(logging.WARNING))

    @pytest.mark.asyncio
    async def test_data_that_cannot_be_unpickled(self):
        pool, records = recorded(MultiprocessPool, max_jobs=1)
        async with pool:
            pool.submit(ReturnsPicky, job_ids=['picky'])
            (result,) = await pool.launch()
        assert result.data is None
        assert isinstance(result.error, WorkerError)
        assert "data (Picky) can't be sent back" in str(result.error)
        assert any("data (Picky) can't be sent back" in m for m in records.messages(logging.ERROR))

    @pytest.mark.asyncio
    async def test_a_step_error_that_cannot_be_unpickled(self):
        async with MultiprocessPool(max_jobs=1) as pool:
            pool.submit(SteppedPicky, configs=[SteppedJobConfig()], job_ids=['s'])
            (result,) = await pool.launch()
        assert isinstance(result, SteppedJobResults)
        assert result.steps['fine'].success
        assert isinstance(result.steps['picky'].error, WorkerError)
        assert isinstance(result.error, WorkerError)

    def test_an_escaping_error_that_cannot_be_unpickled(self, monkeypatch):
        async def escapes(submission):
            raise Picky('escaped', code=7)

        monkeypatch.setattr(MultiprocessPool, '_bootstrap_process', staticmethod(escapes))
        payload = JobSubmission.from_job(Naps(job_id='e')).to_dict()
        with pytest.raises(WorkerError, match='tests.jobs.pools.test_processes.Picky: escaped'):
            MultiprocessPool._run_in_process(payload)

        async def escapes_plainly(submission):
            raise ValueError('plain')

        monkeypatch.setattr(MultiprocessPool, '_bootstrap_process', staticmethod(escapes_plainly))
        with pytest.raises(ValueError, match='plain'):
            MultiprocessPool._run_in_process(payload)

    @pytest.mark.asyncio
    async def test_workers_that_dont_stop_are_ended(self, monkeypatch, tmp_path):
        monkeypatch.setattr(MultiprocessPool, '_CANCEL_GRACE', 0.5)
        marker = tmp_path / 'marker'
        pool, records = recorded(MultiprocessPool, max_jobs=1)
        with pytest.raises(ValueError):
            async with pool:
                pool.submit(Blocks, MarksConfig(marker=marker, seconds=30), job_ids=['a'])
                asyncio.create_task(pool.launch())
                await until(marker.exists)
                start = time.monotonic()
                raise ValueError
        assert time.monotonic() - start < 10
        assert pool.status == {'a': JobStatus.CANCELLED}
        warnings = records.messages(logging.WARNING)
        assert 'Cancelling 1 running jobs; waiting up to 0.5 s for them to stop' in warnings
        assert "Ending 1 workers that didn't stop" in warnings

    @pytest.mark.asyncio
    async def test_ending_workers_without_their_processes(self):
        # `ProcessPoolExecutor._processes` is private: without it, the pool can only wait
        pool, records = recorded(MultiprocessPool)
        await pool._end_workers(object(), busy=2)
        assert "2 jobs didn't stop within 15 s; waiting for their workers to finish" in records.messages(
            logging.WARNING
        )

    @pytest.mark.asyncio
    async def test_a_failed_listener_is_logged_on_exit(self):
        # Its error isn't raised again on exit: with Python 3.10, that was the Ctrl+C that had already reached
        #  `asyncio.run()`, and it broke the pool's exit
        pool, records = recorded(MultiprocessPool)

        async def fails():
            raise InterruptedError('lost')

        pool._listener = asyncio.ensure_future(fails())
        await asyncio.sleep(0)
        await pool._stop_listener()
        assert pool._listener is None
        assert "Log listener stopped early: InterruptedError('lost')" in records.messages(logging.WARNING)

    def test_ctrl_c_is_left_to_the_parent(self, tmp_path):
        # Ctrl+C reaches every process on the console (or in the terminal's process group); a worker waiting for work
        #  and the manager used to die of it, which broke the pool. Here the parent takes it and goes on.
        done = run_ctrl_c_script(
            tmp_path,
            """
            import asyncio

            from tests.jobs.helpers import Naps, until
            from xtl.jobs.pools import MultiprocessPool

            received = []


            async def main():
                async with MultiprocessPool(max_jobs=2) as pool:
                    pool.submit(Naps, job_ids=['before'])
                    await pool.launch()  # its worker now waits for work
                    state = pool.get_state('shared')
                    signal.signal(signal.SIGINT, lambda *args: received.append(True))
                    ctrl_c()
                    await until(lambda: received)
                    await asyncio.sleep(0.5)
                    state['x'] = 1  # the manager is still there
                    pool.submit(Naps, job_ids=['after'])
                    (result,) = await pool.launch()
                    print('after:', result.success, repr(result.error))


            if __name__ == '__main__':
                asyncio.run(main())
            """,
        )
        assert done.returncode == 0, done.stderr
        assert 'after: True None' in done.stdout, done.stdout + done.stderr

    @pytest.mark.parametrize('delay', [0.1, 0.4])
    def test_ctrl_c_while_the_workers_start(self, tmp_path, delay):
        # A worker started with spawn imports xtl for a second or so before its initializer runs; Ctrl+C then used to
        #  kill it, which broke the pool
        done = run_ctrl_c_script(
            tmp_path,
            """
            import asyncio, sys

            from tests.jobs.helpers import Naps
            from xtl.jobs.pools import MultiprocessPool


            async def main(delay):
                async with MultiprocessPool(max_jobs=4) as pool:
                    pool.submit(Naps, [None] * 8, job_ids=[f'slow{i}' for i in range(8)])
                    launch = asyncio.ensure_future(pool.launch())
                    await asyncio.sleep(delay)
                    ctrl_c()
                    await launch


            if __name__ == '__main__':
                try:
                    asyncio.run(main(float(sys.argv[1])))
                except KeyboardInterrupt:
                    print('interrupted')
            """,
            str(delay),
        )
        assert done.returncode == 0, done.stderr
        assert 'interrupted' in done.stdout
        assert 'Traceback' not in done.stderr, done.stderr

    @pytest.mark.asyncio
    async def test_workers_and_manager_ignore_ctrl_c_from_their_start(self):
        async with MultiprocessPool() as pool:
            assert issubclass(pool._executor._mp_context.Process, _ShieldedStart)
            assert issubclass(pool._ipc._manager._ctx.Process, _ShieldedStart)

    def test_ctrl_c_stops_the_jobs(self, tmp_path):
        # Only the parent acts on Ctrl+C, and the workers stop their jobs
        marker = tmp_path / 'marker'
        done = run_ctrl_c_script(
            tmp_path,
            """
                import asyncio, sys
                from pathlib import Path

                from tests.jobs.helpers import Naps, until
                from tests.jobs.pools.helpers import Marks, MarksConfig
                from xtl.jobs.pools import MultiprocessPool
                from xtl.jobs.results import JobStatus


                async def main(marker):
                    async with MultiprocessPool(max_jobs=2) as pool:
                        # A job that ends at once leaves its worker waiting for work, the other one runs
                        pool.submit(Naps, job_ids=['quick'])
                        pool.submit(Marks, MarksConfig(marker=marker, seconds=30), job_ids=['slow'])
                        launch = asyncio.ensure_future(pool.launch())
                        await until(lambda: marker.exists() and pool.status['quick'] == JobStatus.DONE)
                        ctrl_c()
                        await launch


                if __name__ == '__main__':
                    try:
                        asyncio.run(main(Path(sys.argv[1])))
                    except KeyboardInterrupt:
                        print('interrupted')
            """,
            str(marker),
        )
        assert done.returncode == 0, done.stderr
        assert 'interrupted' in done.stdout
        assert 'BrokenProcessPool' not in done.stderr
        assert 'handle is closed' not in done.stderr
        assert marker.read_text() == 'cancelled'

    def test_results_that_survive_pickling_are_left_alone(self):
        results = JobResults(job_id='a', data={'x': 1}, error=ValueError('fine'))
        assert _picklable_results(results, logging.getLogger('guard')) is results
        assert _picklable_results(None, logging.getLogger('guard')) is None

    def test_summary_that_does_not_survive_pickling(self):
        # Dropped, but the job has still succeeded
        results = JobResults(job_id='a', data=1, summary=Picky('summary', code=7))
        fixed = _picklable_results(results, logging.getLogger('guard'))
        assert (fixed.data, fixed.summary, fixed.success) == (1, None, True)

    def test_worker_error_survives_pickling(self):
        error = WorkerError('text', error_type='pkg.Cls', traceback='Traceback ...')
        restored = pickle.loads(pickle.dumps(error))
        assert (str(restored), restored.error_type, restored.traceback) == ('pkg.Cls: text', 'pkg.Cls', 'Traceback ...')

    @pytest.mark.asyncio
    async def test_flush_logs_gives_up_after_a_while(self):
        pool, records = recorded(MultiprocessPool)
        async with pool:
            await pool._stop_listener()
            await pool._flush_logs()  # no listener: nothing to wait for
            pool._listener = asyncio.create_task(asyncio.sleep(30))  # a listener that doesn't read the queue
            await pool._flush_logs(timeout=0.05)
            pool._listener.cancel()
            pool._listener = None
        assert pool._flushes == {}
        assert 'Log listener did not catch up within 0 s' in records.messages(logging.WARNING)

    @pytest.mark.asyncio
    async def test_stop_listener_gives_up_after_a_while(self, monkeypatch):
        wait_for = asyncio.wait_for
        monkeypatch.setattr(asyncio, 'wait_for', lambda awaitable, timeout: wait_for(awaitable, timeout=0.05))
        pool, records = recorded(MultiprocessPool)
        await pool._stop_listener()  # not started: nothing to stop
        pool._listener = listener = asyncio.create_task(asyncio.sleep(30))
        await pool._stop_listener()
        assert listener.cancelled()
        assert pool._listener is None
        assert 'Log listener did not shut down within timeout' in records.messages(logging.WARNING)

    @pytest.mark.parametrize('identity, renamed', [((3,), 'Process2'), ((), 'Process0')])
    def test_rename_current_process(self, monkeypatch, identity, renamed):
        import multiprocessing

        process = multiprocessing.current_process()
        monkeypatch.setattr(process, '_identity', identity)
        monkeypatch.setattr(process, 'name', process.name)
        MultiprocessPool._rename_current_process()
        assert process.name == renamed
