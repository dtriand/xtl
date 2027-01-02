"""
Tests for what every pool does (one suite over the four types), the enum of the pool types, and the proxy that jobs in
workers get.
"""

import asyncio
import logging
import time
import typing

import pytest

from xtl import settings
from tests.jobs.helpers import POOLS, WORKER_POOLS, Failing, Naps, Sleeper, SlowToStop, Talker, until
from tests.jobs.pools.helpers import Blocks, Marks, MarksConfig, Records, recorded, run_ctrl_c_script
from xtl.jobs.config import BatchJobConfig, JobConfig, SiteResources
from xtl.jobs.ipc import AsyncIPCBackend, ThreadedIPCBackend
from xtl.jobs.ipc.base import IPCHandle, IPCHandleNames
from xtl.jobs.jobs import BatchJob, Job
from xtl.jobs.logging import HandlerConfig, JobFileHandlerConfig, LoggerConfig
from xtl.jobs.pools import (
    AsyncPool,
    BasePool,
    JobPool,
    MultiprocessPool,
    PoolType,
    ProxyPool,
    SimplePool,
    ThreadedPool,
)
from xtl.jobs.pools.base import _run_watched
from xtl.jobs.resources import Resources, get_rc_manager
from xtl.jobs.results import JobResults, JobStatus
from xtl.jobs.shells import Shell


class Counter(Job[JobConfig]):
    """Increments a shared counter with a read-modify-write that only a lock makes safe."""

    async def _execute(self):
        state = self.pool.get_state('counter')
        async with self.lock():
            value = state['n']
            await asyncio.sleep(0.001)
            state['n'] = value + 1


class UsesLateLock(Job[JobConfig]):
    async def _execute(self):
        async with self.lock('late'):
            return True


class UsesUnknownLock(Job[JobConfig]):
    async def _execute(self):
        async with self.lock('unknown'):
            return True


class Producer(Job[JobConfig]):
    """Puts its id in the pool's queue `items`, a little after it starts."""

    async def _execute(self):
        await asyncio.sleep(0.05)
        await self.pool.get_queue('items').put(self.job_id)


class ReadsSettings(Job[JobConfig]):
    async def _execute(self):
        return settings.jobs.keep_temp, settings.jobs.permissions.update, settings.dependencies.modules


class Stubborn(Job[JobConfig]):
    """Ignores the first cancellation."""

    async def _execute(self):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(30)


ECHO = {Shell.BASH: 'echo "[$1] [$2]"', Shell.CMD: 'echo [%~1] [%~2]'}

pool_types = pytest.mark.parametrize('pool_cls', POOLS, ids=lambda c: c.__name__)


class TestJobPool:
    @pytest.mark.parametrize(
        'member, cls',
        [
            (JobPool.SIMPLE, SimplePool),
            (JobPool.ASYNC, AsyncPool),
            (JobPool.THREADS, ThreadedPool),
            (JobPool.PROCESSES, MultiprocessPool),
        ],
    )
    def test_get(self, member, cls):
        assert member.get() is cls
        assert JobPool(member.value).get() is cls

    def test_unknown_pool_type(self):
        with pytest.raises(ValueError):
            JobPool('cluster')

    def test_pool_type_names_match_the_enum(self):
        # A type checker can't derive the strings from the enum, so they're written twice
        enum_cls, names = typing.get_args(PoolType)
        assert enum_cls is JobPool
        assert set(typing.get_args(names)) == {member.value for member in JobPool}


class TestBasePool:
    # Construction

    def test_init(self, monkeypatch):
        monkeypatch.setattr(settings.jobs, 'job_digits', 6)
        pool = AsyncPool(max_jobs=3)
        assert len(pool.pool_id) == 6
        assert (pool.name, pool.label) == (None, 'AsyncPool')
        assert pool.resources is None
        assert pool.max_jobs == 3
        assert pool.status == {}
        assert AsyncPool(name='fit').name == 'fit'

    def test_max_jobs_must_be_positive(self):
        with pytest.raises(ValueError, match='`max_jobs` must be at least 1, got 0'):
            AsyncPool(max_jobs=0)

    def test_logger_config_type(self):
        with pytest.raises(TypeError, match='Expected a LoggerConfig instance for `logger_config`, got dict'):
            AsyncPool(logger_config={'level': 10})

    def test_parent_logger(self):
        parent = logging.getLogger('parent_job')
        pool = AsyncPool(parent_logger=parent)
        assert pool.logger.parent is parent
        assert (pool.logger.handlers, pool.logger.propagate) == ([], True)

        records = Records()
        configured = AsyncPool(name='own', parent_logger=parent, logger_config=LoggerConfig(handlers=[records]))
        assert configured.logger.parent is parent
        assert configured.logger.handlers == [records]
        configured.logger.info('mine')
        assert records.records[0].job == 'AsyncPool|own'

    def test_subclass_needs_an_ipc_backend(self):
        with pytest.raises(TypeError, match='must define an `_ipc_cls`'):

            class NoBackend(BasePool):
                pass

        with pytest.raises(TypeError, match='must define an `_ipc_cls`'):

            class WrongBackend(BasePool):
                _ipc_cls = dict

    def test_get_logger(self):
        logger = AsyncPool.get_logger('pool_logger')
        assert len(logger.handlers) == 1
        assert logger.level == logging.INFO
        with pytest.raises(TypeError, match='Expected a LoggerConfig instance, got dict'):
            AsyncPool.get_logger('pool_logger', config={})

    # Context

    @pool_types
    @pytest.mark.asyncio
    async def test_resources_are_granted_and_released(self, pool_cls):
        available = await get_rc_manager().available()
        async with pool_cls(max_jobs=2) as pool:
            assert pool.resources is not None
            assert pool.max_jobs == pool.resources.jobs
            assert await get_rc_manager().available() != available
        assert pool.resources is None
        assert await get_rc_manager().available() == available

    @pytest.mark.asyncio
    async def test_cannot_be_entered_twice(self):
        pool = AsyncPool()
        async with pool:
            with pytest.raises(RuntimeError, match='already in a context manager'):
                await pool.__aenter__()
        with pytest.raises(RuntimeError, match='single-use'):
            await pool.__aenter__()

    @pytest.mark.asyncio
    async def test_primitives_only_in_the_context(self):
        pool = AsyncPool()
        for get in (pool.get_lock, pool.get_queue, pool.get_state):
            with pytest.raises(RuntimeError, match='only available from within the pool context manager'):
                get('x')
        async with pool:
            pool.get_queue('q')
            pool.get_state('s')
            assert pool._build_ipc_handle() is not None
        assert pool._build_ipc_handle() is None
        with pytest.raises(RuntimeError):
            pool.get_lock()

    # Submitting

    @pytest.mark.asyncio
    async def test_submit_only_in_the_context(self):
        with pytest.raises(RuntimeError, match='Jobs submitted outside the pool context'):
            AsyncPool().submit(Talker)

    @pytest.mark.parametrize(
        'job_cls, configs, match',
        [
            (JobConfig, None, 'Expected a subclass of Job'),
            (Talker, 'config', 'Invalid `configs` type: str'),
            (Talker, 3, 'Invalid `configs` type: int'),
        ],
    )
    @pytest.mark.asyncio
    async def test_submit_checks_its_arguments(self, job_cls, configs, match):
        async with AsyncPool() as pool:
            with pytest.raises(TypeError, match=match):
                pool.submit(job_cls, configs=configs)
            with pytest.raises(TypeError):
                pool.submit(Talker, job_id=['a'])  # misspelled

    @pytest.mark.asyncio
    async def test_submit_configs(self):
        async with AsyncPool() as pool:
            config = JobConfig()
            assert [j.config for j in pool.submit(Talker)] == [None]
            assert [j.config for j in pool.submit(Talker, configs=config)] == [config]
            assert len(pool.submit(Talker, configs=(JobConfig() for _ in range(3)))) == 3

    @pytest.mark.asyncio
    async def test_submit_wires_the_job(self):
        async with AsyncPool(name='wired') as pool:
            pool.add_job_handler(JobFileHandlerConfig(), name='file')
            (job,) = pool.submit(Talker, job_ids=['a'])
            assert job.pool is pool
            assert job.logger.parent is pool.logger
            assert list(job._log_handlers) == ['file']
            assert job._log_handlers is not pool._job_handlers
            assert job._pool_label == 'AsyncPool|wired'
            assert pool.status == {'a': JobStatus.SUBMITTED}

    @pytest.mark.asyncio
    async def test_job_ids(self, monkeypatch):
        monkeypatch.setattr(settings.jobs, 'job_digits', 6)
        async with AsyncPool() as pool:
            jobs = pool.submit(Talker, configs=[None] * 10)
            assert [j.job_id for j in jobs][::9] == ['Talker-01', 'Talker-10']
            # Shown as before, also in the names of their loggers
            assert [j.label for j in jobs][::9] == ['Talker|01', 'Talker|10']
            assert jobs[0].logger.name == f'{pool.logger.name}.Talker|01'
            (given, random) = pool.submit(Talker, configs=[None, None], job_ids=['given', None])
            assert given.job_id == 'given'
            assert len(random.job_id) == 6
            with pytest.raises(ValueError, match=r'Length of `job_ids` \(1\) must match length of `configs` \(2\)'):
                pool.submit(Talker, configs=[None, None], job_ids=['one'])

    @pytest.mark.asyncio
    async def test_duplicate_job_ids_raise(self):
        async with AsyncPool(max_jobs=2) as pool:
            pool.submit(Talker, job_ids=['a'])
            with pytest.raises(ValueError, match='unique within the pool, got duplicates: a'):
                pool.submit(Talker, job_ids=['a'])
            with pytest.raises(ValueError, match='got duplicates: b'):
                pool.submit(Talker, configs=[None, None], job_ids=['b', 'b'])
            assert list(pool._jobs) == ['a']

    @pytest.mark.asyncio
    async def test_job_ids_that_cannot_be_file_names_raise(self):
        async with AsyncPool(max_jobs=2) as pool:
            with pytest.raises(ValueError, match='usable in file names and commands'):
                pool.submit(Talker, configs=[None, None], job_ids=['fine', 'Talker|1'])
            # None of them is submitted
            assert pool.status == {}

    @pytest.mark.asyncio
    async def test_generated_job_ids_skip_ids_given_to_other_jobs(self):
        async with AsyncPool(max_jobs=2) as pool:
            pool.submit(Counter, job_ids=['Talker-1'])
            (job,) = pool.submit(Talker)
            assert job.job_id == 'Talker-2'

    @pytest.mark.asyncio
    async def test_pools_at_once_generate_the_same_job_ids(self):
        async with AsyncPool(max_jobs=2) as first, AsyncPool(max_jobs=2) as second:
            first_jobs = first.submit(Talker, configs=[JobConfig(), JobConfig()])
            second_jobs = second.submit(Talker, configs=[JobConfig(), JobConfig()])
            assert [j.job_id for j in first_jobs] == [j.job_id for j in second_jobs] == ['Talker-1', 'Talker-2']
            assert first_jobs[0].logger is not second_jobs[0].logger

    @pool_types
    @pytest.mark.asyncio
    async def test_submit_resources(self, pool_cls):
        async with pool_cls(max_jobs=2) as pool:
            pool.submit(Talker, configs=[JobConfig(resources=Resources(jobs=4, threads=4, processes=1)), None])
            asked, not_asked = pool._submissions.values()
            # A job's request is capped by the pool; a job that asks for nothing gets the pool's
            assert asked.resources == Resources(jobs=4, threads=4, processes=1).cap_to(pool.resources)
            assert not_asked.resources == pool.resources
            results = await pool.launch()
        assert [r.success for r in results] == [True, True]

    @pytest.mark.asyncio
    async def test_batch_job_asks_pool_and_site_apart(self, tmp_path):
        config = BatchJobConfig(
            job_directory=tmp_path,
            resources=Resources(jobs=1, threads=2, processes=1),
            site_resources=SiteResources(cpus=8, memory=16),
        )
        assert '--cpus=8' in config.to_slurm()
        async with AsyncPool(max_jobs=2) as pool:
            pool.submit(BatchJob, configs=[config])
            submission = next(iter(pool._submissions.values()))
            assert submission.resources == Resources(jobs=1, threads=2, processes=1).cap_to(pool.resources)

    @pool_types
    @pytest.mark.asyncio
    async def test_batch_job_in_a_path_with_spaces(self, pool_cls, tmp_path):
        # Its arguments are in its configuration, so they reach worker threads and processes too
        config = BatchJobConfig(job_directory=tmp_path / 'my dir', templates=ECHO, arguments=['x y', "it's"])
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(BatchJob, configs=[config])
            (result,) = await pool.launch()
        assert result.error is None
        assert result.data.stdout.strip() == "[x y] [it's]"

    # Job handlers

    @pytest.mark.asyncio
    async def test_job_handlers(self):
        pool = AsyncPool()
        with pytest.raises(TypeError, match='Expected a HandlerConfig instance, got dict'):
            pool.add_job_handler({}, name='file')
        pool.add_job_handler(JobFileHandlerConfig(), name='file')
        pool.add_job_handler(HandlerConfig(), name='other')
        async with pool:
            (first,) = pool.submit(Talker)
            pool.remove_job_handler('file')
            pool.remove_job_handler('never added')
            (second,) = pool.submit(Talker)
        # Jobs submitted before keep what they got
        assert list(first._log_handlers) == ['file', 'other']
        assert list(second._log_handlers) == ['other']

    # Launching

    @pool_types
    @pytest.mark.asyncio
    async def test_launch(self, pool_cls):
        async with pool_cls(max_jobs=2) as pool:
            pool.submit(Naps, configs=[None, None], job_ids=['a', 'b'])
            results = await pool.launch()
        assert all(isinstance(r, JobResults) for r in results)
        assert [r.data for r in results] == ['a', 'b']

    @pool_types
    @pytest.mark.asyncio
    async def test_launch_stream(self, pool_cls):
        async with pool_cls(max_jobs=2) as pool:
            pool.submit(Naps, configs=[None, None], job_ids=['a', 'b'])
            results = [r async for r in await pool.launch('stream')]
        assert sorted(r.data for r in results) == ['a', 'b']

    @pool_types
    @pytest.mark.asyncio
    async def test_each_launch_runs_new_jobs_only(self, pool_cls):
        async with pool_cls(max_jobs=2) as pool:
            pool.submit(Naps, job_ids=['a'])
            first = await pool.launch()
            pool.submit(Naps, configs=[None, None], job_ids=['b', 'c'])
            second = await pool.launch()
            third = await pool.launch()
            fourth = [r async for r in await pool.launch('stream')]
        assert [r.data for r in first] == ['a']
        assert [r.data for r in second] == ['b', 'c']
        assert third == fourth == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'pool_cls, mode, expected',
        [
            (AsyncPool, 'all', ['slow', 'fast']),  # submission order
            (AsyncPool, 'stream', ['fast', 'slow']),  # completion order
            (SimplePool, 'all', ['slow', 'fast']),
            (SimplePool, 'stream', ['slow', 'fast']),  # one at a time, in submission order
        ],
    )
    async def test_result_order(self, pool_cls, mode, expected):
        async with pool_cls(max_jobs=2) as pool:
            pool.submit(Naps, configs=[None, None], job_ids=['slow', 'fast'])
            if mode == 'all':
                results = await pool.launch()
            else:
                results = [r async for r in await pool.launch('stream')]
        assert [r.data for r in results] == expected

    @pytest.mark.asyncio
    async def test_launch_checks_its_arguments(self):
        with pytest.raises(RuntimeError, match=r'AsyncPool.launch\(\) must be used within the context manager'):
            await AsyncPool().launch()
        async with AsyncPool() as pool:
            with pytest.raises(ValueError, match="Invalid mode: 'some'"):
                await pool.launch('some')

    @pytest.mark.asyncio
    async def test_launch_without_jobs(self):
        pool, records = recorded(AsyncPool)
        async with pool:
            assert await pool.launch() == []
            pool.submit(Naps)
            await pool.launch()
            assert await pool.launch() == []
        assert records.messages(logging.WARNING) == [
            'No jobs submitted to pool',
            'No jobs submitted to pool since the last launch',
        ]

    @pytest.mark.asyncio
    async def test_launch_turns_errors_of_the_pool_into_results(self, monkeypatch):
        async def breaks(self, submission):
            raise OSError('cannot reach the worker')

        monkeypatch.setattr(AsyncPool, '_execute_submission', breaks)
        pool, records = recorded(AsyncPool)
        async with pool:
            pool.submit(Talker, job_ids=['a'])
            (result,) = await pool.launch()
        assert (result.job_id, type(result.error)) == ('a', OSError)
        assert pool.status == {'a': JobStatus.FAILED}
        assert 'Job a failed with exception: cannot reach the worker' in records.messages(logging.ERROR)

    # Status

    @pool_types
    @pytest.mark.asyncio
    async def test_status_of_finished_jobs(self, pool_cls):
        async with pool_cls(max_jobs=2) as pool:
            pool.submit(Naps, job_ids=['a'])
            pool.submit(Failing, job_ids=['b'])
            assert pool.status == {'a': JobStatus.SUBMITTED, 'b': JobStatus.SUBMITTED}
            await pool.launch()
        # Still readable after the pool exits
        assert pool.status == {'a': JobStatus.DONE, 'b': JobStatus.FAILED}
        counts = pool.counts()
        assert set(counts) == set(JobStatus)
        assert (counts[JobStatus.DONE], counts[JobStatus.FAILED], sum(counts.values())) == (1, 1, 2)

    @pool_types
    @pytest.mark.asyncio
    async def test_status_queued_running_and_cancelled(self, pool_cls):
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(Sleeper, configs=[None, None], job_ids=['first', 'second'])
            launch = asyncio.create_task(pool.launch())
            for _ in range(100):  # until the first job has its slot (a process pool starts its workers first)
                await asyncio.sleep(0.02)
                if pool.status['first'] == JobStatus.RUNNING:
                    break
            assert pool.status == {'first': JobStatus.RUNNING, 'second': JobStatus.QUEUED}
            launch.cancel()
            with pytest.raises(asyncio.CancelledError):
                await launch
            # Running or waiting for a slot, both are dropped
            assert pool.status == {'first': JobStatus.CANCELLED, 'second': JobStatus.CANCELLED}

    def test_status_is_a_copy(self):
        pool = AsyncPool()
        pool.status['x'] = JobStatus.DONE
        pool.counts()[JobStatus.DONE] = 5
        assert pool.status == {} and pool.counts()[JobStatus.DONE] == 0

    # Exit

    @pool_types
    @pytest.mark.asyncio
    async def test_cancellation_propagates(self, pool_cls):
        after_block = False

        async def run():
            nonlocal after_block
            async with pool_cls(max_jobs=1) as pool:
                pool.submit(Sleeper)
                await pool.launch()
            after_block = True

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(run(), timeout=0.5)
        assert not after_block

    @pytest.mark.asyncio
    async def test_exceptions_propagate_and_cancel_the_jobs(self):
        pool, records = recorded(AsyncPool, max_jobs=1)
        with pytest.raises(ValueError, match='from the block'):
            async with pool:
                pool.submit(Sleeper, job_ids=['a'])
                launch = asyncio.create_task(pool.launch())
                await asyncio.sleep(0.05)
                raise ValueError('from the block')
        assert launch.cancelled() or launch.done()
        assert pool.status == {'a': JobStatus.CANCELLED}
        assert 'An exception occurred within the pool context: ValueError' in records.messages(logging.ERROR)
        assert 'Cancelling 1 running jobs' in records.messages(logging.WARNING)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('pool_cls', [AsyncPool, ThreadedPool])
    async def test_active_jobs(self, pool_cls):
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(SlowToStop, configs=[None, None], job_ids=['a', 'b'])
            assert pool.active_jobs() == set()
            SlowToStop.started = 0
            launch = asyncio.create_task(pool.launch())
            await until(lambda: SlowToStop.started == 1)
            (running,) = pool.active_jobs()
            launch.cancel()
            # A cancelled job in a worker is still active until it has stopped
            await asyncio.sleep(0.1)
            assert pool.active_jobs() == {running}
            await until(lambda: not pool.active_jobs())

    @pytest.mark.parametrize('pool_cls', POOLS, ids=lambda c: c.__name__)
    @pytest.mark.parametrize('mode', ['all', 'stream'])
    @pytest.mark.asyncio
    async def test_result_callback(self, pool_cls, mode):
        ended = []
        pool, records = recorded(pool_cls, max_jobs=2)

        def fails(result):
            raise RuntimeError('broken callback')

        pool.add_result_callback(fails)
        pool.add_result_callback(
            lambda result: ended.append((result.job_id, result.success, pool.status[result.job_id]))
        )
        async with pool:
            pool.submit(Naps, job_ids=['a'])
            pool.submit(Failing, job_ids=['b'])
            results = await pool.launch(mode)
            if mode == 'stream':
                results = [result async for result in results]
        assert sorted(ended) == [('a', True, JobStatus.DONE), ('b', False, JobStatus.FAILED)]
        # An error in one changes nothing
        assert {result.job_id: result.success for result in results} == {'a': True, 'b': False}
        assert 'Could not report the results of job a: broken callback' in records.messages(logging.WARNING)

    @pytest.mark.asyncio
    async def test_no_result_callback_for_cancelled_jobs(self):
        ended = []
        pool, _ = recorded(AsyncPool, max_jobs=1)
        pool.add_result_callback(ended.append)
        with pytest.raises(ValueError):
            async with pool:
                pool.submit(Sleeper, configs=[None] * 2, job_ids=['a', 'b'])
                asyncio.create_task(pool.launch())
                await until(lambda: pool.status['a'] == JobStatus.RUNNING)
                raise ValueError
        assert ended == []

    @pytest.mark.asyncio
    async def test_interrupt(self):
        pool, records = recorded(AsyncPool)
        with pytest.raises(KeyboardInterrupt):
            async with pool:
                raise KeyboardInterrupt
        assert 'Pool execution was interrupted by user' in records.messages(logging.ERROR)

    @pytest.mark.asyncio
    async def test_exit_waits_a_while_for_jobs_to_stop(self, monkeypatch):
        wait = asyncio.wait
        monkeypatch.setattr(asyncio, 'wait', lambda tasks, timeout=None: wait(tasks, timeout=0.05))
        pool, records = recorded(AsyncPool, max_jobs=1)
        with pytest.raises(ValueError):
            async with pool:
                pool.submit(Stubborn, job_ids=['a'])
                asyncio.create_task(pool.launch())
                await asyncio.sleep(0.05)
                raise ValueError
        # Cancelled again after the wait
        assert pool.status == {'a': JobStatus.CANCELLED}
        assert records.messages(logging.WARNING).count('Job was cancelled') == 1

    @pytest.mark.parametrize('pool_cls', WORKER_POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_exit_keeps_the_event_loop_going(self, pool_cls, tmp_path):
        marker = tmp_path / 'marker'
        ticks = []

        async def ticker():
            while True:
                ticks.append(time.monotonic())
                await asyncio.sleep(0.02)

        with pytest.raises(ValueError):
            async with pool_cls(max_jobs=1) as pool:
                pool.submit(Blocks, MarksConfig(marker=marker, seconds=2), job_ids=['a'])
                asyncio.create_task(pool.launch())
                await until(marker.exists)
                ticking = asyncio.create_task(ticker())
                await asyncio.sleep(0)  # until the first tick
                raise ValueError
        ticking.cancel()
        ticks.append(time.monotonic())
        # The exit takes the 2 s of the job, and the loop goes on meanwhile; a slow machine may pause it for a moment
        assert max(b - a for a, b in zip(ticks, ticks[1:])) < 1
        assert pool._executor is None
        assert pool.status == {'a': JobStatus.CANCELLED}

    @pytest.mark.parametrize('pool_cls', WORKER_POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_cancellation_reaches_jobs_in_workers(self, pool_cls, tmp_path):
        marker = tmp_path / 'marker'
        pool, records = recorded(pool_cls, max_jobs=1)

        async def run():
            async with pool:
                pool.submit(Marks, MarksConfig(marker=marker), job_ids=['a'])
                await pool.launch()

        task = asyncio.create_task(run())
        await until(marker.exists)
        start = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The job is stopped, not left to run its 10 s, and the pool says so before the job does
        assert time.monotonic() - start < 3
        assert marker.read_text() == 'cancelled'
        assert pool.status == {'a': JobStatus.CANCELLED}
        warnings = records.messages(logging.WARNING)
        said = warnings.index('Cancelling 1 running jobs; waiting up to 15 s for them to stop')
        assert said < warnings.index('Cancellation received, stopping') < warnings.index('Job was cancelled')

    @pytest.mark.parametrize('pool_cls', WORKER_POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_jobs_in_workers_get_the_reason(self, pool_cls, tmp_path):
        marker = tmp_path / 'marker'
        pool, records = recorded(pool_cls, max_jobs=1)
        with pytest.raises(ValueError):
            async with pool:
                pool.submit(Marks, MarksConfig(marker=marker), job_ids=['a'])
                asyncio.create_task(pool.launch())
                await until(marker.exists)
                raise ValueError
        assert marker.read_text() == 'cancelled'
        reason = 'Job cancellation requested with reason: An exception occurred in the pool context'
        assert reason in records.messages(logging.WARNING)

    @pytest.mark.parametrize('pool_cls', WORKER_POOLS, ids=lambda c: c.__name__)
    @pytest.mark.asyncio
    async def test_a_cancelled_launch_stops_jobs_in_workers(self, pool_cls, tmp_path):
        marker = tmp_path / 'marker'
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(Marks, MarksConfig(marker=marker), job_ids=['a'])
            launch = asyncio.create_task(pool.launch())
            await until(marker.exists)
            launch.cancel()
            with pytest.raises(asyncio.CancelledError):
                await launch
        # The pool goes on, and its exit waits for the worker to stop the job
        assert marker.read_text() == 'cancelled'

    @pytest.mark.asyncio
    async def test_threads_that_dont_stop_are_waited_for(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ThreadedPool, '_CANCEL_GRACE', 0.2)
        marker = tmp_path / 'marker'
        pool, records = recorded(ThreadedPool, max_jobs=1)
        start = time.monotonic()
        with pytest.raises(ValueError):
            async with pool:
                pool.submit(Blocks, MarksConfig(marker=marker, seconds=1.5), job_ids=['a'])
                asyncio.create_task(pool.launch())
                await until(marker.exists)
                raise ValueError
        assert time.monotonic() - start >= 1.5
        assert "1 jobs didn't stop within 0.2 s; waiting for their workers to finish" in records.messages(
            logging.WARNING
        )

    @pytest.mark.parametrize('pool', ['ThreadedPool', 'MultiprocessPool'])
    def test_ctrl_c_cancels_batch_jobs(self, tmp_path, pool):
        # The console's or terminal's Ctrl+C doesn't reach a batch file's programs, which would die of it before the
        #  worker cancels the job (failing it): the job is cancelled, and stops them
        done = run_ctrl_c_script(
            tmp_path,
            f"""
            import asyncio, sys

            from tests.jobs.helpers import until
            from xtl.jobs.config import BatchJobConfig
            from xtl.jobs.jobs import BatchJob
            from xtl.jobs.pools import {pool}
            from xtl.jobs.results import JobStatus
            from xtl.jobs.shells import Shell

            python = '"' + sys.executable + '"'
            sleep = python + ' -c "import time; time.sleep(30)"'


            async def main():
                pool = {pool}(max_jobs=2)
                try:
                    async with pool:
                        configs = [BatchJobConfig(templates={{Shell.BASH: sleep, Shell.CMD: sleep}}) for _ in range(2)]
                        pool.submit(BatchJob, configs, job_ids=['a', 'b'])
                        launch = asyncio.ensure_future(pool.launch())
                        await until(lambda: set(pool.status.values()) == {{JobStatus.RUNNING}})
                        await asyncio.sleep(2)  # the programs have started
                        ctrl_c()
                        await launch
                finally:
                    print('status:', sorted(s.value for s in pool.status.values()))


            if __name__ == '__main__':
                try:
                    asyncio.run(main())
                except KeyboardInterrupt:
                    print('interrupted')
            """,
        )
        assert done.returncode == 0, done.stderr
        assert "status: ['cancelled', 'cancelled']" in done.stdout, done.stdout + done.stderr
        assert 'subprocess error' not in done.stdout + done.stderr

    # Settings and shared primitives

    @pool_types
    @pytest.mark.asyncio
    async def test_jobs_see_settings_changed_in_code(self, pool_cls, monkeypatch):
        # A process worker started with spawn reads `xtl.toml` afresh; the job still sees the parent's settings
        monkeypatch.setattr(settings.jobs, 'keep_temp', not settings.jobs.keep_temp)
        monkeypatch.setattr(settings.jobs.permissions, 'update', not settings.jobs.permissions.update)
        monkeypatch.setattr(settings.dependencies, 'modules', ['gcc/12', 'openmpi/4'])
        expected = (settings.jobs.keep_temp, settings.jobs.permissions.update, ['gcc/12', 'openmpi/4'])
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(ReadsSettings)
            (result,) = await pool.launch()
        assert result.error is None
        assert tuple(result.data) == expected

    @pool_types
    @pytest.mark.asyncio
    async def test_default_lock_is_shared(self, pool_cls):
        async with pool_cls(max_jobs=4) as pool:
            state = pool.get_state('counter')
            state['n'] = 0
            pool.submit(Counter, configs=[JobConfig() for _ in range(16)])
            results = await pool.launch()
            assert all(r.success for r in results)
            assert state['n'] == 16

    @pool_types
    @pytest.mark.asyncio
    async def test_caller_reads_the_queue_while_jobs_run(self, pool_cls):
        async with pool_cls(max_jobs=2) as pool:
            q = pool.get_queue('items')
            pool.submit(Producer, configs=[None, None], job_ids=['a', 'b'])
            launch = asyncio.create_task(pool.launch())
            items = [await asyncio.wait_for(q.get(), timeout=30) for _ in range(2)]
            await launch
        assert sorted(items) == ['a', 'b']

    @pytest.mark.asyncio
    @pytest.mark.parametrize('pool_cls', WORKER_POOLS, ids=lambda c: c.__name__)
    async def test_lock_registered_after_submit_is_shared(self, pool_cls):
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(UsesLateLock)
            pool.get_lock('late')
            (result,) = await pool.launch()
        assert result.error is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize('pool_cls', WORKER_POOLS, ids=lambda c: c.__name__)
    async def test_unregistered_lock_raises_in_workers(self, pool_cls):
        async with pool_cls(max_jobs=1) as pool:
            pool.submit(UsesUnknownLock)
            (result,) = await pool.launch()
        assert isinstance(result.error, KeyError)
        assert "pool.get_lock('unknown')" in str(result.error)


class TestProxyPool:
    def test_pool_id(self):
        assert ProxyPool(AsyncIPCBackend()).pool_id == '<proxy>'

    def test_primitives_come_from_the_backend(self):
        backend = ThreadedIPCBackend()
        backend.start()
        handle = backend.to_handle(IPCHandleNames(locks={'l'}, queues={'q'}, states={'s'}))
        backend.get_lock('l'), backend.get_queue('q'), backend.get_state('s')
        proxy = ProxyPool(ThreadedIPCBackend.from_handle(handle))
        assert proxy.get_lock('l').name == 'l'
        proxy.get_state('s')['x'] = 1
        assert backend.get_state('s')['x'] == 1
        assert proxy.get_queue('q') is not None
        # A worker's backend only gives out what the pool registered
        for get in (proxy.get_lock, proxy.get_queue, proxy.get_state):
            with pytest.raises(KeyError, match='was not registered with the pool'):
                get('x')
        backend.stop()


class TestRunWatched:
    class Gone:
        """A shared state whose manager has gone away."""

        def __contains__(self, key):
            raise ConnectionError('gone')

    @pytest.mark.parametrize(
        'ipc', [None, ThreadedIPCBackend.from_handle(IPCHandle({}, {}, {}))], ids=['none', 'empty']
    )
    @pytest.mark.asyncio
    async def test_without_flags_the_job_just_runs(self, ipc):
        result = await _run_watched(Naps(job_id='a'), ipc)
        assert result.data == 'a'

    @pytest.mark.asyncio
    async def test_flags_that_go_away_leave_the_job_running(self):
        ipc = ThreadedIPCBackend.from_handle(IPCHandle({}, {}, {'_xtl_cancel': self.Gone()}))
        result = await _run_watched(Naps(job_id='a'), ipc)
        assert result.data == 'a'
