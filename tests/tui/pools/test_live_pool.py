"""
Tests for the pool with a live display, and how it wraps a pool. How it handles `logging` is in
``tests/jobs/test_logging.py``.
"""

import asyncio
import logging

import pytest
from typer import BadParameter

from tests.jobs.helpers import Failing, Naps, SlowToStop, Talker, until
from tests.tui.pools.helpers import console, live, output
from xtl.jobs.pools import MultiprocessPool, SimplePool
from xtl.tui.pools.live_pool import LivePool
from xtl.tui.pools.progress import PoolCounts, PoolState


class TestLivePool:
    def test_pool(self, monkeypatch):
        assert type(LivePool(console=console())._pool) is SimplePool
        assert type(live('processes')._pool) is MultiprocessPool
        assert live()._pool._logger_config.level == logging.INFO
        assert live(console=console(debug=True))._pool._logger_config.level == logging.DEBUG
        assert live(progress=False)._progress is None

    @pytest.mark.asyncio
    async def test_title(self):
        async with live() as pool:
            assert pool._display.log_panel.title == 'Job logs'
        async with console().get_pool('async', title='Merging') as pool:
            assert pool._display.log_panel.title == 'Merging'
            # Shared by all
            async with pool._console.get_pool('async', title='Other'):
                assert pool._display.log_panel.title == 'Merging'

    @pytest.mark.asyncio
    async def test_results_like_the_pool(self):
        async with live() as pool:
            pool.submit(Naps, configs=[None, None], job_ids=['slow', 'fast'])
            first = await pool.launch()
            pool.submit(Naps, job_ids=['c'])
            second = await pool.launch()
            streamed = [r async for r in await pool.launch('stream')]
        # Submission order, and only the jobs of each launch
        assert [r.data for r in first] == ['slow', 'fast']
        assert [r.data for r in second] == ['c']
        assert streamed == []

    @pytest.mark.asyncio
    async def test_launch_mode(self):
        async with live() as pool:
            with pytest.raises(BadParameter, match="`mode` must be one of: 'all', 'stream'"):
                await pool.launch('some')

    @pytest.mark.asyncio
    async def test_progress_follows_the_status(self):
        async with live() as pool:
            pool.submit(Naps, job_ids=['a'])
            pool.submit(Failing, job_ids=['b'])
            assert pool._progress.state == PoolState.STARTING
            await pool.launch()
            assert pool._progress.counts() == PoolCounts(done=1, failed=1, running=0, total=2)
            assert pool._progress.state == PoolState.WAITING

    @pytest.mark.asyncio
    async def test_cancelled_launch(self, monkeypatch):
        monkeypatch.setattr(SlowToStop, 'started', 0)
        async with live() as pool:
            pool.submit(SlowToStop, configs=[None] * 2)
            launch = asyncio.ensure_future(pool.launch())
            await until(lambda: SlowToStop.started == 2)
            launch.cancel()
            # The launch waits for a job to stop, but the display says it at once
            await asyncio.sleep(0.05)
            assert not launch.done()
            assert pool._progress.state == PoolState.CANCELLING
            # The jobs that are cancelled haven't failed
            assert pool._progress.counts() == PoolCounts(done=0, failed=0, running=2, total=2)
            with pytest.raises(asyncio.CancelledError):
                await launch
            await until(lambda: pool._progress.counts().running == 0)
            assert pool._progress.counts() == PoolCounts(done=0, failed=0, running=0, total=2)
            # The pool can go on, e.g. after a timeout
            pool.submit(Naps, job_ids=['a'])
            (result,) = await pool.launch()
            assert result.success and pool._progress.state == PoolState.WAITING

    @pytest.mark.asyncio
    async def test_primitives_come_from_the_pool(self):
        async with live() as pool:
            assert pool.get_lock() is pool._pool.get_lock()
            assert pool.get_queue('q') is pool._pool.get_queue('q')
            assert pool.get_state('s') is pool._pool.get_state('s')

    @pytest.mark.asyncio
    async def test_resources_in_the_subtitle(self):
        async with live(console=console(verbose=1)) as pool:
            assert pool._display.log_panel.subtitle.startswith('J:2|T:')
        async with live() as pool:
            assert pool._display.log_panel.subtitle is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize('terminal', [False, True])
    async def test_failed_jobs_print_their_errors(self, monkeypatch, terminal):
        c = console(force_terminal=terminal)
        asked = []
        monkeypatch.setattr(c, 'confirm', lambda question, **kwargs: asked.append(question) or True)
        async with live(console=c) as pool:
            pool.submit(Talker, job_ids=['a'])
            pool.submit(Failing, job_ids=['b'])
            await pool.launch()
        assert asked == []
        # Below the live display, which shows all logs while it is there
        assert '1 of 2 jobs failed' in output(c)
        end = output(c).rpartition('jobs failed')[2]
        assert 'Job failed due to an exception: boom' in end
        assert 'INFO' not in end and 'WARNING' not in end
        assert 'xtl.log' in end

    @pytest.mark.asyncio
    async def test_job_errors_left_to_the_caller(self):
        c = console()
        async with c.get_pool('async', print_job_errors=False) as pool:
            pool.submit(Failing, job_ids=['b'])
            (result,) = await pool.launch()
        assert not result.success
        assert 'failed' not in output(c) and 'boom' not in output(c)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('print_job_errors', [True, False])
    async def test_errors_include_the_pools_exit(self, print_job_errors):
        c = console()
        with pytest.raises(ValueError):
            async with live(console=c, print_job_errors=print_job_errors):
                raise ValueError
        # They are printed once the pool has exited, with what it said while stopping
        start, _, end = output(c).partition('An error occurred while executing jobs')
        assert 'An exception occurred within the pool context' in end

    @pytest.mark.asyncio
    async def test_interrupt(self):
        c = console()
        with pytest.raises(KeyboardInterrupt):
            async with live(console=c):
                raise KeyboardInterrupt
        assert 'User cancelled the job execution.' in output(c)
        assert 'Traceback' not in output(c)

    @pytest.mark.asyncio
    async def test_interrupt_is_reported_before_the_jobs_stop(self, monkeypatch):
        c = console()
        pool = live(console=c)
        seen = {}
        pool_exit = pool._pool.__aexit__

        async def exiting(*args):
            # The pool stops its jobs now, with the display still up
            seen['said'] = output(c)
            seen['progress'] = pool._progress.state
            seen['live'] = pool._display.live.is_started
            return await pool_exit(*args)

        monkeypatch.setattr(pool._pool, '__aexit__', exiting)
        with pytest.raises(KeyboardInterrupt):
            async with pool:
                raise KeyboardInterrupt
        assert 'Ctrl+C received: stopping the running jobs...' in seen['said']
        assert seen['progress'] == PoolState.CANCELLING
        assert seen['live']

    @pytest.mark.asyncio
    async def test_pool_that_cannot_start(self):
        c = console()
        pool = live(console=c)
        root_handlers = list(logging.root.handlers)
        themes = len(c._theme_stack._entries)
        async with pool:
            pool.submit(Talker)
            await pool.launch()
        with pytest.raises(RuntimeError, match='single-use'):
            async with pool:
                pass
        # The display, the buffer and the theme are gone
        assert not pool._display.live.is_started and not c.is_live
        assert c._pool_display is None
        assert logging.root.handlers == root_handlers
        assert len(c._theme_stack._entries) == themes
