"""
Tests for the pool with a live display: its progress bar, its log panel, and how it wraps a pool. How it handles
`logging` is in ``test_logging.py``.
"""

import asyncio
from datetime import datetime
import io
import logging
from pathlib import Path
import re

import pytest
from typer import BadParameter

from tests.jobs.helpers import Failing, Naps, SlowToStop, Talker, until
from tests.tui.test_live import Terminal
from xtl import settings
from xtl.jobs.logging import NOT_LIVE
from xtl.jobs.pools import MultiprocessPool, SimplePool
from xtl.shared.cli import Caller
from xtl.shared.cli.logging import CommandLog
from xtl.tui.console import ConsoleIO
from xtl.tui.live_pool import LivePool, LogPanel, PoolDisplay
from xtl.tui.logging.handlers import BufferingHandler
from xtl.tui.pool_progress import PoolCounts, PoolState
from xtl_core.system.compatibility import OS_WINDOWS


def console(**kwargs) -> ConsoleIO:
    return ConsoleIO(file=io.StringIO(), width=100, **kwargs)


def live(pool_type: str = 'async', **kwargs) -> LivePool:
    return LivePool(console=kwargs.pop('console', None) or console(), pool_type=pool_type, max_jobs=2, **kwargs)


def output(c: ConsoleIO) -> str:
    return c.file.getvalue()


def quoted(path: Path) -> str:
    """A path with spaces, as a shell needs it."""
    return f'"{path}"' if OS_WINDOWS else f"'{path}'"


class TestCommandLog:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('pool_type', ['async', 'threads', 'processes'])
    @pytest.mark.parametrize('is_terminal', [True, False])
    async def test_messages_of_the_jobs(self, monkeypatch, tmp_path, pool_type, is_terminal):
        monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path))
        root_handlers = list(logging.root.handlers)
        c = console(force_terminal=is_terminal)
        with CommandLog(Caller('xtl.test'), [], datetime.now().astimezone()) as log:
            async with live(pool_type, console=c) as pool:
                pool.submit(Talker, job_ids=['a'])
                pool.submit(Failing, job_ids=['b'])
                await pool.launch()
                logging.getLogger('library').warning('from a library')
        assert logging.root.handlers == root_handlers

        text = log.path.read_text(encoding='utf-8')
        # Each message once
        for message in ('info from a', 'warning from a', 'boom', 'from a library'):
            (line,) = [line for line in text.splitlines() if message in line]
            assert re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} (INFO|WARNING|ERROR) +\[', line)
        assert 'debug from a' not in text
        # The errors aren't printed again, but how to see them, in one line for copying
        _, _, end = output(c).rpartition('1 of 2 jobs failed')
        assert end.endswith(f'\nTo see the errors:\n  xtl.admin logs show {log.path} --errors\n')
        assert 'boom' not in end
        assert '1 of 2 jobs failed' in text and 'To see the errors' not in text
        # No display
        assert 'Waiting for' not in text and 'Job logs' not in text
        # Where the logs of the jobs are is only for the log
        assert text.count('Job log: none') == 2
        assert text.count('Job finished: completed') == text.count('Job finished: failed') == 1
        assert 'Job log:' not in output(c) and 'Job finished:' not in output(c)

    def test_messages_that_are_not_shown_live(self):
        buffer = BufferingHandler()
        logger = logging.Logger('job')
        logger.addHandler(buffer)
        logger.info('shown')
        logger.info('hidden', extra=NOT_LIVE)
        assert [r.getMessage() for r in buffer.tail_records()] == ['shown']


class TestLogPanel:
    def test_waiting_for_logs(self):
        c = console()
        c.print(LogPanel(handler=BufferingHandler(), console=c, title='Job logs'))
        assert 'Waiting for logs...' in output(c)

    def test_shows_the_latest_records(self):
        c, handler = console(), BufferingHandler(tail_size=2)
        for i in range(3):
            handler.handle(logging.makeLogRecord({'msg': f'record {i}', 'job': 'Talker|1', 'levelno': 20}))
        c.print(LogPanel(handler=handler, console=c, log_fmt='[%(job)s] %(message)s'))
        assert 'record 0' not in output(c)
        assert 'record 1' in output(c) and 'record 2' in output(c)

    @pytest.mark.parametrize('height, expected', [(12, 8), (24, 20), (50, 20)])
    @pytest.mark.parametrize('length', [1, 30])
    def test_fits_in_the_terminal(self, height, expected, length):
        c, handler = console(height=height), BufferingHandler(tail_size=LogPanel.MAX_LINES)
        for i in range(30):
            message = ' '.join([f'record-{i}'] * length)
            handler.handle(
                logging.makeLogRecord({'msg': message, 'job': 'Talker|1', 'levelno': 20, 'levelname': 'INFO'})
            )
        panel = LogPanel(handler=handler, console=c, lines_below=1, log_fmt='[%(job)s] %(message)s')
        assert panel.max_lines == expected
        c.print(panel)
        lines = output(c).splitlines()
        assert len(lines) == expected + 2
        # The latest ones, up to their end
        assert 'record-29' in lines[-2]
        assert 'record-0' not in output(c)

    def test_the_same_in_each_frame(self):
        c, handler = console(), BufferingHandler()
        for i in range(3):
            handler.handle(logging.makeLogRecord({'msg': f'record {i}', 'job': 'Talker|1', 'levelno': 20}))
            handler._tail[-1].created = 0.0
        panel = LogPanel(handler=handler, console=c, log_fmt='[%(job)s] %(message)s')
        # The time is only shown for the first of the messages in the same second, also if it was drawn before
        with c.capture() as first:
            c.print(panel)
        with c.capture() as second:
            c.print(panel)
        assert first.get() == second.get()
        assert len(re.findall(r'\d\d:\d\d:\d\d', first.get())) == 1

    def test_replay_of_all_errors(self):
        c, handler = console(), BufferingHandler(tail_size=2)
        for i, level in enumerate((logging.ERROR, logging.INFO, logging.INFO, logging.INFO)):
            handler.handle(logging.makeLogRecord({'msg': f'record {i}', 'job': 'Talker|1', 'levelno': level}))
        LogPanel(handler=handler, console=c, log_fmt='[%(job)s] %(message)s').replay(handler.errors())
        assert 'record 0' in output(c)
        assert 'record 3' not in output(c)
        handler.clear()
        assert handler.errors() == handler.tail_records() == []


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

    @pytest.mark.parametrize(
        'verbose, threading_debug, fmt',
        [
            (0, False, '[%(job)s] %(message)s'),
            (2, False, '[%(name)s] %(message)s'),
            (0, True, '[%(name)s<%(processName)s:%(threadName)s>] %(message)s'),
        ],
    )
    def test_log_format(self, monkeypatch, verbose, threading_debug, fmt):
        monkeypatch.setattr(settings.jobs, 'threading_debug', threading_debug)
        assert PoolDisplay(console(verbose=verbose)).log_panel._renderer._formatter._fmt == fmt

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
    @pytest.mark.parametrize('height', [12, 24, 50])
    async def test_display_fits_in_the_terminal(self, height):
        terminal = Terminal(width=100, height=height)
        c = ConsoleIO(file=terminal, force_terminal=True, legacy_windows=False, width=100, height=height)
        c.print('before')
        async with live(console=c) as pool:
            pool.submit(Naps, job_ids=['a'])
            await pool.launch()
            for i in range(30):
                logging.getLogger('library').warning(' '.join([f'message-{i}'] * 30))
            pool._display.live.refresh()
            screen = terminal.screen
            # The end of the latest message, and below it the progress bar
            assert 'message-29' in screen[-3]
            assert screen[-1][2:].startswith('Running ━') and '100% 1/1' in screen[-1]
            assert len(screen) <= height
        # Nothing of it is left
        assert [line for line in terminal.scrolled + terminal.screen if line] == ['before']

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


class TestSharedDisplay:
    @staticmethod
    def terminal() -> tuple[Terminal, ConsoleIO]:
        terminal = Terminal(width=100, height=30)
        c = ConsoleIO(file=terminal, force_terminal=True, legacy_windows=False, width=100, height=30, verbose=1)
        return terminal, c

    @pytest.mark.asyncio
    async def test_one_panel_and_a_bar_for_each_pool(self):
        terminal, c = self.terminal()
        async with live(console=c, label='Plotting') as outer:
            display = outer._display
            async with live(console=c, label='Merging [all]') as inner:
                assert inner._display is display
                inner.submit(Talker, job_ids=['Talker-a'])
                await inner.launch()
                outer.submit(Talker, job_ids=['Talker-b'])
                await outer.launch()
                display.live.refresh()
                screen = terminal.screen
                assert sum('Job logs' in line for line in screen) == 1
                assert screen[-2][2:].startswith('Plotting      |    waiting ━')
                assert screen[-1][2:].startswith('Merging [all] |    waiting ━')
                # Below each other
                assert screen[-2].index('100%') == screen[-1].index('100%')
                assert sum('[Merging [all]][Talker-a] info from Talker-a' in line for line in screen) == 1
                assert sum('[Plotting][Talker-b] info from Talker-b' in line for line in screen) == 1
            # The messages stay, the bar goes
            display.live.refresh()
            screen = terminal.screen
            assert 'Plotting |    waiting ━' in screen[-1] and '─' in screen[-2]
            assert any('info from Talker-a' in line for line in screen)
        assert not c.is_live
        assert not any(terminal.screen + terminal.scrolled)

    @pytest.mark.asyncio
    async def test_default_label_is_only_at_the_bar(self):
        terminal, c = self.terminal()
        async with live(console=c) as outer:
            async with live(console=c, label='Merging') as inner:
                for pool in (outer, inner):
                    pool.submit(Talker, job_ids=['Talker-a'])
                    pool.submit(Failing, job_ids=['b'])
                    await pool.launch()
                inner._display.live.refresh()
                screen = terminal.screen
                assert screen[-2][2:].startswith('Running |') and screen[-1][2:].startswith('Merging |')
                messages = [line for line in screen if 'info from Talker-a' in line]
                assert ['[Merging]' in line for line in messages] == [False, True]
        lines = [line.strip() for line in terminal.scrolled + terminal.screen]
        assert '1 of 2 jobs failed' in lines and 'Merging: 1 of 2 jobs failed' in lines

    @pytest.mark.asyncio
    async def test_pools_can_leave_in_any_order(self):
        terminal, c = self.terminal()
        root_handlers = list(logging.root.handlers)
        first, second = live(console=c, label='First'), live(console=c, label='Second')
        await first.__aenter__()
        await second.__aenter__()
        await first.__aexit__(None, None, None)
        assert c.is_live
        second.submit(Talker, job_ids=['Talker-a'])
        await second.launch()
        second._display.live.refresh()
        assert 'Second |    waiting ━' in terminal.screen[-1]
        assert any('info from Talker-a' in line for line in terminal.screen)
        await second.__aexit__(None, None, None)
        assert not c.is_live
        assert logging.root.handlers == root_handlers
        # The next one is on its own again
        async with live(console=c) as pool:
            assert pool._display is not second._display
            assert not pool._display._is_shared

    @pytest.mark.asyncio
    async def test_errors_are_printed_once_the_display_is_closed(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        c = console()
        async with live(console=c, label='Plotting') as outer:
            for job_id in ('a', 'b'):
                async with live(console=c, label='Merging') as inner:
                    inner.submit(Failing, configs=[None, None], job_ids=[job_id, f'{job_id}2'])
                    await inner.launch()
            async with live(console=c, label='Quiet', print_job_errors=False) as quiet:
                quiet.submit(Failing, job_ids=['c'])
                await quiet.launch()
            assert 'failed' not in output(c)
            outer.submit(Naps, job_ids=['d'])
            await outer.launch()
        # Together for pools that do the same
        assert 'Merging: 4 of 4 jobs failed' in output(c)
        assert 'Plotting: ' not in output(c) and 'Quiet' not in output(c)
        assert output(c).count('Job failed due to an exception: boom') == 4
        # No files
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_command_log_gets_each_message_once(self, monkeypatch, tmp_path):
        monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path / 'with space'))
        c = console()
        with CommandLog(Caller('xtl.test'), [], datetime.now().astimezone()) as log:
            async with live(console=c, label='Plotting') as outer:
                async with live(console=c, label='Merging') as inner:
                    inner.submit(Talker, job_ids=['a'])
                    inner.submit(Failing, job_ids=['b'])
                    await inner.launch()
                    logging.getLogger('library').warning('from a library')
                outer.submit(Talker, job_ids=['c'])
                await outer.launch()
        text = log.path.read_text(encoding='utf-8')
        for message in ('info from a', 'info from c', 'boom', 'from a library'):
            assert sum(message in line for line in text.splitlines()) == 1
        assert output(c) == (
            f'Merging: 1 of 2 jobs failed\nTo see the errors:\n  xtl.admin logs show {quoted(log.path)} --errors\n'
        )

    @pytest.mark.asyncio
    async def test_interrupt(self):
        c = console()
        with pytest.raises(KeyboardInterrupt):
            async with live(console=c):
                async with live(console=c):
                    raise KeyboardInterrupt
        assert output(c).count('Ctrl+C received') == output(c).count('User cancelled') == 1
        assert not c.is_live
