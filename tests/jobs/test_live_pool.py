"""
Tests for the pool with a live display: its progress bar, its log panel, and how it wraps a pool. How it handles
`logging` is in ``test_logging.py``.
"""

from datetime import datetime
import io
import logging
import re

import pytest
import rich.progress
from typer import BadParameter

from tests.jobs.helpers import Failing, Naps, Talker
from tests.tui.test_live import Terminal
from xtl import settings
from xtl.jobs.logging import NOT_LIVE
from xtl.jobs.pools import AsyncPool, MultiprocessPool, SimplePool
from xtl.jobs.results import JobStatus
from xtl.shared.cli import Caller
from xtl.shared.cli.logging import CommandLog
from xtl.tui.console import ConsoleIO
from xtl.tui.live_pool import JobOverviewColumn, LivePool, LogPanel, PoolProgress
from xtl.tui.logging.handlers import BufferingHandler


def console(**kwargs) -> ConsoleIO:
    return ConsoleIO(file=io.StringIO(), width=100, **kwargs)


def live(pool_type: str = 'async', **kwargs) -> LivePool:
    return LivePool(console=kwargs.pop('console', None) or console(), pool_type=pool_type, max_jobs=2, **kwargs)


def output(c: ConsoleIO) -> str:
    return c.file.getvalue()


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
        # Each message once, also the errors that are printed again at the end
        for message in ('info from a', 'warning from a', 'boom', 'from a library'):
            (line,) = [line for line in text.splitlines() if message in line]
            assert re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} (INFO|WARNING|ERROR) +\[', line)
        assert 'boom' in output(c)
        assert 'debug from a' not in text
        assert 'An error occurred while executing jobs' in text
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


class TestJobOverviewColumn:
    @staticmethod
    def render(**fields) -> str:
        total = fields.pop('total', 4)
        completed = fields.pop('completed', 0)
        task = rich.progress.Task(
            id=0, description='', total=total, completed=completed, _get_time=lambda: 0.0, fields=fields
        )
        return JobOverviewColumn().render(task).plain

    def test_counts(self):
        assert self.render(completed=3, success=2, failed=1) == '2/1/4'
        assert self.render(completed=2, success=2, failed=0) == '2/4'
        assert self.render(completed=1, success=0, failed=1, running=2) == '(2 running) 1/4'

    def test_counts_that_do_not_add_up(self):
        assert self.render(completed=3, success=1, failed=0) == '3/4'
        assert self.render(completed=0) == '0/4'
        assert self.render(completed=0, total=None) == '0/?'


class TestPoolProgress:
    @pytest.mark.asyncio
    async def test_sync(self):
        pool = AsyncPool(max_jobs=2)
        progress = PoolProgress(console=console(), pool=pool)
        progress.sync()
        assert progress._job_task._task.total is None
        async with pool:
            pool.submit(Naps, job_ids=['a'])
            pool.submit(Failing, job_ids=['b'])
            await pool.launch()
        progress.sync()
        task = progress._job_task._task
        assert (task.total, task.completed) == (2, 2)
        assert (task.fields['success'], task.fields['failed'], task.fields['running']) == (1, 1, 0)

    def test_cancelled_jobs_count_as_failed(self):
        pool = AsyncPool()
        pool._set_status('a', JobStatus.CANCELLED)
        progress = PoolProgress(console=console(), pool=pool)
        progress.sync()
        assert progress._job_task._task.fields['failed'] == 1

    def test_description(self):
        progress = PoolProgress(console=console(), pool=AsyncPool())
        assert progress.description == 'Waiting for jobs...'
        progress.start()
        assert progress.description == 'Running jobs'
        progress.description = 'Almost there'
        assert progress.description == 'Almost there'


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

    def test_replay(self, monkeypatch):
        c, handler = console(), BufferingHandler()
        monkeypatch.setattr(handler, '_records', type(handler._records)(maxlen=2))
        for i in range(3):
            handler.handle(logging.makeLogRecord({'msg': f'record {i}', 'job': 'Talker|1', 'levelno': 20}))
        LogPanel(handler=handler, console=c, log_fmt='[%(job)s] %(message)s').replay()
        assert 'Displaying the latest 2 records' in output(c)
        assert 'record 0' not in output(c)
        assert 'record 2' in output(c)

    def test_replay_keeps_all_errors(self, monkeypatch):
        c, handler = console(), BufferingHandler()
        monkeypatch.setattr(handler, '_records', type(handler._records)(maxlen=2))
        for i, level in enumerate((logging.ERROR, logging.INFO, logging.INFO, logging.INFO)):
            handler.handle(logging.makeLogRecord({'msg': f'record {i}', 'job': 'Talker|1', 'levelno': level}))
        panel = LogPanel(handler=handler, console=c, log_fmt='[%(job)s] %(message)s')
        panel.replay(errors_only=True)
        assert 'record 0' in output(c)
        assert 'record 3' not in output(c) and 'Displaying the latest' not in output(c)
        handler.clear()
        assert handler._errors == []


class TestLivePool:
    def test_pool(self, monkeypatch):
        assert type(LivePool(console=console())._pool) is SimplePool
        assert type(live('processes')._pool) is MultiprocessPool
        assert live()._pool._logger_config.level == logging.INFO
        assert live(console=console(debug=True))._pool._logger_config.level == logging.DEBUG
        assert live(progress=False)._progress is None

    def test_title(self):
        assert live()._log_panel._title == 'Job logs'
        c = console()
        c.print(live(console=c, title='Merging')._log_panel)
        assert 'Merging' in output(c)
        assert c.get_pool('async', title='Plotting')._log_panel._title == 'Plotting'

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
        assert live(console=console(verbose=verbose))._log_panel._renderer._formatter._fmt == fmt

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
            await pool.launch()
            pool._progress.sync()
            task = pool._progress._job_task._task
            assert (task.total, task.completed) == (2, 2)
            assert (task.fields['success'], task.fields['failed'], task.fields['running']) == (1, 1, 0)

    @pytest.mark.asyncio
    async def test_primitives_come_from_the_pool(self):
        async with live() as pool:
            assert pool.get_lock() is pool._pool.get_lock()
            assert pool.get_queue('q') is pool._pool.get_queue('q')
            assert pool.get_state('s') is pool._pool.get_state('s')

    @pytest.mark.asyncio
    async def test_resources_in_the_subtitle(self):
        async with live(console=console(verbose=1)) as pool:
            assert pool._log_panel._subtitle.startswith('J:2|T:')
        async with live() as pool:
            assert pool._log_panel._subtitle is None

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
        end = output(c).rpartition('An error occurred while executing jobs')[2]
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
            pool._live.refresh()
            screen = terminal.screen
            # The end of the latest message, and below it the progress bar
            assert 'message-29' in screen[-3]
            assert 'Running jobs' in screen[-1] and '1/1' in screen[-1]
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
        assert 'An error occurred' not in output(c)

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
    async def test_nested_pool_writes_its_logs_without_asking(self, monkeypatch, tmp_path):
        # Under the outer pool's display, a question would be hidden, and waiting for it would block the event loop
        #  that runs the outer pool's jobs
        monkeypatch.chdir(tmp_path)
        c = console(force_terminal=True)
        asked = []
        monkeypatch.setattr(c, 'confirm', lambda question, **kwargs: asked.append(question) or False)
        async with live(console=c) as outer:
            async with live(console=c, title='Merging frames') as inner:
                inner.submit(Failing, job_ids=['b'])
                await inner.launch()
            assert c.is_live
            outer.submit(Naps, job_ids=['a'])
            (result,) = await outer.launch()
        assert result.success
        assert asked == []
        assert not c.is_live
        # In a file of the working directory, named after the pool, not on the console
        (path,) = tmp_path.glob('xtl-merging_frames-*.log')
        assert path.name.endswith(f'-{inner._pool.pool_id}.log')
        logs = path.read_text(encoding='utf-8')
        assert 'ERROR' in logs and 'Job failed due to an exception: boom' in logs
        assert 'Job failed due to an exception: boom' not in output(c)
        assert 'Job logs written to' in output(c) and path.name in output(c)

    @pytest.mark.asyncio
    async def test_nested_pool_without_failures_writes_nothing(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        async with live() as outer:
            async with live(console=outer._console) as inner:
                inner.submit(Naps, job_ids=['a'])
                await inner.launch()
        assert list(tmp_path.iterdir()) == []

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
            seen['progress'] = pool._progress.description
            seen['live'] = pool._live.is_started
            return await pool_exit(*args)

        monkeypatch.setattr(pool._pool, '__aexit__', exiting)
        with pytest.raises(KeyboardInterrupt):
            async with pool:
                raise KeyboardInterrupt
        assert 'Ctrl+C received: stopping the running jobs...' in seen['said']
        assert seen['progress'] == 'Cancelling jobs'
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
        assert not pool._live.is_started
        assert logging.root.handlers == root_handlers
        assert len(c._theme_stack._entries) == themes
