"""
Tests for the live display of pools: what it shows of one or several pools, what stays once it is closed, and what the
command's log gets.
"""

from datetime import datetime
import logging
from pathlib import Path
import re

import pytest

from tests.jobs.helpers import Failing, Naps, Talker
from tests.tui.pools.helpers import console, live, output
from tests.tui.test_live import Terminal
from xtl import settings
from xtl.shared.cli import Caller
from xtl.shared.cli.logging import CommandLog
from xtl.tui.console import ConsoleIO
from xtl.tui.pools.display import PoolDisplay
from xtl.tui.styles import XTL
from xtl_core.system.compatibility import OS_WINDOWS


def quoted(path: Path) -> str:
    """A path with spaces, as a shell needs it."""
    return f'"{path}"' if OS_WINDOWS else f"'{path}'"


class TestPoolDisplay:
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
    async def test_keeps_the_styles_of_the_console(self):
        c = console(styles=XTL['dark'], force_terminal=True, color_system='truecolor', legacy_windows=False)
        names = ('error', 'logging.level.error', 'repr.number', 'bar.complete')
        before = [c.get_style(name) for name in names]
        async with live(console=c):
            assert [c.get_style(name) for name in names] == before
        assert [c.get_style(name) for name in names] == before

    @pytest.mark.asyncio
    @pytest.mark.parametrize('height', [12, 24, 50])
    async def test_fits_in_the_terminal(self, height):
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


class TestSharedDisplay:
    @staticmethod
    def terminal() -> tuple[Terminal, ConsoleIO]:
        terminal = Terminal(width=100, height=30)
        return terminal, console(terminal, force_terminal=True, legacy_windows=False, height=30, verbose=1)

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
    async def test_interrupt(self):
        c = console()
        with pytest.raises(KeyboardInterrupt):
            async with live(console=c):
                async with live(console=c):
                    raise KeyboardInterrupt
        assert output(c).count('Ctrl+C received') == output(c).count('User cancelled') == 1
        assert not c.is_live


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

    @pytest.mark.asyncio
    async def test_gets_each_message_of_nested_pools_once(self, monkeypatch, tmp_path):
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
