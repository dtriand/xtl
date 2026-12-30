"""
Tests for the messages of the jobs: which ones are kept, and the panel that shows them.
"""

import logging
import re

import pytest

from tests.tui.pools.helpers import console, output
from xtl.jobs.logging import NOT_LIVE
from xtl.tui.pools.logs import BufferingHandler, LogPanel


class TestBufferingHandler:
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
