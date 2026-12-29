from datetime import datetime, timedelta, timezone
import io
import logging

import pytest

from xtl.jobs.logging import JobFileHandlerConfig
from xtl.shared.cli import Caller
from xtl.shared.cli.log_files import Level, LogFile, Outcome
from xtl.shared.cli.logging import CommandLog
from xtl.tui.console import ConsoleIO
from xtl.tui.live_pool import LivePool

STARTED = datetime(2026, 1, 31, 15, 45, tzinfo=timezone(timedelta(hours=1)))

TRACEBACK = 'Traceback (most recent call last):\n  File "a.py", line 1, in <module>\n    broken()\nValueError: broken\n'


@pytest.fixture(autouse=True)
def state_dir(locs, monkeypatch):
    """An empty state directory, and no config file."""
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(locs.root / 'state'))


def run(*args, text='', error=None, exit_code=0, stopped=None) -> LogFile:
    """The log of a command that has written some text."""
    log = CommandLog(Caller('xtl.test', args[:1]), args, STARTED)
    try:
        with log:
            log.write(text)
            log.exit_code, log.stopped = exit_code, stopped
            if error is not None:
                raise error
    except BaseException as e:
        assert e is error
    return LogFile(log.path)


def raise_error(error: Exception):
    raise error


def get_problems(log: LogFile) -> list[tuple[Level, str, str]]:
    """The level, the first and the last line of each problem."""
    return [(level, log.lines[first - 1], log.lines[last - 1]) for level, first, last in log.problems]


class TestCommand:
    def test_call(self):
        log = run('plot', 'b.dat', '--csv')
        assert log.is_command and log.command == 'xtl.test plot b.dat --csv'
        assert log.started == STARTED and log.started.utcoffset() == timedelta(hours=1)
        assert log.lines[: log.header_size][-1].startswith('# Config:') or 'Environment' in ''.join(log.lines)
        assert log.lines[log.header_size] == ''

    def test_arguments_with_line_breaks(self):
        assert run('plot', 'a\nb').command.splitlines()[-1].startswith('b')

    @pytest.mark.parametrize(
        'words, expected',
        [
            (['xtl.test'], True),
            (['xtl.test', 'process'], True),
            (['xtl.test', 'process', 'a.csv'], True),
            (['xtl.test', 'proc'], False),
            (['xtl'], False),
            (['xtl.test', 'process_wf'], False),
        ],
    )
    def test_is_of(self, words, expected):
        assert run('process', 'a.csv').is_of(*words) is expected
        assert not run('process_wf', 'a.csv').is_of('xtl.test', 'process')

    @pytest.mark.parametrize(
        'kwargs, outcome, exit_code',
        [
            ({}, Outcome.COMPLETED, 0),
            ({'exit_code': 3}, Outcome.FAILED, 3),
            ({'error': ValueError('broken')}, Outcome.FAILED, 1),
            ({'error': SystemExit(2)}, Outcome.FAILED, 2),
            ({'error': KeyboardInterrupt()}, Outcome.STOPPED, 130),
            ({'exit_code': 1, 'stopped': 'the pipe is closed'}, Outcome.STOPPED, 1),
        ],
    )
    # Short ids: pytest puts the id in an environment variable, which Windows limits to 32767 characters
    @pytest.mark.parametrize(
        'text',
        ['', 'Output\n', 'x' * 100_000, '# Like the last lines\n'],
        ids=['empty', 'short', 'long', 'like-the-end'],
    )
    def test_outcome(self, kwargs, outcome, exit_code, text):
        log = run('plot', text=text, **kwargs)
        assert (log.outcome, log.exit_code) == (outcome, exit_code)
        assert log.duration
        assert log.lines[-log.footer_size].startswith(('# Finished:', '# Stopped:'))
        assert log.lines[-log.footer_size - 1] == ''

    def test_without_an_end(self):
        log = run('plot', text='Output\n')
        content = log.path.read_text(encoding='utf-8')
        log.path.write_text(content.partition('\n# Finished')[0], encoding='utf-8')
        log = LogFile(log.path)
        assert log.outcome is Outcome.UNFINISHED
        assert log.exit_code is log.duration is None and log.footer_size == 0
        assert log.command == 'xtl.test plot'

    def test_only_the_ends_are_read(self, monkeypatch):
        log = run('plot', text='Error: a\n')
        monkeypatch.setattr(LogFile, 'lines', property(lambda self: pytest.fail('All was read')))
        assert log.command and log.started and log.outcome is Outcome.COMPLETED

    def test_missing_file(self, tmp_path):
        log = LogFile(tmp_path / 'missing.log')
        with pytest.raises(FileNotFoundError):
            _ = log.command


class TestProblems:
    def test_none(self):
        text = 'No error: all is fine\n2026-01-31 15:45:00,123 INFO     [job] Error: not one\nErrors: 0\n'
        assert run('plot', '--on', 'Error: a', text=text).problems == []

    def test_line_numbers(self):
        log = run('plot', text='Output\nError: broken\n')
        ((level, first, last),) = log.problems
        assert level is Level.ERROR and first == last
        assert log.path.read_text(encoding='utf-8').splitlines()[first - 1] == 'Error: broken'

    def test_printed(self):
        assert get_problems(run('plot', text='Warning: a\n  Error: b\nc\n')) == [
            (Level.WARNING, 'Warning: a', 'Warning: a'),
            (Level.ERROR, '  Error: b', '  Error: b'),
        ]

    def test_crash(self):
        ((level, first, last),) = get_problems(run('plot', text='Output\n', error=ValueError('two\nlines')))
        assert (level, first, last) == (Level.ERROR, 'Traceback (most recent call last):', 'lines')

    def test_chained(self):
        try:
            try:
                raise_error(KeyError('first'))
            except KeyError as e:
                try:
                    raise ValueError('second') from e
                except ValueError:
                    raise_error(TypeError('third'))
        except TypeError as e:
            error = e
        (problem,) = get_problems(run('plot', error=error))
        assert problem[1:] == ('Traceback (most recent call last):', 'TypeError: third')

    @pytest.mark.parametrize('flags', [{'debug': True}, {'verbose': 1}])
    def test_printed_tracebacks(self, flags):
        log = CommandLog(Caller('xtl.test', ('plot',)), ['plot'], STARTED)
        with log:
            console = ConsoleIO(file=io.StringIO(), **flags)
            try:
                raise_error(ValueError('broken'))
            except ValueError as e:
                console.print_traceback(e)
            console.print('Error: nothing was read')
        traceback, printed = get_problems(LogFile(log.path))
        assert traceback[0] is Level.ERROR and traceback[2] == 'ValueError: broken'
        assert printed[1] == 'Error: nothing was read'

    def test_group(self):
        text = (
            '  + Exception Group Traceback (most recent call last):\n'
            '  |   File "a.py", line 1, in <module>\n'
            '  | ExceptionGroup: several (2 sub-exceptions)\n'
            '  +-+---------------- 1 ----------------\n'
            '    | ValueError: a\n'
            '    +---------------- 2 ----------------\n'
            '    | ValueError: b\n'
            '    +------------------------------------\n'
            '\nOutput\n'
        )
        (problem,) = get_problems(run('plot', text=text))
        assert problem[2] == '    +------------------------------------'

    def test_messages_of_jobs(self):
        """As the live display writes them to the log of its command."""
        stream = io.StringIO()
        write_records(stream, logging.Formatter(LivePool._LOG_FILE_FORMAT))
        problems = get_problems(run('plot', text=f'{stream.getvalue()}Output\n'))
        assert [level for level, *_ in problems] == [Level.WARNING, Level.ERROR, Level.ERROR]
        assert problems[0][1] == problems[0][2] and problems[0][1].endswith('careful')
        assert problems[1][1].endswith('failed') and problems[1][2] == 'ValueError: broken'
        assert problems[2][1] == problems[2][2] and problems[2][1].endswith('again')

    def test_job(self, tmp_path):
        stream = io.StringIO()
        write_records(stream, JobFileHandlerConfig().format.get_formatter())
        path = tmp_path / 'xtl.log'
        path.write_text(stream.getvalue() + 'and more\n', encoding='utf-8')
        log = LogFile(path)
        assert not log.is_command and log.header_size == log.footer_size == 0
        assert log.command is log.started is log.outcome is log.exit_code is None
        assert not log.is_of('xtl.test')
        problems = get_problems(log)
        assert [level for level, *_ in problems] == [Level.WARNING, Level.ERROR, Level.ERROR]
        assert problems[1][2] == 'ValueError: broken'
        # Only the job writes to it, so this line is part of the message
        assert problems[2][2] == 'and more'

    @pytest.mark.parametrize('lines', [1, 2, 3])
    def test_cut_off(self, tmp_path, lines):
        """A command that was killed while it wrote."""
        path = tmp_path / 'xtl.log'
        path.write_text('\n'.join(TRACEBACK.splitlines()[:lines]), encoding='utf-8')
        assert LogFile(path).problems == [(Level.ERROR, 1, lines)]
        path.write_text('┌─ Traceback (most recent call last) ─┐\n│ a', encoding='utf-8')
        assert LogFile(path).problems == [(Level.ERROR, 1, 2)]

    def test_empty(self, tmp_path):
        path = tmp_path / 'xtl.log'
        path.touch()
        assert LogFile(path).problems == [] and not LogFile(path).is_command


def write_records(stream: io.StringIO, formatter: logging.Formatter) -> None:
    logger = logging.Logger('job')
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.info('started')
    logger.warning('careful')
    try:
        raise_error(ValueError('broken'))
    except ValueError:
        logger.error('failed', exc_info=True)
    logger.info('next')
    logger.critical('again')
