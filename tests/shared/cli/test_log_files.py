from datetime import datetime, timedelta, timezone
import io
import logging
from pathlib import Path
import re

import pytest

from tests.jobs.helpers import Failing, Talker
import xtl
from xtl import settings
from xtl.jobs.config import JobConfig, SteppedJobConfig
from xtl.jobs.jobs import Job, SteppedJob
from xtl.jobs.logging import JobFileHandlerConfig
from xtl.jobs.steps import StepSpec
from xtl.shared.cli import Caller
from xtl.shared.cli.log_files import KNOWN_PROBLEMS, Entry, Level, LogFile, Outcome, find_logs
from xtl.shared.cli.logging import CommandLog
from xtl.shared.directories import XTL_STATE_DIR
from xtl.tui.console import ConsoleIO
from xtl.tui.pools.display import PoolDisplay
from xtl.tui.pools.live_pool import LivePool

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
    return [(p.level, log.lines[p.first - 1], log.lines[p.last - 1]) for p in log.problems]


class TestCommand:
    def test_call(self):
        log = run('plot', 'b.dat', '--csv')
        assert log.is_command and log.command == 'xtl.test plot b.dat --csv'
        assert log.started == STARTED and log.started.utcoffset() == timedelta(hours=1)
        assert log.lines[: log.header_size][-1].startswith('# Config:') or 'Environment' in ''.join(log.lines)
        assert log.lines[log.header_size] == ''

    def test_caller(self, tmp_path):
        log = run('plot', 'b.dat')
        assert log.caller == run('plot').caller == 'xtl.test plot'
        assert run().caller == 'xtl.test'
        # The name of the file is the only place that says which words are the command
        path = log.path.rename(tmp_path / 'renamed.log')
        assert LogFile(path).caller == 'xtl.test'

    def test_arguments_with_line_breaks(self):
        log = run('plot', 'a\n\n# b\n$ c')
        assert [line[:3] for line in log.command.splitlines()] == ['xtl', '', '# b', '$ c']
        assert log.lines[0].startswith('$ xtl.test plot ') and log.lines[1:3] == ['>', '> # b']
        assert log.started == STARTED

    def test_older_logs(self):
        """What was typed was also after a ``#``."""
        new = run('plot', 'b.dat', text='Output\n')
        command, _, rest = new.path.read_text(encoding='utf-8').partition('\n\n')
        new.path.write_text(f'# {command[2:]}\n#\n{rest}', encoding='utf-8')
        old = LogFile(new.path)
        assert (old.command, old.started, old.outcome) == (new.command, new.started, new.outcome)
        assert old.header_size == new.header_size

    @pytest.mark.parametrize('text', ['$ ls\n\nOutput\n', '$ ls\n', '# Title\n', ''])
    def test_other_files(self, tmp_path, text):
        path = tmp_path / 'other.log'
        path.write_text(text)
        assert not LogFile(path).is_command and LogFile(path).header_size == 0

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


class TestFindLogs:
    def test_newest_first(self):
        first = run('plot')
        second = run('plot')
        assert second.path.stem.endswith('_2')
        for name in ('xtl.a/xtl.a_20250101-000000.log', 'xtl.b/xtl.b_x_20270101-000000.log'):
            path = XTL_STATE_DIR.subdir(*name.split('/'))
            path.parent.mkdir()
            path.touch()
        # Not logs, or not those of commands
        for name in ('last', 'xtl.a/notes.log', 'xtl.a/xtl.a_20250101-000000_results.csv'):
            XTL_STATE_DIR.subdir(*name.split('/')).touch()
        paths = [log.path for log in find_logs()]
        assert paths[1:3] == [second.path, first.path]
        assert [path.parent.name for path in paths] == ['xtl.b', 'xtl.test', 'xtl.test', 'xtl.a']

    def test_no_directory(self):
        assert find_logs() == []


class TestEntries:
    def check_all_lines(self, log: LogFile):
        """Each line is in one entry, the header or the footer."""
        lines = [line for entry in log.entries for line in range(entry.first, entry.last + 1)]
        assert lines == list(range(log.header_size + 1, len(log.lines) - log.footer_size + 1))

    def test_command(self):
        stream = io.StringIO()
        write_records(stream, logging.Formatter(PoolDisplay.LOG_FILE_FORMAT))
        log = run('plot', text=f'a\nb\n{stream.getvalue()}\nWarning: c\nd\n')
        self.check_all_lines(log)
        # What was printed after a message isn't a part of it
        assert [(entry.level, entry.message) for entry in log.entries] == [
            (None, None),
            (Level.INFO, 'started'),
            (Level.WARNING, 'careful'),
            (Level.ERROR, 'failed'),
            (Level.INFO, 'next'),
            (Level.CRITICAL, 'again'),
            (None, None),
            (Level.WARNING, None),
            (None, None),
        ]
        message = log.entries[1]
        assert message.name == 'job' and re.fullmatch(r'\d{4}-\d\d-\d\d', message.date)
        assert re.fullmatch(r'\d\d:\d\d:\d\d,\d{3}', message.time)
        assert log.lines[log.entries[3].last - 1] == 'ValueError: broken'

    def test_job(self, tmp_path):
        path = tmp_path / 'xtl.log'
        start = '[2026-01-31 15:45:00]'
        path.write_text(
            f'{start} DEBUG AsyncPool#X.Fit|1.2: Output: a: b\nmore\n\nstill\n{start} INFO name:\n{TRACEBACK}'
            f'{start} TRACE name: no such level\n',
            encoding='utf-8',
        )
        log = LogFile(path)
        self.check_all_lines(log)
        first, second, traceback, *_ = log.entries
        assert first == Entry(
            1, 4, Level.DEBUG, message='Output: a: b', name='AsyncPool#X.Fit|1.2', date='2026-01-31', time='15:45:00'
        )
        assert (second.message, second.name, second.level) == ('', 'name', Level.INFO)
        # Also if the message isn't an error
        assert (traceback.level, traceback.message, traceback.first) == (Level.ERROR, None, 6)

    def test_levels(self):
        assert sorted(Level, key=lambda level: level.rank) == list(Level)
        assert [level.value for level in Level if Entry(1, 1, level).is_problem] == ['warning', 'error', 'critical']
        assert not Entry(1, 1).is_problem


@pytest.fixture(scope='module')
def source_code() -> list[str]:
    """The files of the programs, except the one with the list of known messages."""
    source = Path(xtl.__file__).parent
    paths = [path for name in ('cli', 'shared', 'tui') for path in (source / name).rglob('*.py')]
    codes = [path.read_text(encoding='utf-8') for path in paths if path.name != 'log_files.py']
    return [code.replace('\\u03b8', '\u03b8') for code in codes]


class TestProblems:
    def test_none(self):
        text = 'No error: all is fine\n2026-01-31 15:45:00,123 INFO     [job] Error: not one\nErrors: 0\n'
        assert run('plot', '--on', 'Error: a', text=text).problems == []

    def test_line_numbers(self):
        log = run('plot', text='Output\nError: broken\n')
        (problem,) = log.problems
        assert problem.level is Level.ERROR and problem.first == problem.last
        assert log.path.read_text(encoding='utf-8').splitlines()[problem.first - 1] == 'Error: broken'

    def test_printed(self):
        assert get_problems(run('plot', text='Warning: a\n  Error: b\nc\n')) == [
            (Level.WARNING, 'Warning: a', 'Warning: a'),
            (Level.ERROR, '  Error: b', '  Error: b'),
        ]

    def test_known(self):
        """Those without a keyword, with the list after them."""
        text = (
            'Checking dependency: atsas (LocalSite, bash, PATH)\n'
            'Missing dependencies:\n- executable a not found\n- executable b not found\nRun with -v\n'
            'xtl.test needs pandas, which is not installed.\nInstall it\n'
            'Skipping zmin normalization: already set\n- not of it\n'
        )
        assert get_problems(run('plot', text=text)) == [
            (Level.ERROR, 'Missing dependencies:', '- executable b not found'),
            (Level.ERROR, *['xtl.test needs pandas, which is not installed.'] * 2),
            (Level.WARNING, *['Skipping zmin normalization: already set'] * 2),
        ]

    @pytest.mark.parametrize('text', [text for texts in KNOWN_PROBLEMS.values() for text in texts])
    def test_known_are_still_printed(self, source_code, text):
        """If a message changes, the list has to change too."""
        assert any(all(part in code for part in text.split('*')) for code in source_code)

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
        write_records(stream, logging.Formatter(PoolDisplay.LOG_FILE_FORMAT))
        problems = get_problems(run('plot', text=f'{stream.getvalue()}Output\n'))
        assert [level for level, *_ in problems] == [Level.WARNING, Level.ERROR, Level.CRITICAL]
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
        assert log.command is log.caller is log.started is log.outcome is log.exit_code is None
        assert not log.is_of('xtl.test')
        problems = get_problems(log)
        assert [level for level, *_ in problems] == [Level.WARNING, Level.ERROR, Level.CRITICAL]
        assert problems[1][2] == 'ValueError: broken'
        # Only the job writes to it, so this line is part of the message
        assert problems[2][2] == 'and more'

    @pytest.mark.parametrize('lines', [1, 2, 3])
    def test_cut_off(self, tmp_path, lines):
        """A command that was killed while it wrote."""
        path = tmp_path / 'xtl.log'
        path.write_text('\n'.join(TRACEBACK.splitlines()[:lines]), encoding='utf-8')
        assert LogFile(path).problems == [Entry(1, lines, Level.ERROR)]
        path.write_text('┌─ Traceback (most recent call last) ─┐\n│ a', encoding='utf-8')
        assert LogFile(path).problems == [Entry(1, 2, Level.ERROR)]

    def test_empty(self, tmp_path):
        path = tmp_path / 'xtl.log'
        path.touch()
        assert LogFile(path).problems == [] and not LogFile(path).is_command


class NestingJob(Job[JobConfig]):
    """Starts a job in a pool of its own, and writes the messages of that one to its log."""

    async def _execute(self):
        async with self.get_pool('async', max_jobs=1) as pool:
            pool.add_job_handler(JobFileHandlerConfig(), name='file')
            pool.submit(Talker)
            await pool.launch()


class SteppingJob(SteppedJob[JobConfig]):
    _steps = (
        StepSpec(name='skipped', job_cls=Talker, config_cls=JobConfig, condition=lambda ctx: False),
        StepSpec(name='talk', job_cls=Talker, config_cls=JobConfig),
    )


class TestJobs:
    @pytest.mark.asyncio
    async def test_steps(self):
        with CommandLog(Caller('xtl.test'), [], STARTED) as command_log:
            async with LivePool(console=ConsoleIO(file=io.StringIO(), width=100), pool_type='async') as pool:
                pool.submit(SteppingJob, configs=[SteppedJobConfig()])
                await pool.launch()
        log = LogFile(command_log.path)
        job = next(entry.name for entry in log.entries if entry.name.endswith('.SteppingJob|1'))
        assert log.steps == {f'{job}.1': 'skipped', f'{job}.2': 'talk'}
        # The step writes with that logger
        assert f'{job}.2' in {entry.name for entry in log.entries}

    @staticmethod
    async def launch(*jobs: tuple[type[Job], Path | None], job_ids: list[str] | None = None) -> LogFile:
        """The log of a command that has launched some jobs, each with its directory."""
        with CommandLog(Caller('xtl.test'), [], STARTED) as log:
            console = ConsoleIO(file=io.StringIO(), width=100)
            async with LivePool(console=console, pool_type='async', max_jobs=1) as pool:
                for i, (job_cls, directory) in enumerate(jobs):
                    config = JobConfig(job_directory=directory)
                    pool.submit(job_cls, configs=[config], job_ids=[job_ids[i]] if job_ids else None)
                await pool.launch()
        return LogFile(log.path)

    @pytest.mark.asyncio
    async def test_jobs_of_a_command(self, tmp_path):
        directories = [tmp_path / 'with (brackets)', tmp_path / 'b', None]
        log = await self.launch(*zip([Talker, Failing, Talker], directories))
        succeeded, failed, without = log.jobs
        assert [job.job_id for job in log.jobs] == ['Talker-1', 'Failing-1', 'Talker-2']
        assert succeeded.path == directories[0] / 'xtl.log'
        assert succeeded.is_temporary and not succeeded.exists
        assert failed.path == directories[1] / 'xtl.log'
        assert failed.is_temporary and failed.exists
        assert LogFile(failed.path).outcome is Outcome.FAILED
        assert LogFile(failed.path).duration == failed.duration
        assert LogFile(failed.path).jobs == []
        assert without[:3] == ('Talker-2', None, False) and not without.exists
        # Also without their logs
        assert [job.outcome.value for job in log.jobs] == ['completed', 'failed', 'completed']
        assert all(re.fullmatch(r'\d+\.\d s', job.duration) for job in log.jobs)

    @pytest.mark.asyncio
    async def test_own_ids(self, tmp_path):
        directory = tmp_path / 'a'
        directory.mkdir()
        log = await self.launch((Talker, directory), job_ids=['my-job_1'])
        (job,) = log.jobs
        assert job[:3] == ('my-job_1', directory / 'xtl.log', False) and job.exists
        assert LogFile(job.path).outcome is Outcome.COMPLETED

    @pytest.mark.asyncio
    async def test_jobs_of_jobs(self, tmp_path):
        tmp_path.joinpath('a').mkdir()
        log = await self.launch((NestingJob, tmp_path / 'a'))
        assert [job.job_id for job in log.jobs] == ['NestingJob-1', 'NestingJob-1>Talker-1']
        # In its own log, only the other one
        assert [job.job_id for job in LogFile(log.jobs[0].path).jobs] == ['NestingJob-1>Talker-1']

    @pytest.mark.asyncio
    async def test_job_logs_off(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings.cli, 'job_logs', False)
        log = await self.launch((Talker, tmp_path / 'a'))
        assert 'info from' in '\n'.join(log.lines) and log.jobs == []

    @pytest.mark.parametrize(
        'message, outcome, duration',
        [
            ('Job finished: completed (2.9 s)', Outcome.COMPLETED, '2.9 s'),
            ('Job finished: failed (1 h 2 min)', Outcome.FAILED, '1 h 2 min'),
            ('Job finished: stopped (2.9 s)', Outcome.STOPPED, '2.9 s'),
            ('Job finished: who knows (2.9 s)', Outcome.UNFINISHED, None),
            ('Launching job', Outcome.UNFINISHED, None),
        ],
    )
    def test_outcome_of_a_job(self, tmp_path, message, outcome, duration):
        path = tmp_path / 'xtl.log'
        start = '[2026-01-31 15:45:00] DEBUG AsyncPool#Xa3f9.Fit|1'
        lines = [
            f"{start}: Skipped log handler 'a': b",
            f'{start}: Job log: {path} (temporary)',
            # How a job that it started ended isn't how this one did
            f'{start}.SimplePool#Xb.Fit|2: Job log: none',
            f'{start}: {message}',
            f'{start}.SimplePool#Xb.Fit|2: Job finished: failed (0.1 s)',
        ]
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        log = LogFile(path)
        assert (log.outcome, log.duration) == (outcome, duration)
        assert log.jobs == [('Fit-1>Fit-2', None, False, Outcome.FAILED, '0.1 s')]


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
