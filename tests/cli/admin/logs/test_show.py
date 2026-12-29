import pytest

from tests.cli.admin.logs.conftest import ERROR, INFO, MESSAGES, STARTED, WARNING, show, write
from tests.cli.helpers import invoke
from xtl.cli.admin import app
from xtl.shared.cli import Caller, ExitCode
from xtl.shared.cli.logging import CommandLog


class TestShow:
    def test_which(self, logs, tmp_path):
        def path(*args) -> str:
            return show(*args, '--path').rstrip()

        assert path('--latest') == path('1') == path('xtl.saxs') == str(logs[3].path)
        assert path('3') == path('xtl.math', 'spacing') == str(logs[1].path)
        assert path('xtl.saxs', 'compare', 'a.dat') == path(logs[0].path) == str(logs[0].path)
        assert path('xtl.admin') == str(logs[4].path)

    @pytest.mark.parametrize(
        'args, message',
        [
            (['5'], 'There is no log with number 5'),
            (['xtl.saxs', 'plot'], 'No log found: xtl.saxs plot'),
            (['a/b.log'], 'No log found: a/b.log'),
        ],
    )
    def test_not_found(self, logs, args, message):
        assert invoke(app, 'logs', 'show', *args) == (ExitCode.USAGE, f'{message}\n')

    @pytest.mark.parametrize(
        'args',
        [
            ['--errors'],
            ['1', '--errors', '--path'],
            ['1', '--errors', '--level', 'info'],
            ['1', '--level', 'none'],
            ['1', '--jobs', '--errors'],
            ['1', '--jobs', '--hide', 'time'],
            ['1', '--jobs', '--job', '1'],
            ['1', '--jobs', '--tree'],
            ['1', '--path', '--tree'],
        ],
    )
    def test_wrong_flags(self, logs, args):
        assert invoke(app, 'logs', 'show', *args).exit_code == 2

    def test_without_arguments(self):
        assert 'Usage: xtl.admin logs show' in invoke(app, 'logs', 'show').output

    def test_piped(self):
        log = write('xtl.test plot', text='[b]a[/b] :x: é │\nError: b\n')
        assert show('1') == log.path.read_text(encoding='utf-8')

    def test_not_in_its_own_log(self):
        write('xtl.test plot', text='Error: b\n')
        with CommandLog(Caller('xtl.admin', ('logs', 'show')), ['logs', 'show', '1'], STARTED) as log:
            assert 'Error: b' in show('1')
        assert 'Error: b' not in log.path.read_text(encoding='utf-8')

    def test_terminal(self, terminal):
        log = write('xtl.test plot', text='a\nError: b\nWarning: c\nError: d\n', exit_code=1)
        output = show('1')
        first = log.problems[0].first
        assert log.path.read_text(encoding='utf-8').rstrip() in output
        assert output.endswith(
            f'\nLog: {log.path}\n2 errors in lines {first}, {first + 2}\n1 warning in line {first + 1}\n'
        )

    def test_levels(self):
        log = write('xtl.test fit', text=MESSAGES)
        first = log.lines.index(INFO)
        error = [
            f'{first + 3}:{ERROR}',
            f'{first + 4}:Traceback (most recent call last):',
            f'{first + 5}:ValueError: d',
        ]
        warnings = [f'{first + 2}:{WARNING}', *error, f'{first + 6}:Warning: e']
        assert show('1', '--level', 'error').splitlines() == error
        assert show('1', '--errors').splitlines() == show('1', '--level', 'WARNING').splitlines() == warnings
        assert show('1', '--level', 'info').splitlines() == [f'{first + 1}:{INFO}', *warnings]

    def test_no_messages(self):
        write('xtl.test plot', text='a\n')
        assert show('1', '--errors') == 'No warnings or errors found\n'
        assert show('1', '--level', 'info') == 'No messages of level info or above found\n'
        write('xtl.test plot', 1, exit_code=1)
        assert 'but it failed' in show('1', '--errors')

    @pytest.mark.parametrize(
        'hide, expected',
        [
            ('date', '15:45:01,123 WARNING  [AsyncPool#Xa3f9.Fit|1.2] c'),
            ('time', 'WARNING  [AsyncPool#Xa3f9.Fit|1.2] c'),
            ('level', '2026-01-31 15:45:01,123 [AsyncPool#Xa3f9.Fit|1.2] c'),
            ('pool', '2026-01-31 15:45:01,123 WARNING  [Fit|1.2] c'),
            ('job', '2026-01-31 15:45:01,123 WARNING  [AsyncPool#Xa3f9] c'),
            ('Time, level,pool,job', 'c'),
        ],
    )
    def test_hide(self, hide, expected):
        log = write('xtl.test fit', text=MESSAGES)
        lines = show('1', '--hide', hide).splitlines()
        index = log.lines.index(WARNING)
        assert lines[index] == expected
        assert len(lines) == len(log.lines)
        assert show('1', '--errors', '--hide', hide).splitlines()[0] == f'{index + 1}:{expected}'

    def test_hide_repeated(self):
        write('xtl.test fit', text=MESSAGES)
        assert show('1', '--hide', 'time', '--hide', 'pool') == show('1', '--hide', 'time,pool')

    def test_hide_unknown(self, logs):
        run = invoke(app, 'logs', 'show', '1', '--hide', 'time,date,year')
        assert run.exit_code == 2 and 'Unknown parts: year' in run.output


class TestJobs:
    @pytest.fixture
    def job_logs(self, tmp_path):
        """A command with a job of each kind."""
        failed, kept = tmp_path / 'failed.log', tmp_path / 'kept.log'
        text = ''
        for i, name in enumerate(['deleted', 'failed', 'missing', 'kept', None], start=1):
            kind = 'temporary' if name in ('deleted', 'failed') else 'permanent'
            where = f'{tmp_path / name}.log ({kind})' if name else 'none'
            text += f'2026-01-31 15:45:00,123 INFO     [AsyncPool#Xa3f9.Fit|{i}] Job log: {where}\n'
            if name != 'kept':
                outcome = 'failed' if name == 'failed' else 'completed'
                text += (
                    f'2026-01-31 15:45:00,123 INFO     [AsyncPool#Xa3f9.Fit|{i}] Job finished: {outcome} ({i}.0 s)\n'
                )
        write('xtl.test fit', text=text)

        start = '[2026-01-31 15:45:00]'
        failed.write_text(
            f'{start} INFO AsyncPool#Xa3f9.Fit|2: Job log: {failed} (temporary)\n'
            f'{start} ERROR AsyncPool#Xa3f9.Fit|2: Job failed due to an exception: broken\n'
            f'{start} DEBUG AsyncPool#Xa3f9.Fit|2: Job aborted successfully\n',
            encoding='utf-8',
        )
        kept.write_text(f'{start} INFO AsyncPool#Xa3f9.Fit|4: Job log: {kept} (permanent)\n', encoding='utf-8')
        return failed, kept

    def test_list(self, job_logs, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        lines = [' '.join(line.split()) for line in show('1', '--jobs').splitlines()]
        assert lines == [
            '# Job Outcome Duration Log',
            '1 Fit-1 completed 1.0 s deleted',
            f'2 Fit-2 failed 2.0 s {job_logs[0]}',
            f'3 Fit-3 completed 3.0 s {tmp_path / "missing.log"} (missing)',
            f'4 Fit-4 unfinished {job_logs[1]}',
            '5 Fit-5 completed 5.0 s none',
        ]

    def test_no_jobs(self):
        write('xtl.test fit')
        assert show('1', '--jobs') == 'The log names no jobs with logs of their own\n'

    @pytest.mark.parametrize('job', ['2', 'Fit-2'])
    def test_one(self, job_logs, job):
        failed, _ = job_logs
        assert show('1', '--job', job) == failed.read_text(encoding='utf-8')
        assert show('1', '--job', job, '--path') == f'{failed}\n'
        assert '2:[2026-01-31 15:45:00] ERROR' in show('1', '--job', job, '--errors')

    @pytest.mark.parametrize(
        'job, code, message',
        [
            ('0', ExitCode.USAGE, 'The log has no job 0: see --jobs'),
            ('Fit-9', ExitCode.USAGE, 'The log has no job Fit-9: see --jobs'),
            ('1', ExitCode.INPUT, 'The log of Fit-1 is missing, it was deleted with its temporary directory: '),
            ('3', ExitCode.INPUT, 'The log of Fit-3 is missing, it is not there anymore: '),
            ('5', ExitCode.INPUT, 'Fit-5 had no log'),
        ],
    )
    def test_not_there(self, job_logs, job, code, message):
        run = invoke(app, 'logs', 'show', '1', '--job', job)
        assert run.exit_code == code and run.output.startswith(message)

    def test_summary(self, job_logs, terminal):
        assert show('--latest').endswith('\n1 job failed. To see why: xtl.admin logs show --latest --job 2 --errors\n')
        assert 'To see why' not in show('1', '--job', '2')
