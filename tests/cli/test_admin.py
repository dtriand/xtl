import csv
from datetime import datetime, timedelta, timezone
import io
import json
import sys

import pytest

from tests.cli.helpers import invoke
from xtl.cli import entry_points
from xtl.cli.admin import app
from xtl.shared.cli import Caller
from xtl.shared.cli.log_files import LogFile
from xtl.shared.cli.logging import CommandLog

STARTED = datetime(2026, 1, 31, 15, 45, tzinfo=timezone(timedelta(hours=1)))


@pytest.fixture(autouse=True)
def state_dir(locs, monkeypatch):
    """An empty state directory, and no config file."""
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(locs.root / 'state'))
    return locs.root / 'state'


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')


def write(words: str, minute: int = 0, text: str = '', exit_code: int = 0) -> LogFile:
    """The log of a command, with the time it started."""
    program, *args = words.split()
    with CommandLog(Caller(program, tuple(args[:1])), args, STARTED + timedelta(minutes=minute)) as log:
        log.write(text)
        log.exit_code = exit_code
    return LogFile(log.path)


def rows(*args) -> list[tuple]:
    run = invoke(app, 'logs', 'list', *args, '--json')
    assert run.exit_code == 0, run.output
    return [(row['number'], row['command']) for row in json.loads(run.output)]


def show(*args) -> str:
    run = invoke(app, 'logs', 'show', *args)
    assert run.exit_code == 0, run.output
    return run.output


@pytest.fixture
def logs() -> list[LogFile]:
    return [
        write('xtl.saxs compare a.dat', 1),
        write('xtl.math spacing 1', 2, exit_code=2),
        write('xtl.saxs subtract b.dat', 3, 'Error: b\n', exit_code=1),
        write('xtl.saxs compare c.dat', 4),
        write('xtl.admin logs list', 5),
    ]


class TestList:
    def test_newest_first(self, logs):
        assert rows() == [
            (1, 'xtl.saxs compare c.dat'),
            (2, 'xtl.saxs subtract b.dat'),
            (3, 'xtl.math spacing 1'),
            (4, 'xtl.saxs compare a.dat'),
        ]

    def test_numbers_are_the_same_in_every_list(self, logs):
        assert rows('xtl.math') == [(3, 'xtl.math spacing 1')]
        assert [number for number, _ in rows('xtl.saxs')] == [1, 2, 4]
        assert [number for number, _ in rows('xtl.saxs', 'compare')] == [1, 4]
        assert [number for number, _ in rows('--failed')] == [2, 3]
        assert [number for number, _ in rows('--failed', '-n', '1')] == [2]
        assert rows('xtl.sax') == rows('xtl.saxs', 'comp') == []

    def test_own_logs(self, logs):
        assert rows('xtl.admin') == [(None, 'xtl.admin logs list')]

    def test_json(self, logs):
        (row,) = json.loads(invoke(app, 'logs', 'list', 'xtl.math', '--json').output)
        assert row['started'] == '2026-01-31T15:47:00+01:00'
        assert (row['outcome'], row['exit_code'], row['path']) == ('failed', 2, str(logs[1].path))

    def test_csv(self, logs):
        """The same as in the JSON, empty if it isn't known."""
        write('xtl.saxs compare a,b.dat', 6)
        logs[0].path.with_name('xtl.saxs_compare_20300101-000000.log').touch()
        expected = json.loads(invoke(app, 'logs', 'list', '--json').output)
        output = invoke(app, 'logs', 'list', '--csv').output
        found = list(csv.DictReader(io.StringIO(output)))
        assert found == [{key: '' if v is None else str(v) for key, v in row.items()} for row in expected]
        assert [row['command'] for row in found[:2]] == ['', 'xtl.saxs compare a,b.dat']

    def test_csv_without_logs(self):
        run = invoke(app, 'logs', 'list', '--csv')
        assert (run.exit_code, run.output) == (0, 'number,started,outcome,exit_code,duration,command,path\n')

    def test_json_or_csv(self):
        assert invoke(app, 'logs', 'list', '--json', '--csv').exit_code == 2

    def test_table(self, logs):
        run = invoke(app, 'logs', 'list')
        lines = [line.split() for line in run.output.splitlines()]
        assert lines[0] == ['#', 'Started', 'Outcome', 'Duration', 'Command']
        assert lines[3][:4] == ['3', '2026-01-31', '15:47:00', 'failed']
        assert ' '.join(lines[3][4:]) == f'{logs[1].duration} xtl.math spacing 1'

    def test_unfinished(self, logs):
        text = logs[3].path.read_text(encoding='utf-8')
        logs[3].path.write_text(text.partition('\n# Finished')[0], encoding='utf-8')
        line = invoke(app, 'logs', 'list').output.splitlines()[1]
        assert line.split() == ['1', '2026-01-31', '15:49:00', 'unfinished', 'xtl.saxs', 'compare', 'c.dat']

    def test_long_commands(self, logs):
        """They are cut off, and leave the other columns as they are."""
        write('xtl.saxs compare ' + ' '.join(f'sample_{i}.dat' for i in range(100)), 6)
        _, line, *others = invoke(app, 'logs', 'list').output.splitlines()
        assert line.startswith('1  2026-01-31 15:51:00  completed  ')
        assert ' xtl.saxs compare sample_0.dat ' in line
        assert line.endswith('…') and len(others) == 4

    def test_other_files(self, state_dir, logs):
        logs[0].path.with_name('xtl.saxs_compare_20300101-000000.log').touch()
        assert rows()[0] == (1, None)
        assert 'unknown' in invoke(app, 'logs', 'list').output

    def test_nothing(self):
        run = invoke(app, 'logs', 'list')
        assert (run.exit_code, run.output) == (0, 'No logs found\n')
        assert rows() == []

    def test_from_the_shell(self, logs, state_dir, monkeypatch, capsys):
        """The command that runs isn't in the list, and doesn't become the last one."""
        last = (state_dir / 'last').read_text(encoding='utf-8')
        monkeypatch.setattr(sys, 'excepthook', sys.excepthook)  # Typer replaces it
        monkeypatch.setattr(sys, 'argv', ['xtl.admin', 'logs', 'list', 'xtl.admin', '--json'])
        with pytest.raises(SystemExit):
            entry_points.admin()
        assert [row['command'] for row in json.loads(capsys.readouterr().out)] == ['xtl.admin logs list']
        assert len(list((state_dir / 'xtl.admin').iterdir())) == 2
        assert (state_dir / 'last').read_text(encoding='utf-8') == last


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
        assert invoke(app, 'logs', 'show', *args) == (1, f'{message}\n')

    @pytest.mark.parametrize(
        'args', [['--errors'], ['1', '--errors', '--path'], ['1', '--jobs', '--errors'], ['1', '--jobs', '--job', '1']]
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

    def test_errors(self):
        log = write('xtl.test plot', text=''.join(f'{i}\n' for i in range(1, 8)) + 'Error: a\n8\n9\n10\n')
        line = log.problems[0].first
        assert show('1', '--errors').splitlines() == [
            f'{line - 2}-6',
            f'{line - 1}-7',
            f'{line}:Error: a',
            f'{line + 1}-8',
            f'{line + 2}-9',
        ]

    def test_errors_apart_and_close_together(self):
        text = 'Error: a\n1\n2\n3\nError: b\n1\n2\n3\n4\n5\nError: c\n'
        log = write('xtl.test plot', text=text)
        output = show('1', '--errors').splitlines()
        assert output.count('--') == 1
        # Without the lines about the command itself
        assert output[0].endswith('-') and output[1].endswith(':Error: a')
        assert not any('# ' in line for line in output)
        assert len([line for line in output if ':Error' in line]) == len(log.problems) == 3

    def test_no_errors(self):
        write('xtl.test plot')
        assert show('1', '--errors') == 'No warnings or errors found\n'
        write('xtl.test plot', 1, exit_code=1)
        assert 'but it failed' in show('1', '--errors')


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
        'job, message',
        [
            ('0', 'The log has no job 0: see --jobs'),
            ('Fit-9', 'The log has no job Fit-9: see --jobs'),
            ('1', 'The log of Fit-1 is missing, it was deleted with its temporary directory: '),
            ('3', 'The log of Fit-3 is missing, it is not there anymore: '),
            ('5', 'Fit-5 had no log'),
        ],
    )
    def test_not_there(self, job_logs, job, message):
        run = invoke(app, 'logs', 'show', '1', '--job', job)
        assert run.exit_code == 1 and run.output.startswith(message)

    def test_summary(self, job_logs, terminal):
        assert show('--latest').endswith('\n1 job failed. To see why: xtl.admin logs show --latest --job 2 --errors\n')
        assert 'To see why' not in show('1', '--job', '2')
