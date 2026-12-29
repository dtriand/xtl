import csv
from datetime import datetime, timedelta, timezone
import io
import json
import sys

import pytest
from rich.console import Console
from rich.style import Style
from rich.text import Text

from tests.cli.helpers import invoke
from xtl.cli import entry_points
from xtl.cli.admin import app
from xtl.cli.admin.logs._helpers.formatting import LEVEL_STYLES, Part, format_entry
from xtl.cli.admin.logs._helpers.tree import make_tree, print_tree
from xtl.shared.cli import Caller
from xtl.shared.cli.log_files import Level, LogFile
from xtl.shared.cli.logging import CommandLog

STARTED = datetime(2026, 1, 31, 15, 45, tzinfo=timezone(timedelta(hours=1)))

TIME = '2026-01-31 15:45:'
INFO = f'{TIME}00,123 INFO     [AsyncPool#Xa3f9] b'
WARNING = f'{TIME}01,123 WARNING  [AsyncPool#Xa3f9.Fit|1.2] c'
ERROR = f'{TIME}02,123 ERROR    [AsyncPool#Xa3f9.Fit|1] d'
MESSAGES = f'a\n{INFO}\n{WARNING}\n{ERROR}\nTraceback (most recent call last):\nValueError: d\nWarning: e\n'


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


def styles(text: Text) -> dict[str, str]:
    """The parts of a line that have a style."""
    found = {text.plain[span.start : span.end]: str(span.style) for span in text.spans}
    return {**found, **({text.plain: str(text.style)} if text.style else {})}


class TestFormatEntry:
    IN_COMMAND = f'{TIME}00,123 {{:8}} [AsyncPool#Xa3f9.Outer|1.Pool#Yb.Fit|2] a'
    IN_JOB = '[2026-01-31 15:45:00] {} AsyncPool#Xa3f9.Outer|1.Pool#Yb.Fit|2: a'

    @staticmethod
    def format(tmp_path, line: str, *hide: Part) -> list[Text]:
        path = tmp_path / 'a.log'
        path.write_text(line, encoding='utf-8')
        (entry,) = LogFile(path).entries
        return format_entry(entry, line.split('\n'), hide)

    @pytest.mark.parametrize('line', [IN_COMMAND, IN_JOB])
    @pytest.mark.parametrize(
        'level, color',
        [
            ('DEBUG', 'green'),
            ('INFO', 'blue'),
            ('WARNING', 'yellow'),
            ('ERROR', 'bold red'),
            ('CRITICAL', 'bold reverse red'),
        ],
    )
    def test_colors(self, tmp_path, line, level, color):
        """The pools and the level are in color, or the message instead of the level."""
        (text,) = self.format(tmp_path, line.format(level))
        assert text.plain == line.format(level)
        found = styles(text)
        assert found.pop(f'{level:8}' if line is self.IN_COMMAND else level) == color
        assert found.pop('AsyncPool#Xa3f9') == found.pop('Pool#Yb') == 'magenta'
        assert set(found.values()) == {'dim'} and 'a' not in found

        (text,) = self.format(tmp_path, line.format(level), Part.LEVEL)
        assert level not in text.plain and styles(text)['a'] == color

    @pytest.mark.parametrize('level', Level)
    def test_colors_of_live_displays(self, level):
        assert Style.parse(LEVEL_STYLES[level]) == Console().get_style(f'logging.level.{level.value}')

    @pytest.mark.parametrize(
        'hide, expected',
        [
            ([Part.DATE], '[15:45:00] INFO AsyncPool#Xa3f9.Outer|1.Pool#Yb.Fit|2: a'),
            ([Part.TIME, Part.POOL], 'INFO Outer|1>Fit|2: a'),
            ([Part.TIME, Part.JOB], 'INFO AsyncPool#Xa3f9.Pool#Yb: a'),
            ([Part.TIME, Part.JOB, Part.POOL], 'INFO a'),
        ],
    )
    def test_hide_in_job_log(self, tmp_path, hide, expected):
        assert self.format(tmp_path, self.IN_JOB.format('INFO'), *hide)[0].plain == expected

    def test_message_of_a_pool(self, tmp_path):
        line = '[2026-01-31 15:45:00] INFO AsyncPool#Xa3f9: a'
        assert self.format(tmp_path, line, Part.TIME, Part.POOL)[0].plain == 'INFO AsyncPool: a'

    def test_known_problem(self, tmp_path):
        """Without a level that could be in color, all of it is."""
        lines = self.format(tmp_path, 'Missing dependencies:\n- a')
        assert [styles(line) for line in lines] == [{'Missing dependencies:': 'bold red'}, {'- a': 'bold red'}]

    def test_other_lines(self, tmp_path):
        lines = self.format(tmp_path, self.IN_JOB.format('INFO') + '\nb', Part.LEVEL)
        assert styles(lines[1]) == {'b': 'blue'}
        assert styles(self.format(tmp_path, self.IN_JOB.format('INFO') + '\nb')[1]) == {}

    def test_printed(self, tmp_path):
        assert styles(self.format(tmp_path, 'a')[0]) == {}
        assert styles(self.format(tmp_path, 'Error: a')[0]) == {'Error:': 'bold red'}
        assert styles(self.format(tmp_path, 'Warning: a', Part.LEVEL)[0]) == {'Warning: a': 'yellow'}


class TestTree:
    TEXT = (
        f'{TIME}02,000 INFO     [AsyncPool#Xa.Outer|1] later\n'
        f'{TIME}01,000 DEBUG    [AsyncPool#Xa.Outer|1] earlier\n'
        'printed\n\n  text\n'
        f'{TIME}02,500 INFO     [AsyncPool#Xa.Outer|1.Pool#Yb.Fit|2] Executing step 1/2: prepare\n'
        f'{TIME}03,000 WARNING [AsyncPool#Xa.Outer|1.Pool#Yb.Fit|2.1] slow\n'
        f'{TIME}03,000 INFO     [AsyncPool#Xa.Outer|2] fine\n'
        f'{TIME}04,000 ERROR    [library.part] broken\n'
        'Traceback (most recent call last):\n'
        'ValueError: broken\n'
    )

    @staticmethod
    def get_labels(log: LogFile) -> dict[str, dict[str, str]]:
        """What is on the branches, with the parts that have a style."""
        console = Console(file=io.TextIOWrapper(io.BytesIO(), encoding='utf-8'))
        labels, trees = {}, [make_tree(log, log.entries, console)]
        while trees:
            tree = trees.pop()
            labels[tree.label.plain] = styles(tree.label)
            trees += tree.children
        return labels

    @staticmethod
    def print(log: LogFile, encoding: str = 'utf-8', **kwargs) -> list[str]:
        """The lines that a console prints."""
        console = Console(file=io.TextIOWrapper(io.BytesIO(), encoding=encoding, newline='\n'), **kwargs)
        print_tree(console, make_tree(log, log.entries, console))
        console.file.flush()
        return console.file.buffer.getvalue().decode(encoding).splitlines()

    def test_tree(self):
        write('xtl.test fit a.dat', text=self.TEXT)
        assert show('1', '--tree').splitlines() == [
            'xtl.test fit a.dat',
            '├── printed',
            '│     text',
            '├── AsyncPool#Xa',
            '│   ├── Outer|1',
            '│   │   ├── 15:45:01,000 DEBUG    earlier',
            '│   │   ├── 15:45:02,000 INFO     later',
            '│   │   └── Pool#Yb',
            '│   │       └── Fit|2',
            '│   │           ├── 15:45:02,500 INFO     Executing step 1/2: prepare',
            '│   │           └── Fit|2.1: prepare',
            '│   │               └── 15:45:03,000 WARNING  slow',
            '│   └── Outer|2',
            '│       └── 15:45:03,000 INFO     fine',
            '└── library.part',
            '    └── 15:45:04,000 ERROR    broken',
            '        Traceback (most recent call last):',
            '        ValueError: broken',
        ]

    def test_only_some(self):
        """Branches without anything to show are left out."""
        write('xtl.test fit', text=self.TEXT)
        assert show('1', '--tree', '--errors', '--hide', 'time,pool').splitlines() == [
            'xtl.test fit',
            '├── Outer|1',
            '│   └── Fit|2',
            '│       └── Fit|2.1: prepare',
            '│           └── WARNING  slow',
            '└── library.part',
            '    └── ERROR    broken',
            '        Traceback (most recent call last):',
            '        ValueError: broken',
        ]

    def test_no_messages(self):
        write('xtl.test fit')
        assert show('1', '--tree', '--errors') == 'No warnings or errors found\n'
        assert show('1', '--tree') == 'xtl.test fit\n'

    @pytest.mark.parametrize(
        'name, labels',
        [
            ('Fit|1.2', ['Fit|1', 'Fit|1.2']),
            ('Fit|1.2.3', ['Fit|1', 'Fit|1.2', 'Fit|1.2.3']),
            ('Fit|1.1.3', ['Fit|1', 'Fit|1.1: first', 'Fit|1.1.3']),
            # IDs that a pool didn't make
            ('my.job.1', ['my.job', 'my.job.1: own']),
            ('my.job.2', ['my.job.2']),
        ],
    )
    def test_steps(self, name, labels):
        text = f'{TIME}00,000 INFO     [Fit|1] Executing step 1/2: first\n'
        text += f'{TIME}00,000 INFO     [my.job] Skipping step 1/2: own\n{TIME}01,000 ERROR    [{name}] a\n'
        write('xtl.test fit', text=text)
        _, *lines, _ = show('1', '--tree', '--errors').splitlines()
        assert [line.lstrip().removeprefix('└── ') for line in lines] == labels

    def test_colors(self):
        """Names of jobs have the color of the worst message in them. What the tree is drawn with has none."""
        labels = self.get_labels(write('xtl.test fit', text=self.TEXT))
        assert labels['15:45:01,000 DEBUG    earlier'] == {'15:45:01,000': 'dim', 'DEBUG   ': 'green'}
        assert labels['Outer|1'] == {'Outer|1': 'bold yellow'}
        assert labels['Outer|2'] == {'Outer|2': 'bold blue'}
        assert labels['AsyncPool#Xa'] == {'AsyncPool#Xa': 'magenta'}

    def test_colors_of_steps(self):
        """They have the color of their job, but the jobs that they start have their own."""
        messages = [
            ('WARNING', 'Fit|1'),
            ('INFO', 'Fit|1.1'),
            ('DEBUG', 'Fit|1.1.2'),
            ('INFO', 'Fit|1.1.Pool#Xa.Sub|1'),
        ]
        text = ''.join(f'{TIME}00,000 {level:8} [{name}] a\n' for level, name in messages)
        labels = self.get_labels(write('xtl.test fit', text=text))
        assert {name: found[name] for name, found in labels.items() if '|' in name} == {
            'Fit|1': 'bold yellow',
            'Fit|1.1': 'bold yellow',
            'Fit|1.1.2': 'bold yellow',
            'Sub|1': 'bold blue',
        }

    @pytest.mark.parametrize('is_terminal', [True, False])
    def test_folded(self, is_terminal):
        """In a terminal, long lines stay in their branch. Another program gets them whole."""
        messages = [f'{TIME}02,000 INFO     [Pool#Xa.Fit|1] {message}\n' for message in ('word ' * 60, 'b')]
        log = write('xtl.test fit', text=''.join(messages))
        lines = self.print(log, force_terminal=is_terminal, color_system=None, width=60)
        folded = [line for line in lines if 'word' in line]
        if is_terminal:
            assert len(folded) > 5 and max(map(len, lines)) <= 60
            assert {line[:12] for line in folded} == {'        ├── ', '        │   '}
        else:
            assert len(folded) == 1 and folded[0].count('word') == 60
        assert lines[-1] == '        └── 15:45:02,000 INFO     b'

    def test_ascii(self):
        lines = self.print(write('xtl.test fit', text='é │\n' + self.TEXT), encoding='ascii')
        assert lines[1:5] == ['+-- ? ?', '+-- printed', '|     text', '+-- AsyncPool#Xa']
        assert lines[-4] == '`-- library.part'

    def test_deeper_than_the_terminal(self):
        name = '.'.join(f'Pool#X{i}.Fit|{i}' for i in range(10))
        log = write('xtl.test fit', text=f'{TIME}02,000 INFO     [{name}] some words\n')
        assert 'Fit|0' in ' '.join(self.print(log, force_terminal=True, color_system=None, width=30))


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
