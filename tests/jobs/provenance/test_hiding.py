"""
Tests for reports without sensitive information.
"""

import json
from pathlib import Path

import pytest

from xtl.jobs.provenance import Column, Report
from xtl.jobs.provenance.hiding import HIDEABLE, hide
from xtl.jobs.provenance.html_report import make_html
from xtl.jobs.provenance.reports import Problem, ReportTable


def make_report(*directories: Path, **values) -> Report:
    """Each run has the same values."""
    names = ('directory', 'status', *values, 'versions')
    rows = [{'directory': d, 'status': 'failed', **values, 'versions': 'xtl 1.0'} for d in directories]
    env = {'command': ('xtl.copy', 'a'), 'cwd': '/home/anna/work', 'host': 'node01.lab.org', 'user': 'anna'}
    return Report(
        [ReportTable('Job', 'runs', [Column(name) for name in names], rows)],
        origin=env | {'command': ['xtl.jobs', 'summarize'], 'host': 'pc3'},
        environments={d: env | {'platform': 'Linux'} for d in directories},
    )


def clean(text: str, *what: str, base: Path = Path('/data/my project')) -> str:
    """The text as the message of a run."""
    (row,) = hide(make_report(base / 'run1', message=text), what).tables[0].rows
    return row['message']


def clean_word(word: str, *what: str, base: Path = Path('/data/my project')) -> str:
    """The word as an argument of a command."""
    report = make_report(base / 'run1')
    report.origin['command'] = ['run', word]
    return hide(report, what).origin['command'][1]


class TestHide:
    def test_nothing(self, tmp_path):
        report = make_report(tmp_path)
        assert hide(report, []) is report

    def test_unknown(self):
        with pytest.raises(ValueError, match='Not one of user, .*: all, time'):
            hide(Report(), ['time', 'user', 'all'])

    def test_original_stays(self, tmp_path):
        report = make_report(tmp_path / 'run1', message='/data/x/y', host='node01')
        before = report.to_json()
        hide(report, HIDEABLE)
        assert report.to_json() == before

    def test_all(self, tmp_path):
        """Nothing is left in any format."""
        message = f'anna on node01: {tmp_path / "run1" / "a.txt"}'
        report = make_report(tmp_path / 'run1', tmp_path / 'run2', message=message, host='node01.lab.org')
        report.problems = [Problem(tmp_path / 'gone', f'No {tmp_path / "gone"}')]
        report = hide(report, HIDEABLE)
        data = json.loads(report.to_json())
        assert data['hidden'] == sorted(HIDEABLE)
        assert data['setup'] == {'platform': [{'value': 'Linux', 'runs': 2}]}
        assert [row['directory'] for row in data['tables'][0]['rows']] == ['run1', 'run2']
        for text in (report.to_json(), make_html(report).split('</style>')[1], str(report.tables[0].to_table())):
            for word in ('anna', 'node01', 'pc3', 'xtl.copy', 'summarize', tmp_path.name):
                assert word not in text
        assert '<dt>Report</dt>' not in make_html(report)

    @pytest.mark.parametrize('name', ['user', 'host', 'command', 'cwd'])
    def test_one(self, tmp_path, name):
        """The others stay."""
        report = make_report(tmp_path / 'run1')
        new = hide(report, [name])
        for old_env, env in [
            (report.origin, new.origin),
            (report.environments[tmp_path / 'run1'], *new.environments.values()),
        ]:
            assert env[name] is None
            others = [n for n in old_env if n != name and not (name == 'user' and n == 'cwd')]
            assert all(env[n] == old_env[n] for n in others)

    def test_hidden_command(self, tmp_path):
        text = make_html(hide(make_report(tmp_path / 'run1'), ['command']))
        assert text.count('<span class="dim">command hidden</span>') == 2

    def test_column(self, tmp_path):
        report = hide(make_report(tmp_path / 'run1', host='node01'), ['host'])
        assert [column.name for column in report.tables[0].columns] == ['directory', 'status', 'versions']
        assert list(report.tables[0].rows[0]) == ['directory', 'status', 'versions']

    def test_values(self):
        """Also those within others, but not numbers."""
        values = {'a': Path('/x/y/b c.txt'), 'b': [1, '/x/y/d'], 'c': {'/x/y/e': ('/x/y/f',)}, 'd': 1.5}
        (row,) = hide(make_report(Path('/data/run1'), **values), ['paths']).tables[0].rows
        assert [row[name] for name in 'abcd'] == [Path('b c.txt'), [1, 'd'], {'e': ['f']}, 1.5]


class TestDirectories:
    @staticmethod
    def read(report: Report) -> list[Path]:
        assert list(report.environments) == [row['directory'] for row in report.tables[0].rows]
        return list(report.environments)

    def test_relative(self, tmp_path):
        report = make_report(tmp_path / 'a' / '1', tmp_path / 'b')
        report.problems = [Problem(path, '') for path in (tmp_path / 'a' / '1', tmp_path, tmp_path.parent / 'other')]
        report = hide(report, ['paths'])
        assert self.read(report) == [Path('a/1'), Path('b')]
        assert report.get_base() is None
        # The name of the shared directory isn't there either
        assert [problem.directory for problem in report.problems] == [Path('a/1'), Path('.'), Path('other')]

    def test_no_shared_directory(self, tmp_path):
        """Runs with the same name are still different ones."""
        root = Path(tmp_path.anchor)
        report = hide(make_report(root / 'a' / 'run', root / 'b' / 'run', root / 'c' / 'run'), ['paths'])
        assert self.read(report) == [Path('run'), Path('run (2)'), Path('run (3)')]
        assert report.get_setup()['platform'] == [('Linux', 3)]

    def test_user(self, tmp_path):
        root = Path(tmp_path.anchor)
        report = hide(make_report(root / 'home' / 'anna' / 'run', root / 'home' / 'ben' / 'run'), ['user'])
        assert self.read(report) == [root / 'home' / '<user>' / 'run', root / 'home' / '<user>' / 'run (2)']


class TestNames:
    @pytest.mark.parametrize(
        'text, expected',
        [
            ('Anna has no access', '<user> has no access'),
            ('/scratch/anna_x/joanna', '/scratch/<user>_x/joanna'),
            # Others, by their home directories
            ('/home/ben/x and /Users/ben', '/home/<user>/x and /Users/<user>'),
            (r'C:\Users\Ben Smith\x', r'C:\Users\<user>\x'),
            (r"'C:\\Users\\ben\\x'", r"'C:\\Users\\<user>\\x'"),
            ('on node01', 'on node01'),
        ],
    )
    def test_user(self, text, expected):
        assert clean(text, 'user') == expected

    def test_host(self):
        assert clean('node01.lab.org, NODE01, node011 and pc3', 'host') == '<host>, <host>, node011 and <host>'

    def test_ip_address(self):
        """Its first number isn't a name."""
        report = make_report(Path('/data/run1'), message='10 of 10.0.0.1')
        report.origin['host'] = '10.0.0.1'
        assert hide(report, ['host']).tables[0].rows[0]['message'] == '10 of <host>'

    def test_command(self):
        assert clean_word('--out=/home/anna/x', 'user') == '--out=/home/<user>/x'


class TestPaths:
    @pytest.mark.parametrize(
        'text, expected',
        [
            ('No /x/y/a.txt: gone', 'No a.txt: gone'),
            ('/x/y/a, (/x/y/b) and /x/y/c/', 'a, (b) and c'),
            ("No such file: '/x/my data/a b.txt'", "No such file: 'a b.txt'"),
            (r'No C:\x\my data\a.txt', 'No a.txt'),
            (r"No 'C:\\x\\a b.txt'", "No 'a b.txt'"),
            (r'\\server\share\a.txt and \\server\share', 'a.txt and share'),
            ('~/x/a.txt and ~ben/b.txt', 'a.txt and b.txt'),
            ('file:///x/y/a.txt and file:///C:/x/a.txt', 'a.txt and a.txt'),
            ('PATH=/x/y/a:/x/y/b', 'PATH=a:b'),
            ('/home/ben/a.txt', 'a.txt'),
        ],
    )
    def test_text(self, text, expected):
        assert clean(text, 'paths') == expected
        # The placeholders of names don't get in the way
        assert clean(text, 'paths', 'user', 'host') == expected

    @pytest.mark.parametrize(
        'text',
        ['a/b and ../a/b', 'https://example.org/a/b', '1/2 or 1 / 2', 'I/sigma', '/tmp is full', 'C:\\', 'x: y', ''],
    )
    def test_others_stay(self, text):
        assert clean(text, 'paths') == text

    @pytest.mark.parametrize('base', ['/data/my project', '/home/anna/my project'])
    def test_shared_directory(self, base):
        for what in (['paths'], ['paths', 'user']):
            assert clean(f'No {base}/run1/a.txt', *what, base=Path(base)) == 'No run1/a.txt'
            assert clean(f'Nothing in {base}.', *what, base=Path(base)) == 'Nothing in ..'
            assert clean(f'Nothing in {base}2/a', *what, base=Path(base)) == 'Nothing in a'

    def test_error(self, tmp_path):
        """Windows doubles the separators in it."""
        try:
            (tmp_path / 'run1' / 'a b.txt').read_text(encoding='utf-8')
        except OSError as e:
            text = clean(str(e), 'paths', base=tmp_path)
        assert tmp_path.name not in text
        assert 'run1' in text and 'a b.txt' in text

    @pytest.mark.parametrize(
        'word, expected',
        [
            ('/x/my data/a b.txt', 'a b.txt'),
            ('--in=/x/my data/a b.txt', '--in=a b.txt'),
            ('-I/x/y/a', '-Ia'),
            ('/data/my project/run1', 'run1'),
            ('--in=/data/my project', '--in=.'),
            ('a/b', 'a/b'),
            ('--size=5', '--size=5'),
            ('print("/x/y/a")', 'print("a")'),
        ],
    )
    def test_command(self, word, expected):
        assert clean_word(word, 'paths') == expected
