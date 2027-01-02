"""
Tests for the tables of recorded runs.
"""

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import shutil
import sys
from typing import ClassVar

import numpy as np
import pytest
import pytest_asyncio

from tests.jobs.provenance.helpers import Copies, TwoCopies, TwoCopiesConfig, copy_config
from tests.jobs.provenance.test_runs import job_data, write_run
from xtl.jobs.provenance import RECORD_NAME, Column, JobSummary, Outcome, Report
from xtl.jobs.provenance.reports import ReportTable
from xtl.jobs.provenance.runs import SUMMARY_NAME
from xtl_core.options import Option

STARTED = datetime(2026, 1, 31, 15, 45, tzinfo=timezone.utc)


class Letters(JobSummary):
    """The letters of a copy, in a table of their own."""

    text: str = Option(..., desc='The copy')
    fails: ClassVar[bool] = False

    @classmethod
    def from_run(cls, run):
        return cls(text=run.config.target.read_text(encoding='utf-8'))

    def get_outcome(self):
        return Outcome('partial', 'only a word') if ' ' not in self.text else Outcome()

    @classmethod
    def get_columns(cls):
        return {
            'runs': [
                Column('bytes', 'Size', unit='B', is_key=True),
                Column('upper', 'In capitals', is_detailed=True),
            ],
            'letters': [Column('letter', 'Letter', is_key=True), Column('code', 'Code', is_detailed=True)],
        }

    @classmethod
    def get_rows(cls, run, table, *, detailed=False):
        if cls.fails:
            raise RuntimeError('no letters')
        text = run.summary.text if run.summary is not None else ''
        if table == 'runs':
            return [run.record.metrics | ({'upper': text.upper()} if detailed else {})]
        return [{'letter': letter, 'code': ord(letter)} for letter in text[:2]]


class Lettered(Copies):
    _summary = Letters


def run_data(job_cls: str = 'gone.CopyJob', **kwargs) -> dict:
    return {'job': job_data(job_cls), 'slug': job_cls.rpartition('.')[2], 'started': STARTED, **kwargs}


def names(table: ReportTable) -> list[str]:
    return [column.name for column in table.columns]


class TestColumn:
    def test_header(self):
        assert Column('d_min').header == 'd_min'
        assert Column('d_min', 'Resolution', unit='Å').header == 'Resolution (Å)'
        # The function gives the unit
        assert Column('time', 'Time', unit='s', format=lambda value: f'{value} s').header == 'Time'

    @pytest.mark.parametrize(
        'fmt, value, expected',
        [
            ('.2f', 1.234, '1.23'),
            ('.2f', None, ''),
            ('.2f', 'text', 'text'),
            ('', 0.1 + 0.2, '0.3'),
            ('', 12, '12'),
            ('', True, 'True'),
            ('', datetime(2026, 1, 31, 15, 45), '2026-01-31 15:45:00'),
            (str.upper, 'a', 'A'),
        ],
    )
    def test_format_value(self, fmt, value, expected):
        assert Column('a', format=fmt).format_value(value) == expected

    def test_time_zone(self):
        local = STARTED.astimezone()
        assert Column('a').format_value(STARTED) == f'{local:%Y-%m-%d %H:%M:%S}'


class TestRuns:
    """Tables of jobs without columns of their own."""

    def test_values(self, tmp_path):
        write_run(
            tmp_path / 'a',
            **run_data(
                finished=STARTED + timedelta(seconds=90),
                metrics={'size': 3.5, 'outcome': 'complete'},
                env={'host': 'node01', 'xtl': '1.0', 'dependencies': {'copy': '2.1'}},
            ),
        )
        (table,) = Report.from_runs([tmp_path / 'a']).tables
        assert (table.job, table.name) == ('CopyJob', 'runs')
        assert names(table) == ['directory', 'status', 'started', 'duration', 'size', 'message', 'host', 'versions']
        assert table.rows == [
            {
                'directory': tmp_path / 'a',
                'status': 'completed',
                'started': STARTED,
                'duration': 90.0,
                'size': 3.5,
                'message': None,
                'host': 'node01',
                'versions': 'xtl 1.0, copy 2.1',
            }
        ]

    @pytest.mark.parametrize(
        'status, expected',
        [('succeeded', 'completed'), ('failed', 'failed'), ('cancelled', 'cancelled'), ('running', 'unfinished')],
    )
    def test_status(self, tmp_path, status, expected):
        error = {'type': 'ValueError', 'message': 'boom'} if status == 'failed' else None
        write_run(tmp_path, **run_data(status=status, error=error))
        (row,) = Report.from_runs([tmp_path]).tables[0].rows
        assert row['status'] == expected
        assert row['message'] == ('boom' if error else None)
        assert row['duration'] is None

    def test_partial_without_the_class(self, tmp_path):
        write_run(tmp_path, **run_data(metrics={'outcome': 'partial'}))
        (row,) = Report.from_runs([tmp_path]).tables[0].rows
        assert (row['status'], row['message']) == ('partial', None)

    def test_different_metrics(self, tmp_path):
        write_run(tmp_path / 'a', **run_data(metrics={'x': 1, 'status': 5}))
        write_run(tmp_path / 'b', **run_data(metrics={'y': math.nan}))
        (table,) = Report.from_runs([tmp_path / 'a', tmp_path / 'b']).tables
        assert names(table)[4:7] == ['x', 'metrics.status', 'y']
        assert [[row[name] for name in ('x', 'metrics.status', 'y')] for row in table.rows] == [
            [1, 5, None],
            [None, None, None],
        ]

    def test_many_metrics(self, tmp_path):
        write_run(tmp_path, **run_data(metrics={f'm{i}': i for i in range(10)}))
        (table,) = Report.from_runs([tmp_path]).tables
        assert [c.name for c in table.columns if c.is_key][4:] == [f'm{i}' for i in range(6)]

    def test_order(self, tmp_path):
        for i, name in enumerate(['run10', 'run2', 'run1']):
            write_run(tmp_path / name, **run_data(started=STARTED + timedelta(hours=i)))
        directories = [tmp_path / name for name in ('run2', 'run10', 'run1', 'run2')]

        def order(**kwargs):
            return [row['directory'].name for row in Report.from_runs(directories, **kwargs).tables[0].rows]

        assert order() == ['run1', 'run2', 'run10']
        assert order(by_time=True) == ['run10', 'run2', 'run1']

    def test_types_of_jobs(self, tmp_path):
        for name, job_cls in [('a', 'x.Fit'), ('b', 'x.Copy'), ('c', 'y.Copy'), ('d', 'x.Fit')]:
            write_run(tmp_path / name, **run_data(job_cls))
        report = Report.from_runs(tmp_path / name for name in 'abcd')
        # The whole path only if the name isn't enough
        assert [(table.job, len(table.rows)) for table in report.tables] == [('x.Copy', 1), ('y.Copy', 1), ('Fit', 2)]
        assert [table.job for table in report.select(job='Fit').tables] == ['Fit']
        assert report.select(table='other').tables == []

    def test_record_without_a_job(self, tmp_path):
        write_run(tmp_path, slug='Old')
        assert Report.from_runs([tmp_path]).tables[0].job == 'Old'

    def test_problems(self, tmp_path):
        write_run(tmp_path / 'good', **run_data())
        (tmp_path / 'empty').mkdir()
        (tmp_path / 'broken').mkdir()
        (tmp_path / 'broken' / RECORD_NAME).write_text('{', encoding='utf-8')
        report = Report.from_runs(tmp_path / name for name in ('gone', 'empty', 'broken', 'good'))
        assert [row['directory'].name for row in report.tables[0].rows] == ['good']
        assert [problem.directory.name for problem in report.problems] == ['gone', 'empty', 'broken']
        messages = [problem.message for problem in report.problems]
        assert messages[:2] == ['The directory does not exist', 'No record of a run in it']
        assert messages[2].startswith('Could not read the record')
        # They stay if only some tables are picked
        assert report.select(job='other').problems == report.problems

    def test_nothing(self):
        report = Report.from_runs([])
        assert (report.tables, report.problems) == ([], [])

    @pytest.mark.asyncio
    async def test_steps_are_left_out(self, tmp_path, source):
        await TwoCopies(TwoCopiesConfig(job_directory=tmp_path / 'job', source=source)).run()
        directories = [tmp_path / 'job', *(tmp_path / 'job').glob('*_second')]
        assert len(directories) == 2
        (table,) = Report.from_runs(directories).tables
        assert (table.job, len(table.rows)) == ('TwoCopies', 1)


class TestSummaries:
    """Tables of jobs that have columns of their own."""

    @pytest_asyncio.fixture(loop_scope='function')
    async def runs(self, tmp_path, source) -> list[Path]:
        word = tmp_path / 'word.txt'
        word.write_text('word', encoding='utf-8')
        configs = [
            copy_config(tmp_path, source, 'a'),
            copy_config(tmp_path, word, 'b'),
            copy_config(tmp_path, source, 'c', should_fail=True),
        ]
        for config in configs:
            await Lettered(config).run()
        return [config.job_directory for config in configs]

    @pytest.mark.asyncio
    async def test_tables(self, runs):
        report = Report.from_runs(runs)
        assert report.problems == []
        table, letters = report.tables
        assert names(table)[4:-3] == ['bytes']
        assert [row['bytes'] for row in table.rows] == [9, 4, None]
        assert [row['status'] for row in table.rows] == ['completed', 'partial', 'failed']
        assert [row['message'] for row in table.rows] == [None, 'only a word', 'boom']
        assert (letters.name, names(letters)) == ('letters', ['directory', 'letter'])
        assert [(row['directory'].name, row['letter']) for row in letters.rows] == [
            *[('a', 's'), ('a', 'o')],
            *[('b', 'w'), ('b', 'o')],
        ]

    @pytest.mark.asyncio
    async def test_title(self, runs, tmp_path, monkeypatch):
        assert Report.from_runs(runs).get_title() == 'Run report'
        monkeypatch.setattr(Letters, 'get_title', classmethod(lambda cls: 'Letters'))
        report = Report.from_runs(runs)
        assert (report.get_title(), report.to_dict()['title']) == ('Letters', 'Letters')

        # Not if there are other jobs, until only its tables are picked
        write_run(tmp_path / 'other', **run_data())
        report = Report.from_runs([*runs, tmp_path / 'other'])
        assert report.get_title() == 'Run report'
        assert report.select(job='Lettered').get_title() == 'Letters'

    @pytest.mark.asyncio
    async def test_detailed(self, runs):
        table, letters = Report.from_runs(runs, detailed=True).tables
        assert names(table)[4:-3] == ['bytes', 'upper']
        assert [row['upper'] for row in table.rows] == ['SOME TEXT', 'WORD', '']
        assert letters.rows[0]['code'] == ord('s')

    @pytest.mark.asyncio
    async def test_moved(self, runs, tmp_path):
        shutil.move(runs[1], tmp_path / 'moved')
        (row,) = Report.from_runs([tmp_path / 'moved']).tables[0].rows
        assert (row['directory'], row['message']) == (tmp_path / 'moved', 'only a word')

    @pytest.mark.asyncio
    async def test_broken_summary(self, runs):
        (runs[1] / SUMMARY_NAME).write_text('{', encoding='utf-8')
        report = Report.from_runs(runs)
        # Said once, and the run stays
        assert [problem.directory for problem in report.problems] == [runs[1]]
        assert report.problems[0].message.startswith('Could not read the summary')
        assert [row['status'] for row in report.tables[0].rows] == ['completed', 'partial', 'failed']
        assert [row['bytes'] for row in report.tables[0].rows] == [9, None, None]

    @pytest.mark.asyncio
    async def test_error_in_get_rows(self, runs, monkeypatch):
        monkeypatch.setattr(Letters, 'fails', True)
        report = Report.from_runs(runs)
        assert [(p.directory, p.message) for p in report.problems] == [(run, 'no letters') for run in runs]
        assert len(report.tables[0].rows) == 3

    @pytest.mark.asyncio
    async def test_too_many_rows(self, runs, monkeypatch):
        monkeypatch.setattr(Letters, 'get_rows', classmethod(lambda cls, run, table, detailed: [{'bytes': 1}] * 2))
        report = Report.from_runs(runs[:1])
        assert report.tables[0].rows[0]['bytes'] == 1
        assert report.problems[0].message == 'Letters gave 2 rows for it instead of one'

    @pytest.mark.asyncio
    async def test_only_columns(self, runs, monkeypatch):
        """The metrics have the values then."""
        monkeypatch.setattr(Letters, 'get_rows', classmethod(JobSummary.get_rows.__func__))
        table, letters = Report.from_runs(runs).tables
        assert [row['bytes'] for row in table.rows] == [9, 4, None]
        assert letters.rows == []

    @pytest.mark.asyncio
    async def test_columns_that_every_run_has(self, runs, monkeypatch):
        monkeypatch.setattr(Letters, 'get_columns', classmethod(lambda cls: {'runs': [Column('status')]}))
        with pytest.raises(ValueError, match='status'):
            Report.from_runs(runs)


class TestBase:
    @staticmethod
    def base(*directories: Path) -> Path | None:
        """Of a report with each run in a table of its own."""
        return Report([ReportTable('Job', 'runs', [], [{'directory': d}]) for d in directories]).get_base()

    def test_shared(self, tmp_path):
        assert self.base(tmp_path / 'a' / '1', tmp_path / 'a' / '2') == tmp_path / 'a'
        assert self.base(tmp_path / 'a' / '1', tmp_path / 'ab') == tmp_path
        # A run always has a name, also if it's the only one, or if another is in it
        assert self.base(tmp_path / 'a') == tmp_path
        assert self.base(tmp_path / 'a', tmp_path / 'a' / '1') == tmp_path

    def test_none(self, tmp_path):
        root = Path(tmp_path.anchor)
        assert self.base() is None
        assert self.base(root / 'a' / '1', root / 'b' / '1') is None

    def test_other_drives(self, tmp_path):
        if not tmp_path.drive:
            pytest.skip('Only Windows has drives')
        assert self.base(Path('C:/a/1'), Path('D:/a/1')) is None


class TestSetup:
    """How the runs were started, and the report."""

    def test_origin(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'argv', ['/opt/bin/xtl.jobs', 'summarize', 'a b'])
        monkeypatch.chdir(tmp_path)
        report = Report()
        assert list(report.origin) == ['command', 'cwd', 'host', 'user']
        assert report.origin['command'] == ['xtl.jobs', 'summarize', 'a b']
        assert report.origin['cwd'] == str(Path.cwd())

    def test_different_values(self, tmp_path):
        envs = [
            {'command': ['xtl.copy', 'a'], 'host': 'node01', 'pid': 1, 'xtl': '1.0', 'dependencies': {'copy': '2.1'}},
            {'command': ['xtl.copy', 'b'], 'host': 'node01', 'pid': 2, 'xtl': '1.0', 'dependencies': {'copy': '2.1'}},
            {'command': ['xtl.copy', 'b'], 'host': 'node01', 'pid': 3, 'xtl': '1.0'},
            # A notebook, and a record from before commands were kept
            {'command': None, 'host': 'node02'},
            {},
        ]
        for i, env in enumerate(envs):
            write_run(tmp_path / f'{i}', **run_data('x.Copy' if i < 4 else 'x.Fit', env=env))
        report = Report.from_runs(tmp_path / f'{i}' for i in range(5))
        assert report.get_setup() == {
            'command': [(('xtl.copy', 'b'), 2), (('xtl.copy', 'a'), 1)],
            'host': [('node01', 3), ('node02', 1)],
            'versions': [('xtl 1.0, copy 2.1', 2), ('xtl 1.0', 1)],
        }
        # Only of the runs in its tables
        assert report.select(job='Fit').get_setup() == {}

    def test_equally_frequent_values(self, tmp_path):
        """In the order of the runs in the table, not that in which they were read."""
        for name in ('run10', 'run2'):
            write_run(tmp_path / name, **run_data(env={'host': f'host of {name}'}))
        report = Report.from_runs([tmp_path / 'run10', tmp_path / 'run2'])
        assert report.get_setup() == {'host': [('host of run2', 1), ('host of run10', 1)]}

    def test_commands(self, tmp_path):
        """Each with the places where it ran."""
        a, b = ['xtl.copy', 'a'], ['xtl.copy', 'b']
        envs = [
            {'command': a, 'cwd': '/data', 'user': 'anna', 'host': 'node01'},
            {'command': b, 'cwd': '/data', 'user': 'anna', 'host': 'node02'},
            {'command': b, 'cwd': '/data', 'user': 'anna', 'host': 'node01'},
            {'command': b, 'cwd': '/data', 'user': 'ben', 'host': 'node02'},
            # Before commands were kept, and nothing of use
            {'host': 'node03', 'user': 'anna'},
            {'python': '3.12'},
        ]
        for i, env in enumerate(envs):
            write_run(tmp_path / f'{i}', **run_data(env=env))
        assert Report.from_runs(tmp_path / f'{i}' for i in range(len(envs))).get_commands() == [
            (tuple(b), 3, {'cwd': ['/data'], 'user': ['anna', 'ben'], 'host': ['node02', 'node01']}),
            (tuple(a), 1, {'cwd': ['/data'], 'user': ['anna'], 'host': ['node01']}),
            (None, 1, {'cwd': [], 'user': ['anna'], 'host': ['node03']}),
        ]

    def test_run_in_several_tables(self, tmp_path):
        rows = [{'directory': tmp_path}] * 2
        tables = [ReportTable('Job', name, [], rows) for name in ('runs', 'letters')]
        assert Report(tables, environments={tmp_path: {'host': 'node01'}}).get_setup() == {'host': [('node01', 1)]}

    def test_period(self, tmp_path):
        def period(*runs: tuple[int, int | None]):
            """Of runs that started after some minutes, and finished after some more, or didn't."""
            for i, (start, minutes) in enumerate(runs):
                started = STARTED + timedelta(minutes=start)
                finished = started + timedelta(minutes=minutes) if minutes is not None else None
                write_run(tmp_path / f'{i}', **run_data(started=started, finished=finished))
            report = Report.from_runs(tmp_path / f'{i}' for i in range(len(runs)))
            return [(time - STARTED) / timedelta(minutes=1) for time in report.get_period()]

        # The one that started last may not be the one that finished last
        assert period((5, 30), (10, 5)) == [5, 35]
        assert period((5, 1), (10, None)) == [5, 10]
        assert Report().get_period() is None

    def test_json(self, tmp_path):
        write_run(tmp_path, **run_data(env={'command': ['xtl.copy', 'a b']}, finished=STARTED + timedelta(minutes=1)))
        report = Report.from_runs([tmp_path])
        data = json.loads(report.to_json())
        assert data['origin'] == report.origin
        assert data['setup'] == {'command': [{'value': ['xtl.copy', 'a b'], 'runs': 1}]}
        start, end = map(datetime.fromisoformat, data['period'])
        assert (start, end) == (STARTED, STARTED + timedelta(minutes=1))


class TestOutput:
    def test_json(self, tmp_path):
        metrics = {'a': math.nan, 'b': math.inf, 'c': 'é', 'd': [1, 2]}
        write_run(tmp_path / 'a', **run_data(metrics=metrics))
        data = json.loads(Report.from_runs([tmp_path / 'a', tmp_path / 'gone']).to_json())
        (table,) = data['tables']
        assert (table['job'], table['name']) == ('CopyJob', 'runs')
        assert table['columns'][3] == {
            'name': 'duration',
            'title': 'Duration',
            'unit': 's',
            'better': None,
            'is_key': True,
            'description': 'How long the run took',
        }
        (row,) = table['rows']
        assert row['directory'] == str(tmp_path / 'a')
        assert datetime.fromisoformat(row['started']) == STARTED
        assert [row[name] for name in 'abcd'] == [None, 'inf', 'é', [1, 2]]
        assert data['problems'] == [{'directory': str(tmp_path / 'gone'), 'message': 'The directory does not exist'}]

    def test_numpy(self, tmp_path):
        columns = [Column('a'), Column('b')]
        table = ReportTable('Job', 'runs', columns, [{'a': np.float32(0.5), 'b': np.int64(3)}])
        assert json.dumps(table.to_dict()['rows']) == '[{"a": 0.5, "b": 3}]'

    def test_csv(self, tmp_path):
        write_run(tmp_path, **run_data(metrics={'a': 0.1 + 0.2, 'b': 'x,y'}))
        (table,) = Report.from_runs([tmp_path]).tables
        header, line = table.to_table().to_csv().splitlines()
        assert header == 'directory,status,started,duration,a,b,message,host,versions'
        # The value itself, and nothing for what isn't known
        assert line.endswith(',completed,' + STARTED.astimezone().isoformat() + ',,0.30000000000000004,"x,y",,,')
