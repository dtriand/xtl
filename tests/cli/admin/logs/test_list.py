import csv
import io
import json
import sys

import pytest

from tests.cli.admin.logs.conftest import write
from tests.cli.helpers import invoke
from xtl.cli import entry_points
from xtl.cli.admin import app


def rows(*args) -> list[tuple]:
    run = invoke(app, 'logs', 'list', *args, '--json')
    assert run.exit_code == 0, run.output
    return [(row['number'], row['command']) for row in json.loads(run.output)]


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
