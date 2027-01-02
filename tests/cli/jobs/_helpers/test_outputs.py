from datetime import datetime
import json
from pathlib import Path

import pytest

from tests.tui.pools.helpers import console, output
from xtl.cli.jobs._helpers.outputs import make_files, print_table
from xtl.jobs.provenance import Column, Report
from xtl.jobs.provenance.reports import ReportTable


@pytest.fixture
def report(tmp_path) -> Report:
    runs = ReportTable(
        'Job',
        'runs',
        [
            Column('directory', 'Run', is_key=True),
            Column('status', 'Status', is_key=True),
            Column('started', 'Started', is_key=True),
            Column('d', 'Resolution', unit='Å', format='.2f', is_key=True),
            Column('message', 'Message'),
        ],
        [
            {
                'directory': tmp_path / 'a',
                'status': 'failed',
                'started': datetime(2026, 1, 31),
                'd': 1.5,
                'message': 'a [b]\nc',
            },
            {'directory': tmp_path / 'b', 'status': 'x', 'started': None, 'd': None, 'message': None},
        ],
    )
    sets = ReportTable('Job', 'sets', [Column('directory'), Column('n')], [{'directory': tmp_path / 'a', 'n': 1}])
    return Report([runs, sets])


class TestMakeFiles:
    def test_csv(self, report, tmp_path):
        files = make_files(report, [Path('a/b.CSV')])
        assert list(files) == [Path('a/b.CSV'), Path('a/b_sets.CSV')]
        assert files[Path('a/b_sets.CSV')] == f'directory,n\n{tmp_path / "a"},1\n'

    def test_csv_of_one_table(self, report, tmp_path):
        files = make_files(report.select(table='sets'), [Path('b.csv')])
        assert files == {Path('b.csv'): f'directory,n\n{tmp_path / "a"},1\n'}

    def test_json(self, report):
        files = make_files(report, [Path('b.json'), Path('b.json')])
        assert json.loads(files[Path('b.json')]) == report.to_dict()

    def test_html(self, report):
        files = make_files(report, [Path('b.html')])
        # All tables in one page
        assert files[Path('b.html')].count('</table>') == 2

    def test_same_file(self, report):
        with pytest.raises(ValueError, match='b_sets.csv'):
            make_files(report, [Path('b_sets.csv'), Path('b.csv')])


class TestPrintTable:
    def test_table(self, report, tmp_path):
        c = console()
        print_table(c, report.tables[0], tmp_path)
        lines = [line.rstrip() for line in output(c).splitlines()]
        assert lines[0].split() == ['Run', 'Status', 'Started', 'Resolution', '(Å)']
        assert lines[1].split() == ['a', 'failed', '2026-01-31', '00:00:00', '1.50']
        assert lines[2].split() == ['b', 'x']
        # Only the first line, as it is
        assert lines[3:] == ['', 'a: a [b]']

    def test_without_key_columns(self, report, tmp_path):
        """All are shown, and there are no messages."""
        c = console()
        print_table(c, report.tables[1], tmp_path)
        assert output(c).split() == ['directory', 'n', 'a', '1']

    def test_without_a_base(self, report, tmp_path):
        c = console()
        print_table(c, report.tables[0], None)
        # In the table it may be folded, but not in the messages
        assert output(c).splitlines()[-1] == f'{tmp_path / "a"}: a [b]'
