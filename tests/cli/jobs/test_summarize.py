import csv
import io
import json
from pathlib import Path

import pytest

from tests.cli.helpers import invoke
from xtl.cli.jobs import app
from xtl.cli.jobs.summarize import Hideable
from xtl.jobs.provenance.hiding import HIDEABLE


def summarize(*args, exit_code: int = 0) -> str:
    run = invoke(app, 'summarize', *args)
    assert run.exit_code == exit_code, run.output
    return run.output


def names(*args) -> list[str]:
    """The runs in the JSON, by the names of their directories."""
    output = summarize(*args, '--json')
    data = json.loads(output[output.index('{') :])
    return [Path(row['directory']).name for table in data['tables'] for row in table['rows']]


class TestInputs:
    def test_paths(self, runs):
        assert names('processed') == names(runs) == ['run10', 'run1', 'run2']
        assert names('processed/run2', 'processed/run1') == ['run1', 'run2']
        assert names('processed', '--by-time', '--job', 'fitjob') == ['run2', 'run1']

    def test_lists(self, runs, write_list):
        write_list('xtl.a_process_20260101-000000_runs.csv', runs / 'run1')
        write_list('xtl.a_other_20260102-000000_runs.csv', runs / 'run2')
        newest = write_list('xtl.b_20260103-000000_runs.csv', runs / 'run10')
        assert names('xtl.a') == ['run2']
        assert names('xtl.a', 'process') == ['run1']
        assert names('--latest') == ['run10']
        assert f'List of runs: {newest}' in summarize('--latest')
        assert names(newest) == ['run10']

    def test_directory_with_the_name_of_the_command(self, runs, write_list):
        write_list('xtl.a_processed_20260101-000000_runs.csv', runs / 'run1')
        assert names('xtl.a', 'processed') == ['run1']

    def test_missing_runs(self, runs, write_list, tmp_path):
        write_list('xtl.a_20260101-000000_runs.csv', runs / 'run1', tmp_path / 'gone')
        output = summarize('xtl.a')
        assert f'Warning: {tmp_path / "gone"}: The directory does not exist' in output
        assert 'run1' in output

    def test_nothing_found(self, runs, write_list, tmp_path):
        write_list('xtl.a_20260101-000000_runs.csv', tmp_path / 'gone')
        (tmp_path / 'empty').mkdir()
        assert 'No recorded runs found' in summarize('xtl.a', exit_code=3)
        assert 'No recorded runs found' in summarize(tmp_path / 'empty', exit_code=3)
        assert 'No such file or directory: missing' in summarize(runs, 'missing', exit_code=3)
        assert 'Neither a path, nor a command that recorded runs: xtl.b' in summarize('xtl.b', exit_code=2)

    def test_no_lists(self):
        assert 'No command has recorded any runs yet' in summarize('--latest', exit_code=2)

    @pytest.mark.parametrize('args', [['--latest', 'a'], ['--csv'], ['a', '--csv', '--json'], ['a', '-o', 'a.xlsx']])
    def test_usage(self, args):
        summarize(*args, exit_code=2)

    def test_broken_list(self, tmp_path):
        (tmp_path / 'a.csv').write_text('a\n1\n', encoding='utf-8')
        assert 'no column job_dir' in summarize(tmp_path / 'a.csv', exit_code=3)


class TestPrinted:
    def test_tables(self, runs):
        first, empty, *others = summarize('processed').splitlines()
        assert (first, empty) == (f'Runs in {runs}', '')
        lines = [line.split() for line in others]
        assert lines[0] == ['CopyJob']
        assert lines[1] == ['Run', 'Status', 'Started', 'Duration', 'size']
        assert lines[2][:2] == ['run10', 'completed']
        assert lines[2][-5:] == ['1', 'min', '30', 's', '5']
        assert ['FitJob'] in lines
        # Errors are below, without their other lines
        assert lines[-1] == ['run2:', 'No', '[data]']

    def test_one_type_of_job(self, runs):
        output = summarize('processed/run1')
        assert 'FitJob' not in output
        assert '1.23457' in output

    def test_csv(self, runs):
        output = summarize('processed', '--job', 'FitJob', '--csv')
        rows = list(csv.DictReader(io.StringIO(output)))
        assert [(row['status'], row['chi2']) for row in rows] == [('completed', '1.23456789'), ('failed', '')]
        assert rows[1]['message'] == 'No [data]\nin it'

    def test_csv_of_several_jobs(self, runs):
        output = summarize('processed', '--csv', exit_code=2)
        assert 'Pick one with --job: CopyJob, FitJob' in output

    def test_no_such_table(self, runs):
        output = summarize('processed', '--job', 'Other', exit_code=2)
        assert '- CopyJob: runs\n- FitJob: runs' in output
        summarize('processed', '--table', 'sweeps', exit_code=2)


class TestHide:
    def test_choices(self):
        """The command has its own list, as the other one takes long to import."""
        assert [*HIDEABLE, 'all'] == list(Hideable)

    def test_everywhere(self, runs):
        """The terminal and all files have the same."""
        output = summarize(
            'processed', '--job', 'FitJob', '--hide', 'ALL', '-o', 'a.csv', '-o', 'a.json', '-o', 'a.html'
        )
        assert 'Runs in' not in output and 'run1' in output
        for name in ('a.csv', 'a.json', 'a.html'):
            text = Path(name).read_text(encoding='utf-8')
            assert 'run1' in text and 'processed' not in text
        assert 'host' not in Path('a.csv').read_text(encoding='utf-8').splitlines()[0]

    def test_some(self, runs):
        def hidden(*args) -> list[str]:
            output = summarize('processed', '--json', *args)
            return json.loads(output[output.index('{') :])['hidden']

        assert hidden() == []
        assert hidden('--hide', 'host', '--hide', 'user') == ['host', 'user']
        assert hidden('--hide', 'User, host', '--hide', 'command') == ['command', 'host', 'user']
        assert hidden('--hide', 'user,all') == sorted(HIDEABLE)

    @pytest.mark.parametrize('value, unknown', [('user,time', 'time'), ('', '(empty)'), ('user,', '(empty)')])
    def test_unknown(self, runs, value, unknown):
        """Nothing is written then, as it would have too much in it."""
        output = summarize('processed', '-o', 'a.json', '--hide', value, exit_code=2)
        assert unknown in output and not Path('a.json').exists()

    def test_warnings(self, runs, tmp_path, write_list):
        """They are only for the user, who has to find the run."""
        write_list('xtl.a_20260101-000000_runs.csv', runs / 'run1', tmp_path / 'gone')
        assert f'Warning: {tmp_path / "gone"}: ' in summarize('xtl.a', '--hide', 'all')


class TestFiles:
    def test_formats(self, runs):
        output = summarize('processed', '--job', 'FitJob', '-o', 'out/a.csv', '-o', 'a.json')
        assert f'Saved {Path("out/a.csv")}' in output and 'Saved a.json' in output
        assert 'Status' in output
        assert Path('out/a.csv').read_text(encoding='utf-8').startswith('directory,status,')
        data = json.loads(Path('a.json').read_text(encoding='utf-8'))
        assert [table['job'] for table in data['tables']] == ['FitJob']

    def test_existing_file(self, runs):
        Path('a.json').write_text('old', encoding='utf-8')
        output = summarize('processed', '-o', 'a.json', '-o', 'b.json', exit_code=4)
        assert 'These files already exist: a.json. Use --force' in output
        # Nothing else is written then
        assert Path('a.json').read_text(encoding='utf-8') == 'old' and not Path('b.json').exists()
        summarize('processed', '-o', 'a.json', '--force')
        assert Path('a.json').read_text(encoding='utf-8') != 'old'

    def test_cannot_be_written(self, runs):
        Path('file').touch()
        assert 'Could not write the file' in summarize('processed', '-o', 'file/a.json', exit_code=4)
