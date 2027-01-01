from pathlib import Path

import pytest

from tests.tui.pools.helpers import console
from xtl.cli.jobs._helpers.inputs import InputError, find_run_lists, find_runs, read_run_list
from xtl.shared.cli import Caller


class TestFindRunLists:
    @pytest.fixture
    def names(self, write_list) -> list[str]:
        names = [
            'xtl.a_process_wf_20260103-000000_runs.csv',
            'xtl.a_process_20260102-000000_2_runs.csv',
            'xtl.a_process_20260102-000000_runs_2.csv',
            'xtl.a_process_20260102-000000_runs.csv',
            'xtl.b_plot_2d_20260101-000000_runs.csv',
        ]
        for name in reversed(names):
            write_list(name)
        # Other files
        write_list('xtl.a_process_20260104-000000_results.csv')
        write_list('xtl.a_process_20260104-000000.log')
        return names

    def test_newest_first(self, names):
        assert [path.name for path in find_run_lists()] == names

    def test_program(self, names):
        assert [path.name for path in find_run_lists('xtl.a')] == names[:4]
        assert find_run_lists('xtl') == []

    def test_command(self, names):
        assert [path.name for path in find_run_lists('xtl.a', 'process')] == names[1:4]
        assert [path.name for path in find_run_lists('xtl.b', 'plot', '2d')] == names[4:]
        assert find_run_lists('xtl.b', 'plot') == []

    def test_nothing(self):
        assert find_run_lists() == []

    def test_list_of_a_pool(self, tmp_path):
        """The names and contents are those that the live pools write."""
        c = console(caller=Caller('xtl.test', ('run', 'all')))
        c.run_list.add(tmp_path / 'a')
        c.run_list.add(tmp_path / 'b')
        (file,) = find_run_lists('xtl.test', 'run', 'all')
        assert file == c.run_list.path
        assert read_run_list(file) == [tmp_path / 'a', tmp_path / 'b']


class TestReadRunList:
    def test_other_columns(self, write_list, tmp_path):
        """As in the lists of older versions, with a line for each dataset of a run."""
        a, b = tmp_path / 'a', tmp_path / 'b'
        file = write_list('runs.csv', f'1,{b}', f'2,{b}', f'1,{a}', '3,', header='# id,job_dir')
        assert read_run_list(file) == [b, a]

    def test_from_excel(self, tmp_path):
        file = tmp_path / 'runs.csv'
        file.write_text(f'job_dir\r\n{tmp_path}\r\n', encoding='utf-8-sig', newline='')
        assert read_run_list(file) == [tmp_path]

    def test_no_runs(self, write_list):
        assert read_run_list(write_list('runs.csv')) == []

    @pytest.mark.parametrize('text', ['', 'a,b\n1,2\n'])
    def test_other_files(self, tmp_path, text):
        file = tmp_path / 'a.csv'
        file.write_text(text, encoding='utf-8')
        with pytest.raises(InputError, match='no column job_dir'):
            read_run_list(file)

    def test_broken(self, write_list, tmp_path):
        with pytest.raises(InputError, match='Could not read the list of runs'):
            read_run_list(write_list('runs.csv', 'a,b,c'))
        with pytest.raises(InputError, match='Could not read the list of runs'):
            read_run_list(tmp_path / 'missing.csv')


class TestFindRuns:
    def test_paths(self, runs, write_list, tmp_path):
        file = write_list('runs.csv', tmp_path / 'gone', runs / 'run2')
        found = find_runs([runs / 'run10' / 'xtl-run.json', file, runs])
        assert found == [runs / 'run10', tmp_path / 'gone', runs / 'run2', runs / 'run1']

    def test_relative(self, runs):
        assert find_runs([Path('processed/run1')]) == [runs / 'run1']

    def test_others(self, runs, tmp_path):
        with pytest.raises(InputError, match='No such file or directory: missing'):
            find_runs([runs, Path('missing')])
        (tmp_path / 'a.txt').touch()
        with pytest.raises(InputError, match='Neither a directory nor a list'):
            find_runs([tmp_path / 'a.txt'])
