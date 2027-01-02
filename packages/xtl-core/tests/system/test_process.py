import json
from pathlib import Path
import subprocess
import sys

import pytest

from xtl_core.system.process import get_command, get_current_directory, join_command


class TestCommand:
    @pytest.mark.parametrize(
        'argv, command',
        [
            (['/opt/bin/xtl.autoproc', 'process', 'my data.csv'], ['xtl.autoproc', 'process', 'my data.csv']),
            (['/opt/bin/xtl.autoproc.EXE', 'a.exe'], ['xtl.autoproc', 'a.exe']),
            (['scripts/run.py'], ['run.py']),
            (['/lib/xtl/cli/jobs/__main__.py', 'summarize'], ['jobs', 'summarize']),
            # Interactive, a piece of code, and a notebook
            ([''], None),
            (['-c', 'a'], None),
            (['/lib/ipykernel_launcher.py', '-f', 'kernel.json'], None),
            ([], None),
        ],
    )
    def test_command(self, monkeypatch, argv, command):
        monkeypatch.setattr(sys, 'argv', argv)
        assert get_command() == command

    def test_embedded(self, monkeypatch):
        monkeypatch.delattr(sys, 'argv')
        assert get_command() is None


class TestJoinCommand:
    @pytest.mark.parametrize(
        'is_windows, expected', [(True, 'run "my data.csv" D:\\a'), (False, "run 'my data.csv' 'D:\\a'")]
    )
    def test_quotes(self, monkeypatch, is_windows, expected):
        monkeypatch.setattr('xtl_core.system.process.OS_WINDOWS', is_windows)
        assert join_command(('run', 'my data.csv', 'D:\\a')) == expected

    @pytest.mark.parametrize(
        'word, expected',
        [
            ('--cell=78 90', "--cell='78 90'"),
            ('-c=a b', "-c='a b'"),
            ('--size=5', '--size=5'),
            ('--size=', '--size='),
            # Not flags
            ('a b=c', "'a b=c'"),
            ('--a b=c', "'--a b=c'"),
            ('-5=a b', "'-5=a b'"),
        ],
    )
    def test_value_of_a_flag(self, monkeypatch, word, expected):
        """The quotes are only around the value, as people type them."""
        for is_windows in (False, True):
            monkeypatch.setattr('xtl_core.system.process.OS_WINDOWS', is_windows)
            assert join_command([word]) == (expected.replace("'", '"') if is_windows else expected)

    def test_same_arguments_in_the_shell(self):
        words = ['my data.csv', '--cell=78 90', '--name=a "b" c', '--path=C:\\my data\\', '--size=', '']
        code = 'import json, sys; print(json.dumps(sys.argv[1:]))'
        command = join_command([sys.executable, '-c', code, *words])
        result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
        assert json.loads(result.stdout) == words


class TestCurrentDirectory:
    def test_directory(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        assert get_current_directory() == Path.cwd()

    def test_deleted(self, monkeypatch):
        def fail():
            raise FileNotFoundError

        monkeypatch.setattr(Path, 'cwd', fail)
        assert get_current_directory() is None
