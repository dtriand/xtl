import os
from pathlib import Path
import sys

import pytest

from xtl_core.system.process import get_command, get_current_directory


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


class TestCurrentDirectory:
    def test_directory(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        assert get_current_directory() == Path.cwd()

    def test_deleted(self, monkeypatch):
        def fail():
            raise FileNotFoundError

        monkeypatch.setattr(os, 'getcwd', fail)
        assert get_current_directory() is None
