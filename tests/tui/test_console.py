from datetime import datetime
import io
import re
import sys

import pytest
import typer

from xtl.shared.cli import Caller
from xtl.tui.console import ConsoleIO


def test_print_plain():
    console = ConsoleIO(file=io.StringIO(), width=20)
    text = '[red]a[/] ' + 'long/' * 10
    console.print_plain(text, style='bold')
    assert console.file.getvalue() == f'{text}\n'


class TestStateFiles:
    @pytest.fixture
    def console(self, monkeypatch, tmp_path):
        monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path))
        return ConsoleIO(file=io.StringIO(), caller=Caller('xtl.test', ('plot', '2d')))

    def test_directory(self, console, tmp_path):
        assert console.state_dir == tmp_path / 'xtl.test'
        console.get_log_file()
        console.get_state_file('results.csv')
        assert list(tmp_path.iterdir()) == []

    def test_names(self, console):
        log = console.get_log_file()
        assert log.parent == console.state_dir
        assert re.fullmatch(r'xtl\.test_plot_2d_\d{8}-\d{6}\.log', log.name)
        # The files of a run have the same time
        console._started = datetime(2026, 1, 31, 15, 45)
        assert console.get_log_file().name == 'xtl.test_plot_2d_20260131-154500.log'
        results = console.get_state_file('results.csv')
        assert results == console.state_dir / 'xtl.test_plot_2d_20260131-154500_results.csv'

    @pytest.mark.parametrize('filename', ['', '.log', 'a b.csv', '../a.csv', 'a/b.csv', 'a\\b.csv', 'C:a.csv'])
    def test_bad_names(self, console, filename):
        with pytest.raises(ValueError, match='The name of a file may have letters'):
            console.get_state_file(filename)

    def test_without_a_caller(self):
        console = ConsoleIO()
        assert console.caller is None
        with pytest.raises(RuntimeError, match='has no caller'):
            console.state_dir
        with pytest.raises(RuntimeError, match='has no caller'):
            console.get_log_file()
        with pytest.raises(RuntimeError, match='has no caller'):
            console.get_state_file('results.csv')


class TestConfirmOrExit:
    @pytest.fixture
    def answer(self, monkeypatch):
        def answer(text: str, terminal: bool = True, console_yes: bool = False, **kwargs) -> str:
            stdin = io.StringIO(text)
            stdin.isatty = lambda: terminal
            monkeypatch.setattr(sys, 'stdin', stdin)
            console = ConsoleIO(file=io.StringIO(), width=300, assume_yes=console_yes)
            try:
                console.confirm_or_exit('Start?', **kwargs)
            except typer.Exit as e:
                return f'exit {e.exit_code}: {console.file.getvalue()}'
            except typer.Abort:
                return 'abort'
            return 'go on'

        return answer

    def test_answers(self, answer):
        assert answer('y\n') == 'go on'
        assert answer('n\n') == answer('\n') == 'abort'

    def test_not_interactive(self, answer):
        assert answer('y\n', terminal=False).startswith('exit 1: Not an interactive terminal: use --yes')
        assert answer('', terminal=False, assume_yes=True) == 'go on'

    def test_yes_of_the_console(self, answer):
        assert answer('n\n', console_yes=True) == answer('', terminal=False, console_yes=True) == 'go on'
        # The call decides if it says so
        assert answer('n\n', console_yes=True, assume_yes=False) == 'abort'
