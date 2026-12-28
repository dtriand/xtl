import io
import sys

import pytest
import typer

from xtl.tui.console import ConsoleIO


def test_print_plain():
    console = ConsoleIO(file=io.StringIO(), width=20)
    text = '[red]a[/] ' + 'long/' * 10
    console.print_plain(text, style='bold')
    assert console.file.getvalue() == f'{text}\n'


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
