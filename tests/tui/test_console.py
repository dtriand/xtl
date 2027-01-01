from datetime import datetime
import io
import json
import re
import sys

import pytest
from rich.errors import MarkupError
from rich.table import Table
from rich.theme import Theme
import typer

from xtl.cli.cliio import CliIO, Console
from xtl.shared.cli import Caller
from xtl.shared.cli.logging import CommandLog
from xtl.tui.console import ConsoleIO
from xtl_core.containers.tables import Table as XTLTable


@pytest.mark.parametrize(
    'text', ['[red]a[/] ' + 'long/' * 10, 'words ' * 20, ':x: and :red_heart:', '{"a": "[b]"}', 'a  \n\n  b\n', '']
)
def test_print_plain(text):
    console = ConsoleIO(file=io.StringIO(), width=20)
    console.print_plain(text, style='bold')
    assert console.file.getvalue() == f'{text}\n'


class TestPrintJSON:
    DATA = {'a': ['Å', 1.5, None], 'path': 'long/' * 20}

    @staticmethod
    def printed(*args, is_terminal: bool, **kwargs) -> str:
        console = ConsoleIO(
            file=io.StringIO(),
            width=40,
            highlight=False,
            force_terminal=is_terminal,
            color_system='standard' if is_terminal else None,
            legacy_windows=False,
        )
        console.print_json(*args, **kwargs)
        return console.file.getvalue()

    def test_terminal(self):
        text = self.printed(data=self.DATA, is_terminal=True)
        assert '\x1b[' in text
        assert re.sub(r'\x1b\[[\d;]*m', '', text) == json.dumps(self.DATA, indent=2, ensure_ascii=False) + '\n'

    def test_other_programs(self):
        line = json.dumps(self.DATA) + '\n'
        assert '\\u00c5' in line
        assert self.printed(data=self.DATA, is_terminal=False) == line
        assert self.printed(json.dumps(self.DATA, indent=4), is_terminal=False) == line

    def test_arguments(self):
        for is_terminal in (True, False):
            text = self.printed(data={'a': {1}}, default=list, indent=None, is_terminal=is_terminal)
            assert re.sub(r'\x1b\[[\d;]*m', '', text) == '{"a": [1]}\n'


class TestPrintTable:
    @staticmethod
    def printed(table, *, striped: bool = True, **kwargs) -> str:
        console = ConsoleIO(
            file=io.StringIO(), width=40, force_terminal=True, color_system='standard', striped_tables=striped
        )
        console.print_table(table, **kwargs)
        return console.file.getvalue()

    def test_text_and_arguments(self):
        table = XTLTable([['[units]'], ['b']], headers=['a'])
        text = self.printed(table, title='Results', box=None)
        assert all(part in text for part in ('Results', '[units]'))
        assert '\u2502' not in text
        assert '[units]' not in self.printed(table, markup=True)

    @pytest.mark.parametrize('kind', ['xtl', 'rich'])
    def test_stripes(self, kind):
        def table():
            if kind == 'xtl':
                return XTLTable([['a'], ['b']])
            rich_table = Table()
            rich_table.add_row('a')
            rich_table.add_row('b')
            return rich_table

        dim = '\x1b[2m'
        assert dim in self.printed(table())
        assert dim not in self.printed(table(), striped=False)

    def test_own_row_styles(self):
        text = self.printed(XTLTable([['a'], ['b']]), row_styles=['bold'])
        assert '\x1b[2m' not in text

    def test_arguments_for_a_rich_table(self):
        with pytest.raises(TypeError, match='title'):
            self.printed(Table(), title='Results')


class TestAsk:
    @pytest.fixture
    def ask(self, monkeypatch):
        """The answer, and what was printed."""

        def ask(typed: str, *args, **kwargs):
            monkeypatch.setattr(sys, 'stdin', io.StringIO(typed))
            console = ConsoleIO(file=io.StringIO(), width=80)
            return console.ask(*args, **kwargs), console.file.getvalue()

        return ask

    def test_answers(self, ask):
        assert ask('a b\n', 'Name [x]') == ('a b', 'Name [x]: ')
        answer, text = ask('\n', 'Distance [mm]', type=float, default=100.0)
        assert (answer, type(answer), text) == (100.0, float, 'Distance [mm] (100.0): ')
        assert ask('2.5\n', 'Distance', type=float, default=100.0)[0] == 2.5
        assert ask('\n', 'Name', default='')[0] == ''

    def test_types(self, ask):
        answer, _ = ask('\n', 'Distance', type=float, default=100)
        assert (answer, type(answer)) == (100.0, float)
        for wrong in ({'type': int, 'default': 1.5}, {'type': float, 'default': '1'}, {'default': 1}):
            with pytest.raises(TypeError, match='The default has to be of type'):
                ask('\n', 'Distance', **wrong)
        with pytest.raises(TypeError, match='Can only ask for str, int or float'):
            ask('y\n', 'Start?', type=bool)

    def test_end_of_input(self, ask, capsys):
        with pytest.raises(typer.Exit) as e:
            ask('', 'Name')
        assert e.value.exit_code == 2
        assert 'The input ended before there was an answer' in capsys.readouterr().err

    def test_asks_again(self, ask):
        answer, text = ask('a\n1.5\n3\n', 'Pixels', type=int)
        assert (answer, text.count('Pixels: ')) == (3, 3)
        # Nothing isn't an answer, unless there is a default
        answer, text = ask('\n\na\n', 'Name')
        assert (answer, text.count('Name: ')) == ('a', 3)
        assert ask('c\na\n', 'Name', choices=['a', 'b'])[0] == 'a'


class TestStderr:
    def test_all_methods(self, capsys):
        console = ConsoleIO()
        for action in (
            lambda **kwargs: console.print('[red]a[/]', **kwargs),
            lambda **kwargs: console.print_plain('[a]', **kwargs),
            lambda **kwargs: console.print_json(data={'a': 1}, **kwargs),
            lambda **kwargs: console.print_table(XTLTable([['a']]), box=None, **kwargs),
            lambda **kwargs: console.print_traceback(ValueError('a'), message='b', **kwargs),
        ):
            action()
            out, err = capsys.readouterr()
            assert (out != '', err) == (True, '')
            action(stderr=True)
            assert capsys.readouterr() == ('', out)

    @pytest.mark.parametrize('kwargs', [{'verbose': 1}, {'debug': True}])
    def test_tracebacks(self, capsys, kwargs):
        ConsoleIO(**kwargs).print_traceback(ValueError('a'), message='b', stderr=True)
        out, err = capsys.readouterr()
        assert out == ''
        assert 'ValueError: a' in err
        assert err.endswith('b\n')

    def test_same_format(self, capsys):
        # Also if the console itself prints to a file
        console = ConsoleIO(file=io.StringIO(), width=5, highlight=False)
        console.print('words words', stderr=True)
        assert capsys.readouterr() == ('', 'words\nwords\n')
        assert console.file.getvalue() == ''


class TestLoggedConsole:
    """What the log of the command gets."""

    @pytest.fixture
    def logged(self, monkeypatch, tmp_path):
        """What is in the log between its header and its footer, after printing."""
        monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path))
        started = datetime.now().astimezone()

        def _logged(action, **kwargs) -> str:
            console = ConsoleIO(file=io.StringIO(), width=40, **kwargs)
            with CommandLog(Caller('xtl.test'), [], started) as log:
                action(console)
            text = log.path.read_text(encoding='utf-8')
            return text.split('\n\n', maxsplit=1)[1].rsplit('\n# Finished', maxsplit=1)[0]

        return _logged

    def test_text(self, logged):
        assert logged(lambda c: c.print('[red]a[/] [b]b[/b] :red_heart:', style='bold')) == 'a b \u2764\n'
        # Not folded, wherever the lines end in the terminal
        text = 'words ' * 60
        assert logged(lambda c: c.print(text, justify='center')) == f'{text}\n'
        assert logged(lambda c: c.print_plain('[red]a[/] :red_heart:')) == '[red]a[/] :red_heart:\n'
        assert logged(lambda c: c.print('a', end='')) == 'a\n'
        assert logged(lambda c: (c.print('a'), c.print(), c.print('b'))) == 'a\n\nb\n'

    def test_terminal_makes_no_difference(self, logged):
        def print_all(console):
            table = Table('name', 'path')
            table.add_row('a', 'long/' * 20)
            console.print(table)
            console.rule('title', style='unknown.style' if console.is_terminal else 'none')

        text = logged(print_all, force_terminal=True)
        assert '\x1b' not in text
        assert 'long/' * 20 in text
        assert text == logged(print_all)

    def test_live_displays_are_left_out(self, logged):
        def show(console):
            with console.status('Waiting'):
                console.print('done')

        assert logged(show, force_terminal=True) == 'done\n'
        assert logged(show) == 'done\n'

    def test_theme_of_the_console(self, logged):
        def show(console):
            console.push_theme(Theme({'mine': 'red'}))
            console.print('a', style='mine')

        assert logged(show) == 'a\n'

    def test_answers(self, logged, monkeypatch):
        monkeypatch.setattr('builtins.input', lambda: 'y')
        assert logged(lambda c: c.confirm('Start?')) == 'Start? [y/n]: y\n'
        assert logged(lambda c: c.ask('Name [x]', default='a')) == 'Name [x] (a): y\n'
        monkeypatch.setattr('getpass.getpass', lambda *args, **kwargs: 'secret')
        assert logged(lambda c: c.input('Password: ', password=True)) == 'Password: (hidden)\n'

    def test_dont_log(self, logged):
        def show(console):
            with console.dont_log():
                console.print('a')
            console.print('b')
            assert console.file.getvalue() == 'a\nb\n'

        assert logged(show) == 'b\n'

    def test_stderr(self, logged, capsys):
        def show(console):
            console.print('a')
            console.print('b', stderr=True)
            with console.dont_log():
                console.print('c', stderr=True)
            console.print('d', stderr=True)

        assert logged(show) == 'a\nb\nd\n'
        assert capsys.readouterr().err == 'b\nc\nd\n'

    def test_stderr_during_a_live_display(self, logged, capsys):
        def show(console):
            with console.status('Waiting'):
                console.print('a', stderr=True)

        # Once in the log, also where the display catches it
        assert logged(show, force_terminal=True) == 'a\n'
        assert capsys.readouterr().err == ''
        assert logged(show) == 'a\n'
        assert capsys.readouterr().err == 'a\n'

    def test_logged_before_it_is_printed(self, logged):
        class Closed(io.StringIO):
            def write(self, text):
                raise OSError('closed')

        def show(console):
            console.file = Closed()
            with pytest.raises(OSError):
                console.print('a')

        assert logged(show) == 'a\n'

    def test_what_cannot_be_logged(self, logged):
        def show(console):
            with pytest.raises(MarkupError):
                console.print('a [/b]')
            console.print('c')

        text = logged(show)
        assert text.startswith('# Could not log what is printed here: ')
        assert text.endswith('\nc\n')

    def test_old_console(self, logged):
        def show(console):
            old = Console(file=io.StringIO(), width=40)
            old.print('[red]a[/]')
            old.print_table([['b']], headers=['c'])
            old.pprint({'d': 1})
            CliIO().echo('[e]')

        text = logged(show)
        assert text.startswith('a\n')
        assert text.endswith("{'d': 1}\n[e]\n")
        assert '\u2502 b \u2502' in text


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
    def answer(self, monkeypatch, capsys):
        def answer(text: str, terminal: bool = True, console_yes: bool = False, **kwargs) -> str:
            stdin = io.StringIO(text)
            stdin.isatty = lambda: terminal
            monkeypatch.setattr(sys, 'stdin', stdin)
            console = ConsoleIO(file=io.StringIO(), width=300, assume_yes=console_yes)
            try:
                console.confirm_or_exit('Start?', **kwargs)
            except typer.Exit as e:
                return f'exit {e.exit_code}: {capsys.readouterr().err}'
            return 'go on'

        return answer

    def test_answers(self, answer):
        assert answer('y\n') == 'go on'
        assert answer('n\n') == answer('\n') == 'exit 130: Aborted.\n'

    def test_not_interactive(self, answer):
        assert answer('y\n', terminal=False).startswith('exit 2: Not an interactive terminal: use --yes')
        assert answer('', terminal=False, assume_yes=True) == 'go on'

    def test_end_of_input(self, answer):
        # As with `< NUL` on Windows, which counts as a terminal
        assert answer('') == 'exit 2: \nError: The input ended before there was an answer\n'

    def test_yes_of_the_console(self, answer):
        assert answer('n\n', console_yes=True) == answer('', terminal=False, console_yes=True) == 'go on'
        # The call decides if it says so
        assert answer('n\n', console_yes=True, assume_yes=False).startswith('exit 130')
