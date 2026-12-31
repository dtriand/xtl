from pathlib import Path

import pytest
import typer

from tests.cli.helpers import find_mistake, invoke
from xtl.cli.utilities import scripts
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import CsvFile, Example, TextFile, examples, get_examples
from xtl.cli.utilities.scripts import Script


class TestExample:
    def test_comments(self):
        example = Example('a.dat -b 1', 'a.dat  # why # so', 'a#1.dat', '# nothing to type', '')
        assert example.lines == (
            ('a.dat -b 1', ''),
            ('a.dat', 'why # so'),
            ('a#1.dat', ''),
            ('', 'nothing to type'),
            ('', ''),
        )

    def test_nothing_given(self):
        with pytest.raises(ValueError, match='at least one command line'):
            Example(desc='Nothing')
        with pytest.raises(ValueError, match='at least one example'):
            examples(notes='Nothing')
        with pytest.raises(ValueError, match='at least one line'):
            TextFile('a.txt')

    def test_only_commands_are_command_lines(self):
        file = CsvFile('a.csv', '# x,y', '1,2')

        @examples(Example('a.csv'), file, Example('b.csv', 'c.csv'))
        def command(): ...

        found = get_examples(command)
        assert [args for args, _ in found.lines] == ['a.csv', 'b.csv', 'c.csv']
        assert found.files == [file]
        assert file.text == '# x,y\n1,2\n'

    def test_colors_of_a_csv_file(self):
        file = CsvFile('a.csv', '# x,y', '# more', '1,[2]', desc='A file')
        assert file.to_markup('tool').splitlines() == [
            '[i]A file[/i]',
            '[cyan]a.csv[/]',
            '  [bold]# x,y[/]',
            '  [dim]# more[/]',
            '  1[dim],[/][2]',
        ]


class TestHelp:
    @staticmethod
    def help_page(monkeypatch, app, *args) -> str:
        monkeypatch.setattr(scripts, 'import_object', lambda path: app)
        script = Script('tool', 'package.app')
        script.load()
        # Loading again doesn't add them again
        output = invoke(script.load(), *args, '--help').output
        return '\n'.join(line.strip() for line in output.splitlines())

    def test_layout(self, monkeypatch):
        app, group = typer.Typer(), typer.Typer(name='plot')
        app.add_typer(group)

        @group.command('2d')
        @examples(
            Example('data[a].dat'),
            Example('a.dat -v', 'b.dat  # with [b]', desc='More [b]text[/b]'),
            notes='Some notes.',
        )
        @attach_console()
        def command(file: Path, *, console):
            """
            Plot
            a file.

            Second paragraph.
            \f
            Not in the help.
            """

        page = self.help_page(monkeypatch, app, 'plot', '2d')
        assert (
            'Plot a file.\n\nSecond paragraph.\n\n'
            'EXAMPLES\n'
            '> tool plot 2d data[a].dat\n\n'
            'More text\n'
            '> tool plot 2d a.dat -v\n'
            '> tool plot 2d b.dat  # with [b]\n\n'
            'Some notes.\n'
        ) in page
        assert page.count('EXAMPLES') == 1
        assert 'Not in the help' not in page

    def test_layout_of_files_and_notes(self, monkeypatch):
        app = typer.Typer()

        @app.command()
        @examples(
            Example('a.csv', desc='Read a file', notes='Reads:   [b]a.csv[/b]\nWrites:  b.csv'),
            CsvFile('a.csv', '# x', '[red]1', desc='The file'),
        )
        def command(file: str): ...

        monkeypatch.setattr(scripts, 'import_object', lambda path: app)
        page = invoke(Script('tool', 'package.app').load(), '--help').output
        page = '\n'.join(line[1:].rstrip() for line in page.splitlines())
        assert (
            'EXAMPLES\n'
            'Read a file\n'
            '> tool a.csv\n'
            '  Reads:   a.csv\n'
            '  Writes:  b.csv\n\n'
            'The file\n'
            'a.csv\n'
            '  # x\n'
            '  [red]1\n'
        ) in page

    @pytest.mark.parametrize('desc', [None, 'Given to typer.'])
    def test_without_a_docstring(self, monkeypatch, desc):
        app = typer.Typer()

        @app.command(help=desc)
        @examples(Example(''), Example('--name a'))
        def command(name: str = 'b'): ...

        page = self.help_page(monkeypatch, app)
        assert 'EXAMPLES\n> tool\n\n> tool --name a\n' in page
        assert (desc or '') in page

    def test_order_of_decorators(self):
        app = typer.Typer()

        @attach_console()
        @examples(Example('inside'))
        def inside(*, console): ...

        @examples(Example('outside'))
        @app.command()
        def outside(): ...

        assert get_examples(inside).items == (Example('inside'),)
        assert get_examples(app.registered_commands[0].callback).items == (Example('outside'),)
        assert get_examples(lambda: None) is None


class TestFindMistake:
    """The helper that checks the examples must find their mistakes."""

    @pytest.fixture
    def app(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        app, group = typer.Typer(), typer.Typer(name='plot')
        app.add_typer(group)

        @group.command('2d')
        def command(
            files: list[Path] = typer.Argument(..., exists=True),
            output: Path = typer.Option('.', '--output', '-o', exists=True, file_okay=False),
            size: int = typer.Option(1, '--size', '-s', max=5),
        ):
            pytest.fail('The command must not run')

        return app

    @pytest.mark.parametrize('args', ['a.dat', 'a.dat "b c.dat" -s 5', 'in/a.dat -o out/plots'])
    def test_accepted(self, app, args):
        assert find_mistake(app, ('tool', 'plot', '2d'), args) is None

    @pytest.mark.parametrize(
        'args, message',
        [
            ('a.dat --sise 2', 'No such option: --sise'),
            ('a.dat -s', "Option '-s' requires an argument"),
            ('-s 2', 'Missing argument'),
            ('a.dat -s big', "Invalid value for '--size'"),
            ('a.dat -s 6', "Invalid value for '--size'"),
        ],
    )
    def test_mistakes(self, app, args, message):
        assert message in find_mistake(app, ('tool', 'plot', '2d'), args)

    @pytest.mark.parametrize('flag', ['-o ', '-o', '--output ', '--output='])
    def test_absolute_paths(self, app, tmp_path, flag):
        """They are created in the current directory, and nothing outside of it."""
        args = f'/xtl_test_in/a.dat {flag}/xtl_test_out/plots'
        assert find_mistake(app, ('tool', 'plot', '2d'), args) is None
        assert (tmp_path / 'xtl_test_in/a.dat').is_file() and (tmp_path / 'xtl_test_out/plots').is_dir()
        assert not Path('/xtl_test_in').exists() and not Path('/xtl_test_out').exists()
