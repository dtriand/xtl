import os
import re
import subprocess
import sys

import pytest
import typer

from tests.cli.helpers import to_plain
from xtl.cli import entry_points
from xtl.cli.utilities import scripts
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.scripts import Script, find_command, walk_commands
from xtl.shared.cli import ExitCode
from xtl.shared.dependencies import requires_extra
from xtl.shared.links import LINKS
from xtl.tui.console import ConsoleIO


@pytest.fixture
def make_script(monkeypatch):
    """A script that runs the given function as a Typer command."""

    def _make_script(command, extra='all') -> Script:
        app = typer.Typer()
        app.command()(command)
        monkeypatch.setattr(sys, 'argv', ['tool'])
        monkeypatch.setattr(sys, 'excepthook', sys.excepthook)  # Typer replaces it
        monkeypatch.setattr(scripts, 'import_object', lambda path: app)
        return Script('tool', 'package.app', extra=extra)

    return _make_script


def test_importing_loads_no_optional_packages():
    code = (
        'import sys, xtl.cli.entry_points, xtl.cli.utilities.scripts as s; '
        'print(sorted(s._optional_packages() & sys.modules.keys()))'
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == '[]', result.stderr


def test_optional_packages():
    packages = scripts._optional_packages()
    assert {'pandas', 'dateutil', 'matplotlib', 'mpl_toolkits', 'pyFAI', 'scipy'} <= packages
    assert not {'xtl', 'numpy', 'typer'} & packages


class TestScript:
    def test_runs_the_command(self, make_script, capsys):
        def command():
            print('done')

        with pytest.raises(SystemExit) as exc_info:
            make_script(command)()
        assert exc_info.value.code == 0
        assert capsys.readouterr().out == 'done\n'

    def test_missing_on_import(self, monkeypatch, capsys):
        # A `None` entry in `sys.modules` makes the import fail
        monkeypatch.setitem(sys.modules, 'h5py', None)
        monkeypatch.delitem(sys.modules, 'xtl.cli.cli_h5peek', raising=False)
        assert entry_points.h5peek() == ExitCode.REQUIREMENTS
        output = capsys.readouterr()
        assert output.out == ''
        assert output.err == 'h5peek needs h5py, which is not installed.\nInstall it with: pip install "xtl[all]"\n'

    def test_missing_while_running(self, make_script, monkeypatch, capsys):
        def command():
            import pandas  # noqa: F401

        monkeypatch.setitem(sys.modules, 'pandas', None)
        assert make_script(command)() == ExitCode.REQUIREMENTS
        assert capsys.readouterr().err.startswith('tool needs pandas, ')

    def test_names_the_extra_of_the_command(self, make_script, monkeypatch, capsys):
        # `extra` would install pandas, but not everything else that the command needs
        def command():
            with requires_extra('extra'):
                import pandas  # noqa: F401

        monkeypatch.setitem(sys.modules, 'pandas', None)
        assert make_script(command, extra='all')() == ExitCode.REQUIREMENTS
        assert 'pip install "xtl[all]"' in capsys.readouterr().err

    def test_other_missing_modules_are_raised(self, make_script):
        def command():
            import xtl_test_no_such_package  # noqa: F401

        with pytest.raises(ModuleNotFoundError, match='xtl_test_no_such_package'):
            make_script(command)()

    def test_program_without_an_extra(self, make_script, monkeypatch, capsys):
        # A missing package is a bug then, unless the code that needs it says which extra has it
        def needs_pandas():
            import pandas  # noqa: F401

        def says_so():
            with requires_extra('extra'):
                import pandas  # noqa: F401

        monkeypatch.setitem(sys.modules, 'pandas', None)
        with pytest.raises(ModuleNotFoundError, match='pandas'):
            make_script(needs_pandas, extra=None)()
        assert make_script(says_so, extra=None)() == ExitCode.REQUIREMENTS
        assert 'pip install "xtl[extra]"' in capsys.readouterr().err

    def test_name_does_not_follow_the_file(self, make_script, monkeypatch, capsys):
        def command(ctx: typer.Context):
            print(ctx.info_name)

        script = make_script(command)
        monkeypatch.setattr(sys, 'argv', ['/somewhere/renamed'])
        with pytest.raises(SystemExit):
            script()
        assert capsys.readouterr().out == 'tool\n'


class TestLogs:
    @pytest.fixture
    def logs(self, tmp_path, monkeypatch):
        """The texts of the logs that were written."""
        monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path / 'state'))
        return lambda: [path.read_text(encoding='utf-8') for path in sorted(tmp_path.glob('state/tool/*.log'))]

    def test_command(self, make_script, logs):
        def command(name: str = 'a'):
            raise typer.Exit(3)

        script = make_script(command)
        sys.argv += ['--name', 'b c']
        with pytest.raises(SystemExit):
            script()
        (text,) = logs()
        assert re.match(r'# tool --name ["\']b c["\']\n', text)
        assert text.endswith('exit code 3\n')

    def test_mistyped_flag(self, make_script, logs):
        script = make_script(lambda: None)
        sys.argv += ['--nmae']
        with pytest.raises(SystemExit):
            script()
        assert logs()[0].endswith('exit code 2\n')

    def test_error(self, make_script, logs):
        def command():
            raise ValueError('broken')

        with pytest.raises(ValueError, match='broken'):
            make_script(command)()
        assert 'ValueError: broken\n\n# Finished' in logs()[0]

    def test_failed_import(self, make_script, monkeypatch, logs):
        def fail(path):
            raise ModuleNotFoundError("No module named 'pandas'", name='pandas')

        script = make_script(lambda: None)
        monkeypatch.setattr(scripts, 'import_object', fail)
        assert script() == ExitCode.REQUIREMENTS
        assert 'tool needs pandas, ' in logs()[0]
        assert logs()[0].endswith('exit code 5\n')

    def test_output(self, make_script, logs):
        def command():
            ConsoleIO().print('[b]done[/b]')

        with pytest.raises(SystemExit):
            make_script(command)()
        assert '\n\ndone\n\n# Finished' in logs()[0]

    @pytest.mark.parametrize('args', [['where'], ['where', '--json'], ['show'], ['where', '--help']])
    def test_closed_pipe(self, tmp_path, args):
        # As with `| head`, but nothing is read at all
        code = (
            'import sys, platformdirs; state = sys.argv.pop(1); platformdirs.user_state_dir = lambda *a, **k: state; '
            'from xtl.cli.entry_points import config; sys.exit(config())'
        )
        process = subprocess.Popen(
            [sys.executable, '-c', code, str(tmp_path), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        process.stdout.close()
        errors = process.stderr.read().decode()
        process.stderr.close()
        assert process.wait(timeout=120) == ExitCode.STOPPED
        assert errors == ''
        logs = list(tmp_path.glob('xtl.config/*.log'))
        if '--help' in args:
            assert logs == []
            return
        text = logs[0].read_text(encoding='utf-8')
        assert '\n# Stopped:     the program that read the output has closed the pipe\n# Finished: ' in text
        assert text.endswith('exit code 130\n')
        assert 'Traceback' not in text
        # What couldn't be printed
        assert {'where': 'global', 'show': '[units]'}[args[0]] in text

    @pytest.mark.parametrize('error', [OSError(22, 'Invalid argument'), OSError(2, 'No such file', 'a.dat')])
    def test_other_errors_are_not_a_closed_pipe(self, make_script, logs, error):
        def command():
            raise error

        with pytest.raises(OSError):
            make_script(command)()
        assert '# Stopped:' not in logs()[0]

    @pytest.mark.parametrize('option', ['-h', '--help'])
    def test_not_for_the_help(self, make_script, logs, capsys, option):
        # The program is a single command here
        script = make_script(lambda: None)
        sys.argv += [option]
        with pytest.raises(SystemExit) as e:
            script()
        assert e.value.code == 0
        assert 'Usage: tool' in to_plain(capsys.readouterr().out)
        assert logs() == []

    @pytest.mark.parametrize(
        'args, expected',
        [
            ('top a b', ('top',)),
            ('top plot 2d', ('top',)),
            ('plot 2d a.dat', ('plot', '2d')),
            ('plot 2d', ('plot', '2d')),
            ('plot 3d a.dat', ('plot',)),
            ('polt 2d', ()),
            ('--falg top', ()),
            ('top -- --help', ('top',)),
            ('', None),
            ('plot', None),
            ('top --help', None),
            ('top -h', None),
            ('top -- -h', ('top',)),
        ],
    )
    def test_find_command(self, args, expected):
        app, plot = typer.Typer(), typer.Typer(name='plot')
        app.command('top')(lambda: None)
        plot.command('2d')(lambda: None)
        app.add_typer(plot)
        assert find_command(app, 'tool', args.split()) == expected

    def test_find_command_of_other_apps(self, monkeypatch):
        app = typer.Typer()
        app.command('only')(lambda: None)
        assert find_command(app, 'tool', ['a']) == find_command(app, 'tool', []) == ()
        # Not typer's, or it couldn't be imported
        assert find_command(print, 'tool', ['a']) == find_command(None, 'tool', ['a']) == ()
        # The shell asks for completions
        monkeypatch.setenv('_TOOL_COMPLETE', 'complete_bash')
        assert find_command(app, 'tool', ['a']) is None


class TestWalkCommands:
    @staticmethod
    def add_command(app, name=None):
        @app.command(name)
        def some_command(): ...

    def words(self, app):
        return [' '.join(words) for words, _ in walk_commands(app, 'tool')]

    def test_groups(self):
        unnamed, named, renamed, app = typer.Typer(), typer.Typer(name='plot'), typer.Typer(name='old'), typer.Typer()
        self.add_command(app, 'top')
        self.add_command(unnamed)
        self.add_command(named, '2d')
        self.add_command(named, '3d')
        self.add_command(renamed, 'x')
        named.add_typer(renamed, name='new')
        app.add_typer(unnamed)
        app.add_typer(named)
        assert self.words(app) == ['tool top', 'tool some-command', 'tool plot 2d', 'tool plot 3d', 'tool plot new x']

    def test_single_command(self):
        # Typer makes it the program itself, unless there is a group
        app = typer.Typer()
        self.add_command(app, 'only')
        assert self.words(app) == ['tool']
        app = typer.Typer()
        sub = typer.Typer()
        self.add_command(sub, 'only')
        app.add_typer(sub)
        assert self.words(app) == ['tool only']


def test_links_in_the_help(monkeypatch):
    app = typer.Typer()

    @app.command()
    @examples(Example('a.dat'), notes='See {slurm}.')
    def command():
        """Run {atsas:datcmp}, not {atsas:datcpm}."""

    monkeypatch.setattr(scripts, 'import_object', lambda path: app)
    script = Script('tool', 'package.app')
    script.load()
    text = script.load().registered_commands[0].help
    assert text.startswith(f'Run [magenta]{LINKS["atsas:datcmp"].to_rich()}[/], not {{atsas:datcpm}}.')
    assert text.endswith(f'See [magenta]{LINKS["slurm"].to_rich()}[/].')
    assert text.count('EXAMPLES') == 1


def test_own_epilog_is_kept(monkeypatch):
    app = typer.Typer(epilog='mine')
    app.command(epilog='also mine')(lambda: None)
    monkeypatch.setattr(scripts, 'import_object', lambda path: app)
    Script('tool', 'package.app').load()
    assert (app.info.epilog, app.registered_commands[0].epilog) == ('mine', 'also mine')


def test_own_settings_are_kept(monkeypatch):
    app = typer.Typer(context_settings={'max_content_width': 60})
    app.command(context_settings={'ignore_unknown_options': True})(lambda: None)
    monkeypatch.setattr(scripts, 'import_object', lambda path: app)
    for _ in range(2):  # the same if the program is loaded again
        Script('tool', 'package.app').load()
        names = {'help_option_names': ['--help', '-h']}
        assert app.info.context_settings == {'max_content_width': 60, **names}
        assert app.registered_commands[0].context_settings == {'ignore_unknown_options': True, **names}


@pytest.mark.parametrize('args', [['--help'], ['spacing', '--help'], []])
@pytest.mark.parametrize('encoding', ['cp1252', 'ascii'])
def test_characters_that_the_output_does_not_have(args, encoding):
    code = 'import sys; from xtl.cli.entry_points import math; sys.exit(math())'
    env = {**os.environ, 'PYTHONIOENCODING': encoding, 'COLUMNS': '120'}
    done = subprocess.run([sys.executable, '-c', code, *args], env=env, capture_output=True)
    assert b'UnicodeEncodeError' not in done.stderr
    assert '2theta' in (done.stdout + done.stderr).decode(encoding)
