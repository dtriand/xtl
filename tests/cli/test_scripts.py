from importlib.util import find_spec
import os
from pathlib import Path
import re
import subprocess
import sys

from click import unstyle
import pytest
import tomlkit
import typer

from tests.cli.helpers import find_mistake, invoke
from xtl.cli import entry_points
from xtl.cli.utilities import scripts
from xtl.cli.utilities.examples import Example, examples, get_examples
from xtl.cli.utilities.scripts import Script, find_command, walk_commands
from xtl.shared.dependencies import requires_extra
from xtl.shared.links import LINKS
from xtl.tui.console import ConsoleIO


SCRIPTS = {name: script for name, script in vars(entry_points).items() if isinstance(script, Script)}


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
        assert entry_points.h5peek() == 1
        output = capsys.readouterr()
        assert output.out == ''
        assert output.err == 'h5peek needs h5py, which is not installed.\nInstall it with: pip install "xtl[all]"\n'

    def test_missing_while_running(self, make_script, monkeypatch, capsys):
        def command():
            import pandas  # noqa: F401

        monkeypatch.setitem(sys.modules, 'pandas', None)
        assert make_script(command)() == 1
        assert capsys.readouterr().err.startswith('tool needs pandas, ')

    def test_names_the_extra_of_the_command(self, make_script, monkeypatch, capsys):
        # `extra` would install pandas, but not everything else that the command needs
        def command():
            with requires_extra('extra'):
                import pandas  # noqa: F401

        monkeypatch.setitem(sys.modules, 'pandas', None)
        assert make_script(command, extra='all')() == 1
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
        assert make_script(says_so, extra=None)() == 1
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
        assert script() == 1
        assert 'tool needs pandas, ' in logs()[0]
        assert logs()[0].endswith('exit code 1\n')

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
        assert process.wait(timeout=120) == 1
        assert errors == ''
        logs = list(tmp_path.glob('xtl.config/*.log'))
        if '--help' in args:
            assert logs == []
            return
        text = logs[0].read_text(encoding='utf-8')
        assert '\n# Stopped:     the program that read the output has closed the pipe\n# Finished: ' in text
        assert text.endswith('exit code 1\n')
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

    def test_not_for_the_help(self, make_script, monkeypatch, logs):
        script = make_script(lambda: None)
        sys.argv += ['--help']
        with pytest.raises(SystemExit):
            script()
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

    @pytest.mark.parametrize('name', ['saxs', 'diffraction'])
    def test_same_command_as_the_console(self, name):
        script = SCRIPTS[name]
        for words, _ in walk_commands(load(script), script.name):
            assert find_command(load(script), script.name, [*words[1:], 'a.dat']) == words[1:]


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


def load(script: Script):
    """The app of a script, or skip the test if this installation doesn't have what it needs."""
    try:
        return script.load()
    except ModuleNotFoundError as e:
        if e.name not in scripts._optional_packages():
            raise
        pytest.skip(f'{e.name} is not installed')


@pytest.mark.parametrize('name', SCRIPTS)
def test_target_exists(name):
    assert callable(load(SCRIPTS[name]))


@pytest.fixture
def entry_points_in_file() -> dict[str, str]:
    """Those in ``pyproject.toml``, since the installed ones may be older."""
    pyproject = tomlkit.parse((Path(__file__).parents[2] / 'pyproject.toml').read_text(encoding='utf-8'))
    return dict(pyproject['project']['scripts'])


def test_names_of_entry_points(entry_points_in_file):
    # On Windows, pip takes the last part for a file extension if it starts with `py`, and leaves it out
    assert [name for name in entry_points_in_file if Path(name).suffix.startswith('.py')] == []


def test_entry_points_are_scripts(entry_points_in_file):
    entry_points = entry_points_in_file
    # The old command, which only forwards to `pdbapi`
    assert entry_points.pop('xtl') == 'xtl.cli.cli:cli_main'
    # All its arguments are for Python
    assert entry_points.pop('xtl-python') == 'xtl.cli.python:run_python'
    assert entry_points == {script.name: f'xtl.cli.entry_points:{name}' for name, script in SCRIPTS.items()}


@pytest.mark.parametrize('name', sorted(SCRIPTS.keys() - {'pdbapi'}))
def test_help_pages(name):
    """Every help page of a program names its caller, and ends with the epilog."""
    script = SCRIPTS[name]
    app = load(script)
    callers = [words for words, _ in walk_commands(app, script.name)]
    # Also those of the program and its groups
    pages = sorted({words[:i] for words in callers for i in range(1, len(words) + 1)})
    for words in pages:
        run = invoke(app, *words[1:], '--help')
        assert run.exit_code == 0, run.output
        if callers != [(script.name,)]:
            assert f'Usage: {" ".join(words)} ' in run.output
        assert run.output.rstrip().endswith('</> with <3 by dtriand'), words
    # Names of links that don't exist stay in their braces, with a colon or not
    for words, command in walk_commands(app, script.name):
        assert re.findall(r'\{[\w:.-]+\}', command.help or '') == [], words


PACKAGES = {
    name: module
    for name, script in SCRIPTS.items()
    if find_spec(module := script.target.rpartition('.')[0]).submodule_search_locations
}
"""The programs that are packages, not single files"""


@pytest.mark.parametrize('name', PACKAGES)
def test_run_as_a_module(name):
    """``python -m`` runs the same as the program, not only its app."""
    load(SCRIPTS[name])
    env = os.environ | {'PYTHONUTF8': '1'}
    run = subprocess.run(
        [sys.executable, '-m', PACKAGES[name], '--help'],
        capture_output=True,
        text=True,
        encoding='utf-8',
        env=env,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert f'Usage: {SCRIPTS[name].name} ' in unstyle(run.stdout)


@pytest.mark.parametrize('name', PACKAGES)
def test_without_arguments(name):
    """The programs and their groups print their help."""
    script = SCRIPTS[name]
    app = load(script)
    groups = {words[:i] for words, _ in walk_commands(app, script.name) for i in range(1, len(words))}
    for words in sorted(groups):
        run = invoke(app, *words[1:])
        assert run.exit_code == 2
        assert f'Usage: {" ".join(words)} ' in run.output
        assert 'Missing command' not in run.output
        assert '--install-completion' not in run.output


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


@pytest.mark.parametrize('name', sorted(SCRIPTS.keys() - {'pdbapi'}))
def test_examples(name, tmp_path, monkeypatch):
    """The commands accept the arguments and flags of their examples."""
    monkeypatch.chdir(tmp_path)
    app = load(SCRIPTS[name])
    mistakes = []
    for words, command in walk_commands(app, SCRIPTS[name].name):
        found = get_examples(command.callback)
        for args, _ in [line for example in found.items for line in example.lines] if found else []:
            if mistake := find_mistake(app, words, args):
                mistakes.append(f'{" ".join(words)} {args}: {mistake}')
    assert mistakes == []


def test_own_epilog_is_kept(monkeypatch):
    app = typer.Typer(epilog='mine')
    app.command(epilog='also mine')(lambda: None)
    monkeypatch.setattr(scripts, 'import_object', lambda path: app)
    Script('tool', 'package.app').load()
    assert (app.info.epilog, app.registered_commands[0].epilog) == ('mine', 'also mine')
