import subprocess
import sys

import pytest
import typer

from xtl.cli import scripts
from xtl.cli.scripts import Script
from xtl.shared.dependencies import requires_extra


SCRIPTS = {name: script for name, script in vars(scripts).items() if isinstance(script, Script)}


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
    code = 'import sys, xtl.cli.scripts as s; print(sorted(s._optional_packages() & sys.modules.keys()))'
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
        assert scripts.h5peek() == 1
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


@pytest.mark.parametrize('name', SCRIPTS)
def test_target_exists(name):
    script = SCRIPTS[name]
    try:
        app = script.load()
    except ModuleNotFoundError as e:
        if e.name not in scripts._optional_packages():
            raise
        pytest.skip(f'{e.name} is not installed')
    assert callable(app)
