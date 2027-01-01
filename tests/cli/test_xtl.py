"""
Tests for the ``xtl`` command.
"""

from importlib.metadata import distribution
import re
import subprocess
import sys

import pytest

from tests.cli.helpers import invoke
from xtl import __version__
from xtl.cli import entry_points
from xtl.cli.utilities.scripts import Script
from xtl.shared.cli import CLIGroup


@pytest.fixture
def app():
    return entry_points.xtl.load()


@pytest.mark.parametrize('args, exit_code', [([], 2), (['-h'], 0), (['--help'], 0)])
def test_lists_all_programs(app, args, exit_code):
    run = invoke(app, *args)
    assert run.exit_code == exit_code
    assert f'(v{__version__})' in run.output
    assert re.findall(r'^[╭┌]─ (.+?) ─', run.output, re.MULTILINE) == [CLIGroup.HELP, 'Programs']

    listed = dict(re.findall(r'^[│|] ([\w.-]+) {2,}(.+?) +[│|]$', run.output.partition(' Programs ')[2], re.MULTILINE))
    scripts = [script for script in vars(entry_points).values() if isinstance(script, Script)]
    summaries = {script.name: script.summary for script in scripts if script.name != 'xtl'}
    assert listed.pop('xtl-python')
    assert listed == summaries


def test_installed_programs_are_listed(app):
    names = {script.name for script in distribution('xtl').entry_points if script.group == 'console_scripts'}
    output = invoke(app, '--help').output
    assert [name for name in names if not re.search(rf'(?<![\w.]){re.escape(name)}(?![\w.-])', output)] == []


def test_version(app):
    assert invoke(app, '--version') == (0, f'XTL {__version__}\n')


@pytest.mark.parametrize('name', ['pdbapi', 'saxs', 'xtl.saxs'])
def test_programs_are_only_listed(app, name):
    # Also not after the help was shown
    invoke(app, '--help')
    run = invoke(app, name)
    assert run.exit_code == 2
    assert f"No such command '{name}'" in run.output


@pytest.mark.parametrize('args', [['--version'], ['--help'], ['nothing']])
def test_has_no_log(args, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('Opened a log')

    monkeypatch.setattr('xtl.cli.utilities.scripts.CommandLog', fail)
    monkeypatch.setattr(sys, 'argv', ['xtl', *args])
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)  # Typer replaces it
    with pytest.raises(SystemExit):
        entry_points.xtl()


def test_imports_no_program():
    code = (
        'import sys; from xtl.cli import entry_points as e; from xtl.cli.utilities.scripts import Script\n'
        'try:\n    e.xtl()\nexcept SystemExit:\n    pass\n'
        'scripts = [s for s in vars(e).values() if isinstance(s, Script) and s is not e.xtl]\n'
        'print("imported:", [s.name for s in scripts if s.target.rpartition(".")[0] in sys.modules])'
    )
    done = subprocess.run(
        [sys.executable, '-X', 'utf8', '-c', code, '--help'], capture_output=True, encoding='utf-8', timeout=120
    )
    assert done.stdout.splitlines()[-1] == 'imported: []', done.stderr
    assert 'xtl.saxs' in done.stdout
