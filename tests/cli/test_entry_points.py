"""
Tests that hold for all programs.
"""

from importlib.util import find_spec
import os
from pathlib import Path
import re
import subprocess
import sys

from click import unstyle
import pytest
import tomlkit
import typer.main

from tests.cli.helpers import find_mistake, invoke
from xtl.cli import entry_points
from xtl.cli.utilities import scripts
from xtl.cli.utilities.examples import get_examples
from xtl.cli.utilities.help import HELP_TEXT
from xtl.cli.utilities.scripts import Script, find_command, walk_commands
from xtl.shared.cli import CLIGroup


SCRIPTS = {name: script for name, script in vars(entry_points).items() if isinstance(script, Script)}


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


@pytest.mark.parametrize('name', sorted(SCRIPTS.keys() - {'xtl'}))
def test_summaries(name):
    """The help of ``xtl`` describes each program as its own help does."""
    script = SCRIPTS[name]
    app = load(script)
    text = typer.main.get_command(app).help if scripts._is_typer(app) else app.help
    # Without what comes after the first line, e.g. the examples
    assert script.summary and script.summary == text.strip('\b\n ').splitlines()[0].rstrip('.')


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


@pytest.mark.parametrize('name', sorted(SCRIPTS.keys() - {'pdbapi'}))
def test_short_option_for_help(name):
    """``-h`` is the same as ``--help`` everywhere, so no command has another option with that name."""
    script = SCRIPTS[name]
    app = load(script)
    callers = [words for words, _ in walk_commands(app, script.name)]
    for words in sorted({words[:i] for words in callers for i in range(1, len(words) + 1)}):
        short, long = invoke(app, *words[1:], '-h'), invoke(app, *words[1:], '--help')
        assert short.exit_code == 0, short.output
        assert 'Usage:' in short.output and short.output == long.output
        assert f"{' '.join(words)} --help' for help" in invoke(app, *words[1:], '--no-such-option').output
        # Only a command that runs has a log
        assert find_command(app, script.name, [*words[1:], '-h']) is None


@pytest.mark.parametrize('name', sorted(SCRIPTS.keys() - {'pdbapi'}))
def test_texts_of_options_have_no_dot(name):
    """Also those that typer adds."""

    def walk(command, words):
        context = command.context_class(command, info_name=words[-1], **command.context_settings)
        for option in command.get_params(context):
            # NB: Click gives the names of the option for the help in any order
            yield ' '.join([*words, max(option.opts, key=len)]), getattr(option, 'help', None) or ''
        for word, other in getattr(command, 'commands', {}).items():
            yield from walk(other, [*words, word])

    script = SCRIPTS[name]
    texts = dict(walk(typer.main.get_command(load(script)), [script.name]))
    assert texts[f'{script.name} --help'] == HELP_TEXT
    assert [option for option, text in texts.items() if text.endswith('.')] == []


@pytest.mark.parametrize('name', sorted(SCRIPTS.keys() - {'pdbapi'}))
def test_last_groups_of_options(name):
    """The flags for debugging and ``--help`` are at the end, where they are easy to find."""
    script = SCRIPTS[name]
    app = load(script)
    for words, _ in walk_commands(app, script.name):
        titles = re.findall(r'^[╭┌]─ (.+?) ─', invoke(app, *words[1:], '--help').output, re.MULTILINE)
        assert titles[-1] == CLIGroup.HELP, words
        assert CLIGroup.DEBUGGING not in titles[:-2], words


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


@pytest.mark.parametrize('name', ['saxs', 'diffraction'])
def test_same_command_as_the_console(name):
    script = SCRIPTS[name]
    for words, _ in walk_commands(load(script), script.name):
        assert find_command(load(script), script.name, [*words[1:], 'a.dat']) == words[1:]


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
