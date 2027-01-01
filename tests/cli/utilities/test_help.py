import os
import re
import subprocess
import sys

import pytest
from rich.color import Color
import typer
from typer import rich_utils
from typer.core import TyperCommand, TyperGroup

from tests.cli.helpers import invoke, to_plain
from xtl import __version__
from xtl.cli.utilities.help import _OLD_NAMES, HELP_TEXT, _change_typer, _get_constants, set_up_help
from xtl.tui.styles import TERMINAL, XTL
from xtl.tui.terminal import Look

# Rich takes a pipe on Windows for an old console, with fewer colors
RUN = """
import sys
import rich.console
from rich._windows import WindowsConsoleFeatures
rich.console._windows_console_features = WindowsConsoleFeatures(vt=True, truecolor=True)
from xtl.cli import entry_points
sys.exit(getattr(entry_points, sys.argv.pop(1))())
"""


def test_own_classes_are_kept():
    class Group(TyperGroup):
        pass

    class Command(TyperCommand):
        pass

    app = typer.Typer(cls=Group)
    app.command('one', cls=Command)(lambda: None)
    app.command('two')(lambda: None)
    set_up_help(app)
    classes = [app.info.cls, *(command.cls for command in app.registered_commands)]
    assert [issubclass(cls, base) for cls, base in zip(classes, (Group, Command, TyperCommand))] == [True] * 3
    # The same if the program is loaded again
    set_up_help(app)
    assert classes == [app.info.cls, *(command.cls for command in app.registered_commands)]


def test_command_without_help():
    app = typer.Typer(add_completion=False)
    app.command('one', add_help_option=False)(lambda: None)
    app.command('two')(lambda: None)
    set_up_help(app)
    assert invoke(app, 'one').exit_code == 0
    assert invoke(app, 'one', '--help').exit_code == 2
    output = invoke(app, 'two', '--help').output
    assert HELP_TEXT in output and f'{HELP_TEXT}.' not in output


@pytest.fixture
def run(tmp_path):
    """Run a program in a terminal with a look, in a process of its own, since the look is for all of the process."""

    def _run(program, *args, env=None, **look):
        config = tmp_path / 'xtl.toml'
        config.write_text('\n'.join(['[cli.terminal]', *(f'{k} = "{v}"' for k, v in look.items())]), encoding='utf-8')
        ignored = ('GITHUB_ACTIONS', 'NO_COLOR', 'COLORFGBG', 'XTL_CLI_THEME')
        env = {
            **{name: value for name, value in os.environ.items() if name not in ignored},
            'XTL_CONFIG': str(config),
            'PYTHONIOENCODING': 'utf-8',
            'COLUMNS': '120',
            'FORCE_COLOR': '1',
            'TERM': 'xterm-256color',
            'COLORTERM': 'truecolor',
            **(env or {}),
        }
        done = subprocess.run([sys.executable, '-c', RUN, program, *args], env=env, capture_output=True, timeout=120)
        output = (done.stdout + done.stderr).decode(env['PYTHONIOENCODING']).replace('\r\n', '\n')
        return done.returncode, output

    return _run


def get_code(style: str) -> str:
    """What a terminal gets for a color of a style, without the attributes."""
    return ';'.join(Color.parse(style.split()[-1]).get_ansi_codes())


def names_terminal_colors(output: str) -> bool:
    """Whether some of the text has one of the terminal's own colors."""
    return any(
        re.search(r'(^|;)(3|9)[0-7]($|;)', re.sub(r'38;(2;\d+;\d+;\d+|5;\d+)', '', codes))
        for codes in re.findall(r'\x1b\[([\d;]*)m', output)
    )


def test_typer_has_all_that_is_changed(monkeypatch):
    """Typer's module isn't public, so a new version can have other names, which would just be left out."""
    names = {name if hasattr(rich_utils, name) else _OLD_NAMES.get(name, name) for name in _get_constants(TERMINAL)}
    names_only_used = {'Panel', 'highlighter', 'ERRORS_PANEL_TITLE', '_get_rich_console', '_get_help_text'}
    assert names | names_only_used <= vars(rich_utils).keys()

    # And no color of the terminal is left, except for the frames, which aren't there
    for name in ['Panel', *names]:
        monkeypatch.setattr(rich_utils, name, getattr(rich_utils, name))
    monkeypatch.setattr(rich_utils.highlighter, 'highlights', rich_utils.highlighter.highlights)
    _change_typer(XTL['dark'])
    colors = re.compile(r'\b(red|green|yellow|blue|magenta|cyan|dim)\b')
    left = {name for name, value in vars(rich_utils).items() if name.isupper() and colors.search(str(value))}
    assert left == {'STYLE_USAGE', 'STYLE_OPTIONS_PANEL_BORDER', 'STYLE_COMMANDS_PANEL_BORDER'}


@pytest.mark.parametrize('look', [{}, {'style': 'default', 'theme': 'light'}, {'style': 'other'}])
def test_default_look(run, look):
    code, output = run('config', '--help', **look)
    assert code == 0
    assert '╭─ Commands' in to_plain(output)
    assert 'Usage: xtl.config' in to_plain(output)
    assert '◆' not in output
    # Our names for styles are known
    assert '\x1b[1;33m</>' in output and '\x1b[31m<3' in output and '\x1b[3;35mdtriand' in output
    assert '38;2;' not in output


@pytest.mark.parametrize('theme', ['dark', 'light'])
def test_own_look(run, theme):
    styles = XTL[theme]
    code, output = run('config', '--help', style='xtl', theme=theme)
    assert code == 0
    assert not names_terminal_colors(output)
    assert f'{get_code(styles.secondary)}mUSAGE' in output
    assert f'{get_code(styles.primary)}mvalidate' in output
    assert f'{get_code(styles.secondary)}m</>' in output
    assert f'{get_code(styles.error)}m<3' in output
    assert f'{get_code(styles.primary)}mdtriand' in output
    plain = re.sub(' +\n', '\n', to_plain(output))
    assert f'◆ XTL  {__version__}\n' in plain
    assert '\n USAGE\n   xtl.config [OPTIONS]' in plain
    assert '\n COMMANDS\n   create ' in plain
    assert '╭' not in plain and 'Usage' not in plain


def test_commands_have_no_banner(run):
    code, output = run('config', 'show', '--help', style='xtl')
    assert code == 0
    assert ' OPTIONS\n' in re.sub(' +\n', '\n', to_plain(output))
    assert '◆' not in output


def test_version_is_only_in_the_banner(run):
    assert to_plain(run('xtl', '--help', style='xtl')[1]).count(__version__) == 1
    assert to_plain(run('xtl', '--help')[1]).count(__version__) == 1


def test_examples(run):
    styles = XTL['dark']
    code, output = run('saxs', 'subtract', '--help', style='xtl', theme='dark')
    assert code == 0
    assert not names_terminal_colors(output)
    assert f'{get_code(styles.secondary)}mEXAMPLES' in output
    example = next(line for line in output.splitlines() if '--background=' in to_plain(line))
    command, _, comment = example.partition('xtl.saxs')[2].partition('#')
    assert get_code(styles.primary) not in command
    assert command.endswith(f'{get_code(styles.muted)}m') and 'keep the quotes' in comment


def test_order(run):
    """The usage is between the description and the examples."""
    plain = re.sub(' +\n', '\n', to_plain(run('saxs', 'subtract', '--help', style='xtl')[1]))
    parts = ['\n Subtract a background', '\n\n USAGE\n', '\n\n EXAMPLES\n > xtl.saxs', '\n\n ARGUMENTS\n']
    assert [plain.count(part) for part in parts] == [1] * 4
    assert sorted(parts, key=plain.index) == parts


@pytest.mark.parametrize('help', [None, 'EXAMPLES'])
def test_only_examples_or_no_text(monkeypatch, help):
    app = typer.Typer(add_completion=False)
    app.command(help=help and '\b\n\nEXAMPLES\n> tool a\n> tool b')(lambda: None)
    set_up_help(app)
    monkeypatch.setattr('xtl.cli.utilities.help.get_look', lambda: Look(style='xtl'))
    for name in [*_get_constants(TERMINAL), *_OLD_NAMES.values(), 'Panel', '_get_rich_console']:
        if hasattr(rich_utils, name):
            monkeypatch.setattr(rich_utils, name, getattr(rich_utils, name))
    monkeypatch.setattr(rich_utils.highlighter, 'highlights', rich_utils.highlighter.highlights)
    output = re.sub(' +\n', '\n', invoke(app, '--help').output)
    examples = '\n\n EXAMPLES\n > tool a\n > tool b' if help else ''
    assert re.search(rf'◆ XTL .+\n\n USAGE\n .+{examples}\n\n HELP\n', output)


@pytest.mark.parametrize('args', [['show', '--no-such-option'], ['--no-such-option'], ['no-such-command']])
def test_usage_errors(run, args):
    code, output = run('config', *args, style='xtl', theme='dark')
    assert code == 2
    assert not names_terminal_colors(output)
    assert f'{get_code(XTL["dark"].error)}mERROR' in output
    plain = re.sub(' +\n', '\n', to_plain(output))
    assert plain.startswith('USAGE\n  xtl.config')
    assert '\n\nTry ' in plain and '\n\nERROR\n  No such' in plain
    assert '╭─ Error' in to_plain(run('config', *args)[1])


@pytest.mark.skipif(sys.platform == 'win32', reason='Rich never finds a terminal with 16 colors on Windows')
def test_terminal_with_16_colors(run):
    output = run('config', '--help', env={'TERM': 'xterm', 'COLORTERM': ''}, style='xtl')[1]
    assert ' COMMANDS' in to_plain(output) and '38;' not in output
    assert '\x1b[1;36mvalidate' in output


def test_other_encodings(run):
    code, output = run('config', '--help', env={'PYTHONIOENCODING': 'cp1252'}, style='xtl')
    assert code == 0
    assert f'* XTL  {__version__}' in to_plain(output)


def test_nothing_is_loaded_for_other_commands(tmp_path):
    config = tmp_path / 'xtl.toml'
    config.write_text('[cli.terminal]\nstyle = "xtl"\n')
    code = (
        'import sys\nfrom xtl.cli.entry_points import config\n'
        'assert not config()\nassert "typer.rich_utils" not in sys.modules'
    )
    env = {**os.environ, 'XTL_CONFIG': str(config)}
    done = subprocess.run([sys.executable, '-c', code, 'where'], env=env, capture_output=True, text=True, timeout=120)
    assert 'typer.rich_utils' not in done.stderr and 'AssertionError' not in done.stderr
