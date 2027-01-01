import os
import re
import subprocess
import sys

import pytest
from rich.color import Color
from rich.console import Console
from rich.style import Style
from rich.text import Text
import typer
from typer.core import TyperCommand, TyperGroup

from tests.cli.helpers import invoke, to_plain
from xtl import __version__
from xtl.cli.utilities import typer_internals
from xtl.cli.utilities.art.column import PictureColumn
from xtl.cli.utilities.help import HELP_TEXT, set_up_help
from xtl.tui.styles import XTL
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
            'WT_SESSION': '1',
            **(env or {}),
        }
        done = subprocess.run([sys.executable, '-c', RUN, program, *args], env=env, capture_output=True, timeout=120)
        output = (done.stdout + done.stderr).decode(env['PYTHONIOENCODING']).replace('\r\n', '\n')
        return done.returncode, output

    return _run


def get_code(style: str) -> str:
    """What a terminal gets for a color of a style, without the attributes."""
    return ';'.join(Color.parse(style.split()[-1]).get_ansi_codes())


def get_parts(line: str) -> list[tuple[str, bool, str | None]]:
    """The parts of a line with different styles: their text, whether it is bold, and its color."""
    parts = []
    for segment in Text.from_ansi(line).render(Console()):
        style = segment.style or Style.null()
        color = style.color.name if style.color and not style.color.is_default else None
        if parts and parts[-1][1:] == (bool(style.bold), color):
            parts[-1] = (parts[-1][0] + segment.text, *parts[-1][1:])
        elif segment.text.strip():
            parts.append((segment.text, bool(style.bold), color))
    return [(text.strip(), *style) for text, *style in parts]


def names_terminal_colors(output: str) -> bool:
    """Whether some of the text has one of the terminal's own colors."""
    return any(
        re.search(r'(^|;)(3|9)[0-7]($|;)', re.sub(r'38;(2;\d+;\d+;\d+|5;\d+)', '', codes))
        for codes in re.findall(r'\x1b\[([\d;]*)m', output)
    )


def has_picture(output: str) -> bool:
    return re.search('[\u2801-\u28ff]', output) is not None


@pytest.mark.parametrize('look', [{}, {'style': 'default', 'theme': 'light'}, {'style': 'other'}])
def test_default_look(run, look):
    code, output = run('config', '--help', **look)
    assert code == 0
    assert not has_picture(output)
    assert '╭─ Commands' in to_plain(output)
    assert 'Usage: xtl.config' in to_plain(output)
    assert __version__ not in output
    # Our names for styles are known
    assert '\x1b[1;33m</>' in output and '\x1b[31m<3' in output and '\x1b[3;35mdtriand' in output
    assert '38;2;' not in output


@pytest.mark.parametrize('theme', ['dark', 'light'])
def test_own_look(run, theme):
    styles = XTL[theme]
    code, output = run('config', '--help', env={'COLUMNS': '99'}, style='xtl', theme=theme)
    assert code == 0
    assert not names_terminal_colors(output)
    assert f'{get_code(styles.secondary)}mUSAGE' in output
    assert f'{get_code(styles.primary)}mvalidate' in output
    assert f'{get_code(styles.secondary)}m</>' in output
    assert f'{get_code(styles.error)}m<3' in output
    assert f'{get_code(styles.primary)}mdtriand' in output
    plain = re.sub(' +\n', '\n', to_plain(output))
    assert f'xtl.config\n ▀▀▀▀▀▄   {__version__}\n\n' in plain
    assert '\n USAGE\n   xtl.config [OPTIONS]' in plain
    assert '\n COMMANDS\n   create ' in plain
    assert '╭' not in plain and 'Usage' not in plain


def test_commands_have_no_banner(run):
    for program, *command in (['config', 'show'], ['diffraction', 'plot']):
        for columns in ('90', '120'):
            code, output = run(program, *command, '--help', env={'COLUMNS': columns}, style='xtl')
            assert code == 0
            assert '\n USAGE\n' in re.sub(' +\n', '\n', to_plain(output))
            assert '▀' not in output and not has_picture(output) and __version__ not in output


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
    assert get_parts(example) == [
        ('>', False, styles.success),
        ('xtl.saxs subtract', True, None),
        ('sample1.dat sample2.dat', False, None),
        ('--background', False, styles.primary),
        ('="background*.dat"', False, None),
        ('# keep the quotes', False, styles.muted),
    ]


def test_usage(run):
    styles = XTL['dark']
    output = run('saxs', 'subtract', '--help', style='xtl', theme='dark')[1]
    usage = output.splitlines()[[line.strip() for line in to_plain(output).splitlines()].index('USAGE') + 1]
    command, (args, *style) = get_parts(usage)
    assert command == ('xtl.saxs subtract', True, None)
    # Versions of typer write the arguments in other ways
    assert args.startswith('[OPTIONS] ') and 'FILE(S)' in args and style == [True, styles.muted]


def test_arguments_are_not_part_of_the_command(run):
    """Even if they look like one."""
    output = run('admin', 'logs', 'list', '--help', style='xtl')[1]
    example = next(line for line in output.splitlines() if 'list xtl.saxs compare' in to_plain(line))
    assert get_parts(example)[1:] == [('xtl.admin logs list', True, None), ('xtl.saxs compare', False, None)]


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
    monkeypatch.setattr(typer_internals, 'get_look', lambda: Look(style='xtl'))
    output = re.sub(' +\n', '\n', invoke(app, '--help').output)
    examples = '\n\n EXAMPLES\n > tool a\n > tool b' if help else ''
    typer_internals.restore_typer()
    assert re.search(rf'\n {re.escape(__version__)}\n\n USAGE\n .+{examples}\n\n HELP\n', output)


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
    output = run('config', '--help', env={'TERM': 'xterm', 'COLORTERM': '', 'COLUMNS': '90'}, style='xtl')[1]
    assert ' COMMANDS' in to_plain(output) and '38;' not in output
    assert '\n xtl.config\n' in to_plain(output) and '▀' not in output
    assert '\x1b[1;36mvalidate' in output


def test_picture(run):
    """All of the text is on its right."""
    code, output = run('config', '--help', env={'COLUMNS': '100'}, style='xtl')
    assert code == 0
    assert has_picture(output) and '▀' not in output
    lines = to_plain(output).splitlines()
    margin = lines[1].index('xtl.config') - 1
    assert lines[2][margin:].strip() == __version__
    assert max(map(len, lines)) <= 100
    text = [line[margin:].rstrip() for line in lines]
    assert ' USAGE' in text and '   xtl.config [OPTIONS] COMMAND [ARGS]...' in text and ' COMMANDS' in text
    assert not re.search(r'[A-Za-z]', ''.join(line[:margin] for line in lines))


def test_picture_of_a_command(monkeypatch):
    """Without the banner of programs. None has one now, but any can."""
    app = typer.Typer(add_completion=False)
    app.command('one', help='Some text')(lambda: None)
    app.command('two')(lambda: None)
    set_up_help(app)
    paths = []

    def get_picture(command):
        paths.append(command)
        return PictureColumn([Text(), Text('##'), Text('##')])

    monkeypatch.setattr(typer_internals, 'get_look', lambda: Look(style='xtl'))
    monkeypatch.setattr('xtl.cli.utilities.help._get_picture', get_picture)
    lines = [line.rstrip() for line in invoke(app, 'one', '--help').output.splitlines()]
    typer_internals.restore_typer()
    assert len(paths) == 1 and paths[0].endswith(' one')
    assert lines[:4] == ['', ' ##   Some text', ' ##', '      USAGE']


@pytest.mark.parametrize('name', ['NO_COLOR', 'FORCE_COLOR'])
def test_no_picture_without_colors(run, name):
    """The second one is a pipe or a file."""
    code, output = run('config', '--help', env={name: '1' if name == 'NO_COLOR' else ''}, style='xtl')
    assert code == 0
    assert not has_picture(output) and '▀' not in output
    assert [line.strip() for line in to_plain(output).splitlines()[1:3]] == ['xtl.config', __version__]


@pytest.mark.parametrize(
    'env, has_logo',
    [
        ({}, True),
        ({'COLUMNS': '99'}, True),
        ({'COLUMNS': '120', 'TERM': 'linux'}, True),  # without braille
        ({'PYTHONIOENCODING': 'cp1252'}, False),
        ({'COLUMNS': '120', 'PYTHONIOENCODING': 'cp1252'}, False),
        ({'NO_COLOR': '1'}, False),
    ],
)
def test_logo(run, env, has_logo):
    """Only in terminals without space or characters for a picture, but with its own characters and colors."""
    code, output = run('config', '--help', env={'COLUMNS': '90', **env}, style='xtl')
    assert code == 0
    assert not has_picture(output)
    first, second = ('▀ ▀▀▄   ', '▀▀▀▀▀▄   ') if has_logo else ('', '')
    lines = [line.strip() for line in to_plain(output).splitlines()]
    assert lines[1:3] == [f'{first}xtl.config', f'{second}{__version__}']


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
