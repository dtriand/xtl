from functools import partial
from pathlib import Path
import re

import pytest
from rich.console import RenderHook
import typer
from typer import rich_utils

from tests.cli.helpers import invoke
import xtl.cli
from xtl.cli.utilities import typer_internals
from xtl.cli.utilities.help import _make_look, set_up_help
from xtl.tui.styles import XTL
from xtl.tui.terminal import Look


@pytest.fixture(autouse=True)
def own_look(monkeypatch):
    """xtl's own look, in a typer without changes before and after."""
    typer_internals.restore_typer()
    monkeypatch.setattr(typer_internals, 'get_look', lambda: Look(style='xtl'))
    monkeypatch.setattr(typer_internals, '_has_failed', False)
    yield
    typer_internals.restore_typer()


@pytest.fixture
def app():
    app = typer.Typer(add_completion=False)

    @app.command(help='Some text\n\nEXAMPLES\n> tool a', epilog='the end')
    def tool(stop: bool = False):
        if stop:
            raise typer.Abort

    set_up_help(app)
    return app


@pytest.fixture
def expected(app):
    """The exit codes, and what is printed in typer's look."""
    with pytest.MonkeyPatch.context() as context:
        context.setattr(typer_internals, 'get_look', Look)
        results = {args: get_result(app, args) for args in ('--help', '--other', '--stop')}
    typer_internals.restore_typer()
    assert 'Usage: ' in results['--help'][1] and 'USAGE' not in results['--help'][1]
    return results


def get_result(app, *args):
    result = invoke(app, *args)
    return result.exit_code, result.output


def fail(*args, **kwargs):
    raise TypeError('unexpected argument')


def test_other_modules_dont_use_the_internals():
    files = [file for file in Path(xtl.cli.__file__).parent.rglob('*.py') if file.name != 'typer_internals.py']
    assert files and not [file.name for file in files if 'rich_utils' in file.read_text(encoding='utf-8')]


def test_typer_has_all_that_is_changed():
    """A new version of typer can have other names, for which its own look would be used."""
    look = _make_look(XTL['dark'])
    old_names = typer_internals._OLD_NAMES
    names = {name if hasattr(rich_utils, name) else old_names.get(name, name) for name in look.constants}
    assert names | {*typer_internals._REQUIRED} <= vars(rich_utils).keys()

    # And no color of the terminal is left, except for the frames, which aren't there
    typer_internals._apply(look)
    colors = re.compile(r'\b(red|green|yellow|blue|magenta|cyan|dim)\b')
    left = {name for name, value in vars(rich_utils).items() if name.isupper() and colors.search(str(value))}
    assert left == {'STYLE_USAGE', 'STYLE_OPTIONS_PANEL_BORDER', 'STYLE_COMMANDS_PANEL_BORDER'}


def test_everything_works_with_this_version(app, expected):
    for args, (code, output) in expected.items():
        result = get_result(app, args)
        assert result[0] == code
        # The text of a stopped command only has another color
        assert (result[1] == output) == (args == '--stop')
        assert not typer_internals._has_failed


def test_changes_are_undone(app):
    before = dict(vars(rich_utils))
    for _ in range(2):
        get_result(app, '--help')
        get_result(app, '--other')
    assert rich_utils.Panel is not before['Panel']
    typer_internals.restore_typer()
    assert all(vars(rich_utils)[name] is value for name, value in before.items())


def test_changes_of_others_are_kept(app, monkeypatch):
    """The docs have a console of their own."""
    other = partial(rich_utils._get_rich_console)
    monkeypatch.setattr(rich_utils, '_get_rich_console', other)
    for _ in range(2):
        assert get_result(app, '--help')[1].count('USAGE') == 1
    typer_internals.restore_typer()
    assert rich_utils._get_rich_console is other


def test_missing_names(app, expected, monkeypatch):
    """Typer isn't changed at all."""
    monkeypatch.setattr(typer_internals, '_REQUIRED', (*typer_internals._REQUIRED, 'not_in_this_version'))
    before = dict(vars(rich_utils))
    assert {args: get_result(app, args) for args in expected} == expected
    assert vars(rich_utils) == before


@pytest.mark.parametrize(
    'broken',
    [
        {'make_section': fail},
        {'highlight': fail},
        {'constants': {'STYLE_OPTION': 'no such style'}},
    ],
    ids=lambda broken: next(iter(broken)),
)
@pytest.mark.parametrize('args', ['--help', '--other'])
def test_failures_while_printing(app, expected, monkeypatch, args, broken):
    """All of it is printed as typer does, without what was printed before the failure."""
    monkeypatch.setattr('xtl.cli.utilities.help._make_look', lambda styles: _make_look(styles)._replace(**broken))
    for _ in range(2):  # also the next time
        assert get_result(app, args) == expected[args]
        assert typer_internals._has_failed


def test_other_text_of_errors(app, expected, monkeypatch):
    """Typer fills in the text, which can have other names in a new version."""
    look = _make_look(XTL['dark'])
    look.constants['RICH_HELP'] = '{other_name}'
    monkeypatch.setattr('xtl.cli.utilities.help._make_look', lambda _: look)
    assert get_result(app, '--other') == expected['--other']
    assert typer_internals._has_failed


def test_other_arguments(app, expected, monkeypatch):
    """Typer's own calls fit its version, but that of xtl doesn't. The banner was printed before it."""
    monkeypatch.setattr('xtl.cli.utilities.help.get_description', fail)
    assert get_result(app, '--help') == expected['--help']
    assert typer_internals._has_failed


def test_failure_of_a_stopped_command(app, expected, monkeypatch):
    monkeypatch.setattr('xtl.cli.utilities.help._make_look', fail)
    assert get_result(app, '--stop') == expected['--stop']
    assert typer_internals._has_failed


@pytest.mark.parametrize('has_failed', [False, True])
def test_render_hooks(capsys, has_failed):
    """They are for all that is printed in one go, but not for what comes after it or instead of it."""

    class Hook(RenderHook):
        def process_renderables(self, renderables):
            return ['changed']

    def print_changed():
        typer_internals.add_render_hook(Hook())
        for _ in range(2):
            typer_internals.get_console().print('text')
        if has_failed:
            raise TypeError

    typer_internals.style_typer(_make_look)
    typer_internals.print_safely(print_changed, lambda: typer_internals.get_console().print('default'))
    assert capsys.readouterr().out.split() == (['default'] if has_failed else ['changed'] * 2)
    typer_internals.get_console().print('after')
    assert capsys.readouterr().out.split() == ['after']


def test_errors_of_the_terminal_are_not_failures(app, monkeypatch):
    """Otherwise, all would be sent again, *e.g.* to a closed pipe."""
    printed = []

    def print_closed():
        console = typer_internals.get_console()
        monkeypatch.setattr(console, '_write_buffer', fail)
        console.print('some text')

    typer_internals.style_typer(_make_look)
    with pytest.raises(TypeError):
        typer_internals.print_safely(print_closed, lambda: printed.append('again'))
    assert not printed and not typer_internals._has_failed
