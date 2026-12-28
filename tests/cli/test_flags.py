from enum import Enum
import inspect
from pathlib import Path
from typing import Annotated, Any, Literal

import pytest
import typer

from tests.cli.helpers import invoke
from xtl.cli.utilities.decorators import attach_hook
from xtl.cli.utilities.flags import flag_order, flags_from_options
from xtl.shared.cli import CLIFlags
from xtl_core.options import Option, Options


class Color(Enum):
    RED = 'Red'
    BLUE = 'Blue'


class Nested(Options):
    size: Annotated[int | None, CLIFlags('-s', '--size')] = Option(default=None, ge=1, desc='The size [mm]')


class Settings(Options):
    name: Annotated[str, CLIFlags('--name', group='Mine')] = Option(default='me', desc='The name')
    ratio: Annotated[float | None, CLIFlags('--ratio', group='Mine', metavar='A/B')] = Option(default=None)
    color: Annotated[Color | None, CLIFlags('--color')] = Option(default=None)
    kind: Annotated[Literal['a', 'b'], CLIFlags('--kind')] = Option(default='a')
    file: Annotated[Path | None, CLIFlags('--file')] = Option(default=None)
    keep: Annotated[bool | None, CLIFlags('--keep/--no-keep')] = Option(default=None, desc='Keep it')
    fast: Annotated[bool, CLIFlags('--fast')] = Option(default=False, desc='Be fast')
    items: Annotated[list[int], CLIFlags('-i', '--item')] = Option(default_factory=list, max_length=2, desc='The items')
    nested: Nested = Option(default_factory=Nested)
    hidden: int = Option(default=1)


@pytest.fixture
def run():
    """Run a command with the flags of ``Settings``, and return its result and the options it got."""
    app = typer.Typer()
    got: list[dict[str, Any]] = []

    @app.command()
    @attach_hook(flags_from_options(Settings, defaults={'keep': True}), hook_output='options')
    def command(options: dict[str, Any]):
        got.append(options)

    def run(*args: str):
        got.clear()
        return invoke(app, *args), got[0] if got else None

    return run


def test_only_what_was_given(run):
    assert run()[1] == {}


def test_types(run):
    result, options = run(
        *('--name', 'you', '--ratio', '0.5', '--color', 'BLUE', '--kind', 'b', '--file', 'x/y', '--no-keep', '--fast'),
        *('-i', '1', '--item', '2', '-s', '3'),
    )
    assert result.exit_code == 0, result.output
    assert options == {
        'name': 'you',
        'ratio': 0.5,
        'color': Color.BLUE,
        'kind': 'b',
        'file': Path('x/y'),
        'keep': False,
        'fast': True,
        'items': [1, 2],
        'nested_size': 3,
    }


@pytest.mark.parametrize(
    'args, flag',
    [
        (['-s', '0'], "'-s' / '--size'"),
        (['-i', '1', '-i', '2', '-i', '3'], "'-i' / '--item'"),
        (['--ratio', 'much'], "'--ratio'"),
        (['--color', 'green'], "'--color'"),
    ],
)
def test_not_valid(run, args, flag):
    """Also what typer can't check itself."""
    result, options = run(*args)
    assert (result.exit_code, options) == (2, None)
    assert f'Invalid value for {flag}' in result.output


def test_flag_order():
    @flag_order('c', 'a')
    def hook(a: int = 1, b: int = 2, *, c: int = 3):
        return a, b, c

    assert list(inspect.signature(hook).parameters) == ['c', 'a', 'b']
    assert hook(b=5) == (1, 5, 3)
    with pytest.raises(ValueError, match='has no parameters d'):
        flag_order('a', 'd')(hook)


def test_help(run):
    output = run('--help')[0].output
    assert 'Mine' in output
    assert 'The name [default: me]' in output
    assert 'The size [mm]' in output
    assert 'A/B' in output
    assert '<Red|Blue>' in output and '<a|b>' in output  # as they are written
    # The default of the command, not that of the class
    assert 'Keep it [default: keep]' in output
    assert 'Be fast' in output and '[default: fast]' not in output
    assert 'The items; can be given several times' in output
    assert 'Undefined' not in output
    assert '--hidden' not in output
