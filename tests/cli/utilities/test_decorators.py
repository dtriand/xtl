import pytest
import typer

from tests.cli.helpers import invoke
from xtl.cli.utilities.decorators import BadHookError, attach_hook


def get_sizes(width: int = typer.Option(1, '--width'), height: int = typer.Option(2, '--height')) -> tuple[int, int]:
    return width, height


class TestAttachHook:
    def test_flags_of_the_hook(self):
        app = typer.Typer()

        @app.command()
        @attach_hook(get_sizes, hook_output='sizes')
        def show(name: str = typer.Option('a', '--name'), sizes: tuple = typer.Option()):
            print(name, sizes)

        assert invoke(app, '--name', 'b', '--width', 5) == (0, 'b (5, 2)\n')

    def test_required_argument_that_the_command_has_too(self):
        def hook(name: str) -> str:
            return name

        with pytest.raises(BadHookError, match='collide'):

            @attach_hook(hook, hook_output='output')
            def show(name: str, output: str): ...

    def test_annotations(self):
        """The command keeps its own, also of what it returns."""

        @attach_hook(get_sizes, hook_output='sizes')
        def show(width: str = '', sizes: tuple = ()) -> None: ...

        assert show.__annotations__ == {'width': str, 'height': int, 'return': type(None)}

    def test_flags_that_stay_last(self):
        def get_depth(depth: int = 3) -> int:
            return depth

        @attach_hook(get_sizes, hook_output='sizes')
        @attach_hook(get_depth, hook_output='deep', last=True)
        def show(name: str = 'a', *, sizes: tuple, deep: int): ...

        assert list(show.__signature__.parameters) == ['name', 'width', 'height', 'depth']
