from typing import NamedTuple

from click import unstyle
import typer
from typer.testing import CliRunner


class Run(NamedTuple):
    """What a run of a command gives, with its output as plain text."""

    exit_code: int
    output: str


def invoke(app: typer.Typer, *args: object) -> Run:
    """
    Run a command in a terminal that is wide enough not to break its help and messages into lines.

    Typer styles its output whenever ``GITHUB_ACTIONS`` is set, even if it is captured, so the styling is removed here.
    """
    result = CliRunner().invoke(app, [str(arg) for arg in args], env={'COLUMNS': '300', 'TERMINAL_WIDTH': '300'})
    return Run(result.exit_code, unstyle(result.output))
