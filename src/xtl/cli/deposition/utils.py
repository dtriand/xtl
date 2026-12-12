"""What the ``xtl.deposition`` commands share: arguments, printing, and the errors that end a command."""

from collections.abc import Iterator
from contextlib import contextmanager

import typer
from rich.console import Console
from rich.markup import escape

from xtl.deposition.core.deposition import StaleDepositionError
from xtl.deposition.core.findings import Report
from xtl.deposition.core.inputs import SourceError
from xtl.deposition.core.registry import PluginError, UnknownPluginError
from xtl.deposition.core.resources import ResourceError
from xtl.deposition.core.workflow import IncompatiblePairError
from xtl_core.options import OptionsValidationError

console = Console(highlight=False)

DIRECTORY = typer.Argument(
    ..., metavar='DIR', exists=True, file_okay=False, resolve_path=True, help='The deposition directory'
)
"""The deposition directory that every step after ``init`` takes"""
STRICT = typer.Option(False, '--strict', help='Fail on unwaived warnings too, not only on errors')
"""Whether unwaived warnings fail a step"""

_STYLES = {'ERROR': 'red', 'WARNING': 'yellow', 'INFO': 'dim'}

# What a user can fix is printed without a traceback
_EXPECTED = (
    FileExistsError,
    FileNotFoundError,
    IncompatiblePairError,
    OptionsValidationError,
    PluginError,
    ResourceError,
    SourceError,
    StaleDepositionError,
    UnknownPluginError,
)


@contextmanager
def user_errors() -> Iterator[None]:
    """Print an error the user can fix, and exit with 1."""
    try:
        yield
    except _EXPECTED as e:
        # A KeyError's message is the repr of its argument
        message = e.args[0] if isinstance(e, LookupError) and e.args else str(e)
        console.print(f'[red]Error:[/] {escape(str(message))}')
        raise typer.Exit(1) from None


def print_report(report: Report, step: str, strict: bool) -> None:
    """The report's lines, coloured by severity, and whether the step passed; exits with 1 if it failed."""
    for line in report.to_text().splitlines():
        style = _STYLES.get(line.split(' ', 1)[0], '')
        console.print(escape(line), style=style)
    if report.failed(strict):
        console.print(f'[red]{step} failed[/]')
        raise typer.Exit(1)
    console.print(f'[green]{step} passed[/]')
