from pathlib import Path
from typing import Optional

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.utils.strings import count_noun


app = typer.Typer()


@app.command(name='validate', short_help='Check a config file for errors and warnings')
@examples(Example('', desc='The active config file'), Example('path/to/xtl.toml', desc='Another file'))
@exit_codes({ExitCode.INPUT: 'The config file has errors (if it only has warnings, the exit code is ``0``)'})
@attach_console(verbose=False, highlight=False)
def cli_config_validate(
    file: Optional[Path] = typer.Argument(
        None,
        metavar='[FILE]',
        exists=True,
        dir_okay=False,
        resolve_path=True,
        show_default='the active config file',
        help='Config file to check',
    ),
    *,
    console: ConsoleIO,
):
    """
    Check a config file for errors (the file cannot be read, invalid TOML or invalid
    values) and warnings (version mismatch, unknown keys).
    """
    from rich.markup import escape

    from xtl.config.settings import XTLSettings

    # Default to the active config file
    if file is None:
        active = XTLSettings.active()
        if active is None:
            console.print('No config file found, nothing to validate. Using [b]in-memory defaults[/b].')
            return
        console.print(f'Validating [b]{active.name}[/b] config: {escape(str(active.path))}')
        file = active.path
    else:
        console.print(f'Validating config: {escape(str(file))}')

    errors, warnings = XTLSettings.check_file(file)

    for error in errors:
        console.print(f'[error]Error:[/] {escape(error)}')
    for warning in warnings:
        console.print(f'[warning]Warning:[/] {escape(warning)}')

    if errors:
        console.print('[error]File is invalid: XTL will fall back to in-memory defaults when loading this file. [/]')
        raise typer.Exit(ExitCode.INPUT)
    elif warnings:
        console.print(f'[warning]File is valid with {count_noun(len(warnings), "warning")}.[/]')
    else:
        console.print('[success]File is valid.[/]')
