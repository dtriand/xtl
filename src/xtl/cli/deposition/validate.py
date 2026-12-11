from pathlib import Path

import typer

from xtl.cli.deposition.utils import DIRECTORY, STRICT
from xtl.cli.utilities import epilog

app = typer.Typer()


@app.command(name='validate', short_help='Validate the built files', epilog=epilog)
def cli_deposit_validate(directory: Path = DIRECTORY, strict: bool = STRICT):
    """Run the target's validators on the built files. Metadata that [i]validate[/i] needs is an error if empty."""
    from xtl.cli.deposition.utils import print_report, user_errors
    from xtl.deposition.core.deposition import DepositionDir
    from xtl.deposition.core.workflow import validate

    with user_errors():
        report = validate(DepositionDir(directory), strict=strict)
    print_report(report, 'validate', strict)
