from pathlib import Path

import typer

from xtl.cli.deposition.utils import DIRECTORY, STRICT
from xtl.cli.utilities import epilog

app = typer.Typer()


@app.command(name='check', short_help='Check a deposition before building it', epilog=epilog)
def cli_deposit_check(directory: Path = DIRECTORY, strict: bool = STRICT):
    """
    Read the inputs again and check them, along with the metadata in the TOML. Metadata that [i]build[/i] needs and
    is still empty raises an error.
    """
    from xtl.cli.deposition.utils import print_report, user_errors
    from xtl.deposition.core.deposition import DepositionDir
    from xtl.deposition.core.workflow import check

    with user_errors():
        report = check(DepositionDir(directory), strict=strict)
    print_report(report, 'check', strict)
