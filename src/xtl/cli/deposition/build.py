from pathlib import Path

import typer

from xtl.cli.deposition.utils import DIRECTORY, STRICT
from xtl.cli.utilities import epilog

app = typer.Typer()


@app.command(name='build', short_help="Build the target's files", epilog=epilog)
def cli_deposit_build(directory: Path = DIRECTORY, strict: bool = STRICT):
    """
    Check the deposition and, if that passes, build the target's files into [i]out/[/i]. Validate and bundle refuse
    until a build passes, and again whenever an input or the TOML changes.
    """
    from xtl.cli.deposition.utils import print_report, user_errors
    from xtl.deposition.core.deposition import DepositionDir
    from xtl.deposition.core.workflow import build

    with user_errors():
        report = build(DepositionDir(directory), strict=strict)
    print_report(report, 'build', strict)
