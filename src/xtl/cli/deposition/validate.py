from pathlib import Path

import typer

from xtl.cli.deposition.utils import DIRECTORY, STRICT
from xtl.cli.utilities import epilog

app = typer.Typer()


@app.command(name='validate', short_help='Validate the built files', epilog=epilog)
def cli_deposit_validate(
    directory: Path = DIRECTORY,
    strict: bool = STRICT,
    schema: Path | None = typer.Option(
        None,
        '--schema',
        exists=True,
        dir_okay=False,
        resolve_path=True,
        help="A local copy of the target's schema or dictionary, instead of the one downloaded into the cache",
    ),
):
    """
    Run the target's validators on the built files. Metadata that [i]validate[/i] needs is an error if empty. The
    schema or dictionary the files are checked against is downloaded the first time and kept in xtl's cache; the
    report says which one, and which version, was used.
    """
    from xtl.cli.deposition.utils import print_report, user_errors
    from xtl.deposition.core.deposition import DepositionDir
    from xtl.deposition.core.workflow import validate

    with user_errors():
        report = validate(DepositionDir(directory), strict=strict, schema=schema)
    print_report(report, 'validate', strict)
