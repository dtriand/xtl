from pathlib import Path

import typer

from xtl.cli.deposition.utils import DIRECTORY, STRICT
from xtl.cli.utilities import epilog

app = typer.Typer()


@app.command(name='bundle', short_help='Package the built files for upload', epilog=epilog)
def cli_deposit_bundle(directory: Path = DIRECTORY, strict: bool = STRICT):
    """
    Package the built files for upload, once [i]validate[/i] has passed since the last build.
    """
    from rich.markup import escape

    from xtl.cli.deposition.utils import console, print_report, user_errors
    from xtl.deposition.core.deposition import DepositionDir
    from xtl.deposition.core.workflow import bundle

    with user_errors():
        report, package = bundle(DepositionDir(directory), strict=strict)
    print_report(report, 'bundle', strict)
    if package is not None:
        console.print(f'Package: {escape(str(package.path))}')
