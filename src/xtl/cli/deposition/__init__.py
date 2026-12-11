import typer

from xtl.cli.deposition.build import app as build_app
from xtl.cli.deposition.bundle import app as bundle_app
from xtl.cli.deposition.check import app as check_app
from xtl.cli.deposition.init import InitGroup
from xtl.cli.deposition.targets import app as targets_app
from xtl.cli.deposition.validate import app as validate_app
from xtl.cli.utilities import epilog

_HELP = """
Prepare depositions to archives such as the PDB.

\b
USAGE
[i]List the installed targets and the sources that fit them[/i]
[green]>[/] xtl.deposition targets

[i]Start a deposition from a refinement; --help on it lists the source's options[/i]
[green]>[/] xtl.deposition init pdb.mx phenix ./refine -o dep

[i]Fill in \\[target] in dep/deposition.toml, then check it[/i]
[green]>[/] xtl.deposition check dep

[i]Build the files, validate them, and package them for upload[/i]
[green]>[/] xtl.deposition build dep
[green]>[/] xtl.deposition validate dep
[green]>[/] xtl.deposition bundle dep
"""

app = typer.Typer(
    name='xtl.deposition',
    help=_HELP,
    add_completion=False,
    rich_markup_mode='rich',
    no_args_is_help=True,
    epilog=epilog,
)
app.add_typer(targets_app)
app.add_typer(
    typer.Typer(cls=InitGroup, no_args_is_help=True),
    name='init',
    help='Start a deposition: [b]init TARGET SOURCE PATH -o DIR[/b]. Lists the targets that an installed source fits.',
    short_help='Start a deposition',
    epilog=epilog,
)
app.add_typer(check_app)
app.add_typer(build_app)
app.add_typer(validate_app)
app.add_typer(bundle_app)
