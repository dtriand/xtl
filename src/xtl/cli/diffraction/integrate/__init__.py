import typer

from .integrate_1d import app as integrate_1d_app


app = typer.Typer(
    name='integrate',
    help='Perform azimuthal integrations of X-ray data',
    add_completion=False,
    rich_markup_mode='rich',
)
app.add_typer(integrate_1d_app)
