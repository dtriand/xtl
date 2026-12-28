import typer

from .spacing import app as spacing_app


app = typer.Typer(
    name='xtl.math',
    help='Various crystallographic calculators',
    add_completion=False,
    rich_markup_mode='rich',
)
app.add_typer(spacing_app)
