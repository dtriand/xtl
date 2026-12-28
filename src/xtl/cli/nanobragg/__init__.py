import typer

from .simulate import app as simulate_app


app = typer.Typer(
    name='xtl.nanobragg',
    help='nanoBragg simulations and utilities',
    add_completion=False,
    rich_markup_mode='rich',
)
app.add_typer(simulate_app)
