from xtl.cli.nanobragg.simulate import app as simulate_app
from xtl.cli.utilities.apps import make_app

app = make_app('xtl.nanobragg', simulate_app, help='nanoBragg simulations and utilities')
