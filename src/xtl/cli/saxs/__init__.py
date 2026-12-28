from xtl.cli.saxs.compare import app as compare_app
from xtl.cli.saxs.subtract import app as subtract_app
from xtl.cli.utilities.apps import make_app

app = make_app('xtl.saxs', compare_app, subtract_app, help='Utilities for scattering data')
