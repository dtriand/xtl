from xtl.cli.diffraction.plot.plot_2d import app as plot_2d_app
from xtl.cli.utilities.apps import make_app

app = make_app('plot', plot_2d_app, help='Plot diffraction data')
