from xtl.cli.diffraction.integrate.integrate_1d import app as integrate_1d_app
from xtl.cli.utilities.apps import make_app

app = make_app('integrate', integrate_1d_app, help='Perform azimuthal integrations of X-ray data')
