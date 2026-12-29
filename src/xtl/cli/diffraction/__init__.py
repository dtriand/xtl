"""
The ``xtl.diffraction`` command plots and integrates diffraction images, and calculates their azimuthal
cross-correlation functions (CCF). It needs more packages than the other commands: ``pip install "xtl[all]"`` installs
them.
"""

from xtl.cli.diffraction.correlate import app as correlate_app
from xtl.cli.diffraction.geometry import app as geometry_app
from xtl.cli.diffraction.integrate import app as integrate_app
from xtl.cli.diffraction.plot import app as plot_app

# from xtl.cli.diffraction.array import app as array_app
# from xtl.cli.diffraction.sum import app as sum_app
from xtl.cli.utilities.apps import make_app

app = make_app(
    'xtl.diffraction',
    geometry_app,
    plot_app,
    # sum_app,
    integrate_app,
    correlate_app,
    # array_app,
    help='Utilities for diffraction data',
)
