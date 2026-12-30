"""
The ``xtl.nanobragg`` command simulates diffraction images with nanoBragg. It runs it through :ext:`easybragg`, which
must be installed: :cli:`xtl.config deps easybragg` checks whether XTL finds it (see :doc:`/configuration/dependencies`).
"""

from xtl.cli.nanobragg.simulate import app as simulate_app
from xtl.cli.utilities.apps import make_app

app = make_app('xtl.nanobragg', simulate_app, help='nanoBragg simulations and utilities')
