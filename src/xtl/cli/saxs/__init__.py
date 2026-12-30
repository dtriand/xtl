"""
The ``xtl.saxs`` command works with small-angle scattering data. It runs programs from :ext:`atsas`, which must be
installed: :cli:`xtl.config deps atsas` checks whether XTL finds it (see :doc:`/configuration/dependencies`).
"""

from xtl.cli.saxs.compare import app as compare_app
from xtl.cli.saxs.subtract import app as subtract_app
from xtl.cli.utilities.apps import make_app

app = make_app('xtl.saxs', compare_app, subtract_app, help='Utilities for scattering data')
