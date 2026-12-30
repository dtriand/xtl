"""
The ``xtl.math`` command has small calculators for crystallography.
"""

from xtl.cli.math.spacing import app as spacing_app
from xtl.cli.utilities.apps import make_app

app = make_app('xtl.math', spacing_app, help='Various crystallographic calculators')
