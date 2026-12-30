"""
The ``xtl.admin`` command looks after XTL's own files, such as the :ref:`logs of the commands <command-logs>`.
"""

from xtl.cli.admin.clean import app as clean_app
from xtl.cli.admin.logs import app as logs_app
from xtl.cli.utilities.apps import make_app

app = make_app('xtl.admin', logs_app, clean_app, help="Utilities for XTL's own files")
