"""
Find and read the :ref:`logs of commands <command-logs>`, and those of their jobs.
"""

from xtl.cli.admin.logs.list import app as list_app
from xtl.cli.admin.logs.show import app as show_app
from xtl.cli.utilities.apps import make_app

app = make_app('logs', list_app, show_app, help='Find and read the logs of commands and their jobs')
