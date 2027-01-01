"""
The ``xtl.jobs`` command looks at the recorded runs of jobs, whatever programs they ran. A job that records its runs
writes an ``xtl-run.json`` in the directory of each (see :ref:`run-records`).
"""

from xtl.cli.jobs.summarize import app as summarize_app
from xtl.cli.utilities.apps import make_app

app = make_app('xtl.jobs', summarize_app, help='Look at the recorded runs of jobs')
