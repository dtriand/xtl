"""
The ``xtl.autoproc`` command runs :ext:`autoproc` from Global Phasing Ltd. on many datasets, one after the other or
several at the same time, with the same or different parameters.

autoPROC must be :ext:`installed <autoproc:installation>`, and only runs on Linux. XTL finds it in the ``PATH``, or loads
it as a module (see :doc:`/configuration/dependencies`).

The previous commands, with their documentation, are in :cli:`xtl.autoproc v1`. For now, that is also where the
summaries of old runs are.
"""

from xtl.cli.autoproc.fixnml import app as fixnml_app
from xtl.cli.autoproc.options import app as options_app
from xtl.cli.autoproc.process import app as process_app
from xtl.cli.autoproc.process_wf import app as process_wf_app
from xtl.cli.autoproc.v1 import app as v1_app
from xtl.cli.utilities.apps import make_app

app = make_app(
    'xtl.autoproc',
    process_app,
    process_wf_app,
    fixnml_app,
    options_app,
    v1_app,
    help='Execute multiple autoPROC jobs',
)
