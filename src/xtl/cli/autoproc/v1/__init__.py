"""
All commands of the first version of ``xtl.autoproc``, to compare the new ones with. They will be removed.
"""

from xtl.cli.autoproc.v1.fixnml import app as fixnml_app
from xtl.cli.autoproc.v1.options import app as options_app
from xtl.cli.autoproc.v1.process import app as process_app
from xtl.cli.autoproc.v1.process_wf import app as process_wf_app
from xtl.cli.autoproc.v1.summarize import app as summarize_app
from xtl.cli.utilities.apps import make_app

app = make_app(
    'v1',
    options_app,
    process_app,
    process_wf_app,
    fixnml_app,
    summarize_app,
    help='The previous commands, which will be removed',
)
