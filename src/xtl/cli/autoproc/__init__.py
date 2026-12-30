from xtl.cli.autoproc.fixnml import app as fixnml_app
from xtl.cli.autoproc.options import app as options_app
from xtl.cli.autoproc.process import app as process_app
from xtl.cli.autoproc.process_wf import app as process_wf_app
from xtl.cli.autoproc.summarize import app as summarize_app
from xtl.cli.autoproc.v1.process import app as process_v1_app
from xtl.cli.autoproc.v1.process_wf import app as process_wf_v1_app
from xtl.cli.utilities.apps import make_app

app = make_app(
    'xtl.autoproc',
    options_app,
    process_app,
    process_wf_app,
    fixnml_app,
    summarize_app,
    process_v1_app,
    process_wf_v1_app,
    help='Execute multiple autoPROC jobs',
)
