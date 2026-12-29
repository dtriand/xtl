from xtl.cli.config.create import app as create_app
from xtl.cli.config.deps import app as deps_app
from xtl.cli.config.dirs import app as dirs_app
from xtl.cli.config.show import app as show_app
from xtl.cli.config.upgrade import app as upgrade_app
from xtl.cli.config.validate import app as validate_app
from xtl.cli.config.where import app as where_app
from xtl.cli.utilities.apps import make_app

app = make_app(
    'xtl.config',
    create_app,
    validate_app,
    upgrade_app,
    where_app,
    dirs_app,
    show_app,
    deps_app,
    help='Utilities for managing XTL configuration files',
)
