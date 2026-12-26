"""
Entry points of the commands that need one of xtl's extras. In an installation without it, they say what to install
instead of ending in a traceback. This module must not import any of the optional packages itself.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import requires
import re
import sys
from typing import Any, Literal

from xtl.shared.dependencies import MissingDependencyError, missing_dependency_message
from xtl_core.utils.imports import import_object

# Import names of the optional packages that differ from their names on PyPI
_IMPORT_NAMES = {'python-dateutil': ['dateutil'], 'matplotlib': ['matplotlib', 'mpl_toolkits'], 'pyfai': ['pyFAI']}


def _optional_packages() -> set[str]:
    """
    Import names of the packages that xtl's extras install.
    """
    packages = set()
    for requirement in requires('xtl') or []:
        if 'extra ==' in requirement:
            name = re.match(r'[\w.-]+', requirement)[0].lower()
            packages.update(_IMPORT_NAMES.get(name, [name]))
    return packages


@dataclass(frozen=True)
class Script:
    """
    A command that is only imported when it runs.
    """

    name: str
    """Name of the command, as typed in the shell"""

    target: str
    """Import path of its app"""

    extra: Literal['extra', 'all']
    """The extra of xtl that installs everything the command needs"""

    def load(self) -> Callable[..., Any]:
        """
        Import the command's app.
        """
        return import_object(self.target)

    def __call__(self) -> Any:
        """
        Run the command. If an optional package is missing, either when the command is imported or while it runs, print
        how to install it.

        :return: The exit code, for :func:`sys.exit`
        """
        try:
            return self.load()()
        except ModuleNotFoundError as e:
            # Any other missing module is a bug, which keeps its traceback
            if not isinstance(e, MissingDependencyError) and e.name not in _optional_packages():
                raise
            # The command's own extra: that of the missing package may not be enough for the rest of the command
            print(missing_dependency_message(self.name, e.name, self.extra), file=sys.stderr)
            return 1


autoproc = Script('xtl.autoproc', 'xtl.cli.autoproc.app', extra='extra')
deposition = Script('xtl.deposition', 'xtl.cli.deposition.app', extra='extra')
diffplot = Script('diffplot', 'xtl.cli.cli_diffplot.app', extra='all')
diffraction = Script('xtl.diffraction', 'xtl.cli.diffraction.app', extra='all')
difftegrate = Script('difftegrate', 'xtl.cli.cli_difftegrate.app', extra='all')
h5peek = Script('h5peek', 'xtl.cli.cli_h5peek.app', extra='all')
pdbapi = Script('pdbapi', 'xtl.cli.cli_pdbapi.cli_pdbapi', extra='extra')
