"""
The directories that xtl itself uses: for its settings, what it keeps between runs, what it can make again, and
temporary files. Nothing else in xtl works out where they are.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import tempfile
from typing import Literal

# NB: The module, since its variables have the names of the directories that they move
from xtl.shared import environment
from xtl_core.system.os import create_private_directory, get_user_id
from xtl_core.utils.paths import absolute_path


@dataclass(frozen=True)
class AppDir:
    """
    A directory of the application. Its path is worked out on every access, so that changes to the environment are
    reflected immediately. Asking for a path creates nothing: whoever writes there creates the directory.
    """

    name: str
    locate: Callable[[], Path]
    """Works out the path of the directory."""

    desc: str
    """What is kept in the directory."""

    @property
    def path(self) -> Path:
        """The current path of the directory, which may not exist."""
        return self.locate()

    def subdir(self, *names: str) -> Path:
        """
        The current path of a subdirectory, which may not exist.

        :param names: The name of the subdirectory, and of any further ones inside it.
        """
        return self.path.joinpath(*names)


def _user_dir(kind: Literal['config', 'state', 'cache']) -> Path:
    """xtl's directory of a kind for the current user, where the operating system wants it."""
    # Imported here, so that a command that needs none of them doesn't load it
    import platformdirs

    # NB: Without `appauthor=False`, Windows gets `...\xtl\xtl`
    return Path(getattr(platformdirs, f'user_{kind}_dir')('xtl', appauthor=False))


def _temp_dir() -> Path:
    """The directory in ``$XTL_TEMP_DIR``, or else one for xtl in the system's temporary directory."""
    # Absolute, since the programs that jobs start have another working directory
    if (directory := environment.XTL_TEMP_DIR.value) is not None:
        return absolute_path(directory)
    # Other users may have the same temporary directory, e.g. /tmp on Linux, but not on Windows
    user = get_user_id()
    return absolute_path(tempfile.gettempdir()) / ('xtl' if user is None else f'xtl-{user}')


def create_temp_dir() -> Path:
    """
    Create :data:`XTL_TEMP_DIR`, if it doesn't exist. Whoever writes there calls this first.

    In the system's temporary directory, where any user could have created it, only the current user has access to it,
    since xtl runs scripts from there. A directory from ``$XTL_TEMP_DIR`` is used as it is.

    :return: The path of the directory.
    :raises PermissionError: If it belongs to another user, or others can write to it.
    :raises OSError: If it can't be created.
    """
    path = XTL_TEMP_DIR.path
    if environment.XTL_TEMP_DIR.is_set:
        path.mkdir(parents=True, exist_ok=True)
        return path
    try:
        return create_private_directory(path)
    except PermissionError as e:
        raise PermissionError(f'{e}. Set {environment.XTL_TEMP_DIR.name} to use another directory') from e


###############
# Directories #
###############
XTL_CONFIG_DIR = AppDir(
    'XTL_CONFIG_DIR',
    locate=partial(_user_dir, 'config'),
    desc="The user's settings (`xtl.toml`)",
)
"""
The user's settings: ``~/.config/xtl`` on Linux, ``~/Library/Application Support/xtl`` on macOS and
``%LOCALAPPDATA%\\xtl`` on Windows. Only one of the places that ``xtl.toml`` is looked for (see
:meth:`XTLSettings.locations() <xtl.config.settings.XTLSettings.locations>`).
"""

XTL_STATE_DIR = AppDir(
    'XTL_STATE_DIR',
    locate=partial(_user_dir, 'state'),
    desc='What the commands keep between runs, in a subdirectory for each program (e.g. `xtl.saxs`)',
)
"""
What the commands keep between runs, in a subdirectory for each program, e.g. ``xtl.saxs``: ``~/.local/state/xtl`` on
Linux, and the same directory as :data:`XTL_CONFIG_DIR` on macOS and Windows.
"""

XTL_CACHE_DIR = AppDir(
    'XTL_CACHE_DIR',
    locate=partial(_user_dir, 'cache'),
    desc='What xtl can download or make again, so it can be deleted at any time',
)
"""
What xtl can download or make again: ``~/.cache/xtl`` on Linux, ``~/Library/Caches/xtl`` on macOS and
``%LOCALAPPDATA%\\xtl\\Cache`` on Windows.
"""

XTL_TEMP_DIR = AppDir(
    'XTL_TEMP_DIR',
    locate=_temp_dir,
    desc='Temporary files, e.g. the directories of jobs that keep nothing',
)
"""
Temporary files: the directory in ``$XTL_TEMP_DIR`` (see :data:`xtl.shared.environment.XTL_TEMP_DIR`), or else one in the
system's temporary directory (see :func:`tempfile.gettempdir`): ``xtl-<user ID>`` on Linux and macOS, *e.g.*
``/tmp/xtl-1000``, and ``xtl`` on Windows. Create it with :func:`create_temp_dir`. The one in ``$XTL_TEMP_DIR`` may be
shared with other programs, so names in it start with ``xtl`` or the prefix of a job.
"""
