"""
The directories that xtl itself uses: for its settings, what it keeps between runs, what it can make again, and
temporary files. Nothing else in xtl works out where they are.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import re
import stat
import tempfile
from typing import Literal

# NB: The module, since its variables have the names of the directories that they move
from xtl.shared import environment
from xtl_core.system.os import create_private_directory, get_user_id, is_owned_by_user
from xtl_core.utils.paths import absolute_path, directory_size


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

    is_own: Callable[[Path], bool] = lambda path: True
    """Whether something in the directory belongs to it, for a directory that also has other files."""

    variable: str | None = None
    """The environment variable of xtl that moves the directory, if there is one."""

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

    def contents(self) -> list[Path]:
        """
        The files and directories directly in it that belong to it (see :attr:`is_own`), sorted. The list is
        empty if it doesn't exist or can't be read.
        """
        try:
            return sorted(path for path in self.path.iterdir() if self.is_own(path))
        except OSError:
            return []

    def size(self) -> int:
        """The size of all files that belong to it, in bytes. What can't be read is left out."""
        size = 0
        for path in self.contents():
            try:
                info = path.lstat()
            except OSError:
                continue  # e.g. removed in the meantime
            size += directory_size(path) if stat.S_ISDIR(info.st_mode) else info.st_size
        return size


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


# On macOS and Windows, the settings and the state are in one directory, which on Windows also has the cache


def _is_config(path: Path) -> bool:
    """Whether a path is an ``xtl.toml``, or a copy of one that ``xtl.config upgrade`` keeps."""
    return path.name.startswith('xtl.toml')


def _is_state(path: Path) -> bool:
    """Whether a path in the state directory is neither the settings nor the cache."""
    return not _is_config(path) and path != XTL_CACHE_DIR.path


def _is_temporary(path: Path) -> bool:
    """
    Whether a path in the temporary directory is xtl's: all in its own one, but one from ``$XTL_TEMP_DIR`` may have other
    files too. There, these are the job directories of xtl and the scripts that check for programs, but only those of the
    current user.
    """
    if not environment.XTL_TEMP_DIR.is_set:
        return True
    is_named = re.fullmatch(r'xtl[A-Za-z0-9._-]*_[0-9a-f]{32}|xtl-check-.+', path.name) is not None
    return is_named and is_owned_by_user(path)


###############
# Directories #
###############
XTL_CONFIG_DIR = AppDir(
    'XTL_CONFIG_DIR',
    locate=partial(_user_dir, 'config'),
    desc="The user's settings (`xtl.toml`)",
    is_own=_is_config,
)
"""
The user's settings: ``~/.config/xtl`` on Linux, ``~/Library/Application Support/xtl`` on macOS and
``%LOCALAPPDATA%\\xtl`` on Windows. Only one of the places that ``xtl.toml`` is looked for (see
:meth:`XTLSettings.locations() <xtl.config.settings.XTLSettings.locations>`).
"""

XTL_STATE_DIR = AppDir(
    'XTL_STATE_DIR',
    locate=partial(_user_dir, 'state'),
    desc='CLI state and log files, in a subdirectory for each program',
    is_own=_is_state,
)
"""
What the commands keep between runs, in a subdirectory for each program, e.g. ``xtl.saxs``: ``~/.local/state/xtl`` on
Linux, and the same directory as :data:`XTL_CONFIG_DIR` on macOS and Windows.
"""

XTL_CACHE_DIR = AppDir(
    'XTL_CACHE_DIR',
    locate=partial(_user_dir, 'cache'),
    desc='Downloaded files that can be refetched or files that can be regenerated',
)
"""
What xtl can download or make again: ``~/.cache/xtl`` on Linux, ``~/Library/Caches/xtl`` on macOS and
``%LOCALAPPDATA%\\xtl\\Cache`` on Windows.
"""

XTL_TEMP_DIR = AppDir(
    'XTL_TEMP_DIR',
    locate=_temp_dir,
    desc='Temporary files',
    is_own=_is_temporary,
    variable=environment.XTL_TEMP_DIR.name,
)
"""
Temporary files: the directory in ``$XTL_TEMP_DIR`` (see :data:`xtl.shared.environment.XTL_TEMP_DIR`), or else one in the
system's temporary directory (see :func:`tempfile.gettempdir`): ``xtl-<user ID>`` on Linux and macOS, *e.g.*
``/tmp/xtl-1000``, and ``xtl`` on Windows. Create it with :func:`create_temp_dir`. The one in ``$XTL_TEMP_DIR`` may be
shared with other programs, so names in it start with ``xtl`` or the prefix of a job.
"""

DIRECTORIES: tuple[AppDir, ...] = (XTL_CONFIG_DIR, XTL_STATE_DIR, XTL_CACHE_DIR, XTL_TEMP_DIR)
"""All of xtl's directories."""
