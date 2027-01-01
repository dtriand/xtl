"""
Where ``xtl.toml`` can be, and its values as they are in the file, neither checked nor upgraded. This is for code that
runs before :mod:`xtl.config.settings`, or without it, since that takes long to load; everything else uses
``xtl.settings``. Nothing here creates a file.
"""

from collections.abc import Callable, Container
import copy
from dataclasses import dataclass
from functools import lru_cache
import itertools
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from xtl.shared.directories import XTL_CONFIG_DIR
from xtl.shared.environment import XTL_CONFIG

if TYPE_CHECKING:
    from xtl.config.settings import XTLSettings

logger = logging.getLogger(__name__)

CONFIG_NAME = 'xtl.toml'
"""Name of the file, except for the one in ``$XTL_CONFIG``"""

GLOBAL_CONFIG: Path = (Path(__file__).parent.parent / CONFIG_NAME).absolute()
"""
Path to the global configuration file, typically located in the XTL installation directory.

:meta hide-value:
"""


@dataclass(frozen=True)
class ConfigFileInfo:
    """
    A candidate location for the ``xtl.toml`` configuration file.
    """

    name: Literal['env', 'local', 'user', 'global']
    path: Path
    creatable: bool

    @property
    def exists(self) -> bool:
        return self.path.is_file()


def get_locations() -> list[ConfigFileInfo]:
    """
    Candidate config file locations in lookup order: ``XTL_CONFIG``, local, user and global. Computed on every call, so
    that changes to the environment or the working directory are picked up.

    :return: The locations, whether the files exist or not.
    """
    locations = []

    # Environment variable (if set)
    env_path = XTL_CONFIG.value
    if env_path is not None:
        if env_path.is_dir():
            logger.warning('Ignoring XTL_CONFIG, it points to a directory: %(path)s', {'path': env_path})
        else:
            locations.append(ConfigFileInfo(name='env', path=env_path, creatable=True))

    # Local config (never create automatically)
    locations.append(ConfigFileInfo(name='local', path=Path.cwd() / CONFIG_NAME, creatable=False))

    # User config (platform-dependent)
    locations.append(ConfigFileInfo(name='user', path=XTL_CONFIG_DIR.path / CONFIG_NAME, creatable=True))

    # Global config (installation directory)
    locations.append(ConfigFileInfo(name='global', path=GLOBAL_CONFIG, creatable=True))

    return locations


def get_active(locations: list[ConfigFileInfo] | None = None) -> ConfigFileInfo | None:
    """
    The config file that is used: the first one that exists. Whether it can be read isn't checked.

    :param locations: Candidate locations, from :func:`get_locations` (default: computed now).
    :return: The file, or None if there is none.
    """
    if locations is None:
        locations = get_locations()
    return next((location for location in locations if location.exists), None)


def free_backup_path(path: Path) -> Path:
    """
    Where a backup of a file can go without replacing an older one: ``xtl.toml.bak``, ``xtl.toml.bak.1`` and so on.

    :param path: The file.
    """
    names = itertools.chain([f'{path.name}.bak'], (f'{path.name}.bak.{i}' for i in itertools.count(1)))
    # Also not a broken link
    return next(backup for backup in map(path.with_name, names) if not backup.exists() and not backup.is_symlink())


def read_values(path: Path) -> dict[str, Any]:
    """
    The values in a config file.

    :param path: The file.
    :raises OSError: If the file can't be read.
    :raises ValueError: If it isn't valid TOML.
    """
    # A copy, since the parsed values are kept
    return copy.deepcopy(_parse(path.read_text(encoding='utf-8')))


@lru_cache(maxsize=1)
def _parse(text: str) -> dict[str, Any]:
    """
    The values in the text of a config file. They are kept, since the log of a command and its console both need them,
    and parsing takes much longer than reading the file.
    """
    import tomlkit

    return tomlkit.parse(text).unwrap()


def read_active_values() -> dict[str, Any]:
    """
    The values in the config file that is used. Empty if there is none, or if it can't be read.
    """
    config = get_active()
    if config is None:
        return {}
    try:
        return read_values(config.path)
    except (OSError, ValueError):
        return {}


class _Values:
    """
    Stands in for the settings: its attributes are the values in a config file.
    """

    def __init__(self, values: Any):
        self._values = values

    def __getattr__(self, name: str) -> '_Values':
        return _Values(self._values.get(name) if isinstance(self._values, dict) else None)


def get_flag(values: dict[str, Any], field: 'Callable[[XTLSettings], bool]', default: bool) -> bool:
    """
    A setting that is true or false. The field is given as code instead of its name, so that editors and type checkers
    know it, but the settings aren't loaded.

    :param values: The values in a config file, from :func:`read_values`.
    :param field: Returns the field of the settings, *e.g.* ``lambda settings: settings.cli.cmd_logs``.
    :param default: What it is if the file doesn't have it, or has something else than true or false.
    """
    value = field(cast('XTLSettings', _Values(values)))
    value = value._values if isinstance(value, _Values) else value
    return value if isinstance(value, bool) else default


def get_choice(
    values: dict[str, Any], field: 'Callable[[XTLSettings], str]', choices: Container[str], default: str
) -> str:
    """
    A setting that is one of a few words, without loading the settings (see :func:`get_flag`).

    :param values: The values in a config file, from :func:`read_values`.
    :param field: Returns the field of the settings, *e.g.* ``lambda settings: settings.cli.terminal.style``.
    :param choices: The words that it can be.
    :param default: What it is if the file doesn't have it, or has something else than one of the choices.
    """
    value = field(cast('XTLSettings', _Values(values)))
    value = value._values if isinstance(value, _Values) else value
    return value if isinstance(value, str) and value in choices else default
