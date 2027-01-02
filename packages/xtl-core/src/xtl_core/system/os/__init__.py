"""
Information about the operating system and the user, what belongs to them, and file permissions (from
:mod:`xtl_core.system.os.permissions`).
"""

import os
from pathlib import Path
import platform
import stat
from typing import NamedTuple

from xtl_core.system.compatibility import OS_LINUX, OS_MACOS, OS_WINDOWS
from xtl_core.system.os.permissions import (
    FileType,
    FilePermissionsBit,
    FilePermissions,
    get_permissions_in_decimal,
    chmod_recursively,
)


__all__ = [
    'CPU_CORES',
    'OSInfo',
    'get_os_info',
    'get_hostname',
    'get_username',
    'get_user_id',
    'is_owned_by_user',
    'create_private_directory',
    'FileType',
    'FilePermissionsBit',
    'FilePermissions',
    'get_permissions_in_decimal',
    'chmod_recursively',
]


CPU_CORES: int = os.cpu_count() or 1
"""Number of CPU cores available on the system, used for parallel job execution (1 if
it can't be determined)."""


class OSInfo(NamedTuple):
    """
    An operating system. As text, it's both: ``Ubuntu 24.04``.
    """

    name: str
    """Its name, *e.g.* ``Windows``, ``macOS`` or, for Linux, that of the distribution"""

    version: str
    """Its version, *e.g.* ``24.04``. Empty for a distribution that has none"""

    def __str__(self) -> str:
        return f'{self.name} {self.version}'.rstrip()


def get_os_info() -> OSInfo:
    """
    The name and version of the operating system that the program runs on.
    """
    if OS_WINDOWS:
        from xtl_core.system.compatibility import _windows

        return OSInfo('Windows', _windows.get_version())
    if OS_MACOS:
        return OSInfo('macOS', platform.mac_ver()[0])
    if OS_LINUX:
        import distro

        return OSInfo(distro.name() or 'Linux', distro.version())
    return OSInfo(platform.system(), platform.release())


def get_hostname() -> str:
    """
    The name of the computer in its network.
    """
    import socket

    # Not `platform.node()`, which takes ~50 ms on Windows
    return socket.gethostname()


def get_username() -> str | None:
    """
    The name of the user that the program runs as, or None if there is none, *e.g.* in some containers. It's for
    messages and records: it comes from the environment (``LOGNAME``, ``USER``, ...) if that has one. To tell users
    apart, use :func:`get_user_id` or :func:`is_owned_by_user`.
    """
    import getpass

    try:
        return getpass.getuser()
    except Exception:
        # The type depends on the system and the version of Python
        return None


def get_user_id() -> int | None:
    """
    The number of the user that the program runs as, or None on Windows, which has none.
    """
    if OS_WINDOWS:
        return None
    return os.getuid()  # pyright: ignore[reportAttributeAccessIssue]  (for editors on Windows)


def is_owned_by_user(path: str | os.PathLike) -> bool:
    """
    Whether a file or directory belongs to the user that the program runs as. For a symbolic link, this is about the link
    itself. On Windows, what a program creates that was started as administrator belongs to all administrators, so it
    only counts in such a program.

    :param path: The path. One that doesn't exist, or can't be checked, belongs to nobody.
    """
    try:
        if OS_WINDOWS:
            from xtl_core.system.compatibility import _windows

            return _windows.get_owner(path) in _windows.get_user_sids()
        return os.lstat(path).st_uid == get_user_id()
    except OSError:
        return False


def create_private_directory(path: str | os.PathLike) -> Path:
    """
    Create a directory that only the current user has access to, with its parents, or check that one that exists is safe
    to use. This is for places where any user can create it first, such as ``/tmp``.

    On Windows, a new directory has the permissions of the one that it's in, and whether others can write to it isn't
    checked, only whose it is. There, it may also belong to the administrators, *e.g.* because the user once ran the
    program as one.

    :param path: The path of the directory.
    :return: The path.
    :raises PermissionError: If it belongs to another user, if others can write to it, or if it's a link.
    :raises OSError: If it can't be created.
    """
    path = Path(path)
    # NB: Another user could have made a link to a directory of ours, so what counts is the link, not where it leads
    if OS_WINDOWS:
        from xtl_core.system.compatibility import _windows

        # NB: Not with 0o700, for which newer versions of Python only let the owner in. For a directory that an
        #  administrator created, that locks out the same user without these rights
        path.mkdir(parents=True, exist_ok=True)
        is_link = _windows.is_link(path)
        is_trusted = is_owned_by_user(path) or _windows.get_owner(path) in _windows.ADMINISTRATORS
        is_open = False  # not checked
    else:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        mode = path.lstat().st_mode
        is_link = stat.S_ISLNK(mode)
        is_trusted = is_owned_by_user(path)
        is_open = bool(mode & (stat.S_IWGRP | stat.S_IWOTH))

    if is_link:
        problem = 'it is a link'
    elif not is_trusted:
        problem = 'it belongs to another user'
    elif is_open:
        problem = 'other users can write to it'
    else:
        return path
    raise PermissionError(f'Directory {path} is not safe to use: {problem}')
