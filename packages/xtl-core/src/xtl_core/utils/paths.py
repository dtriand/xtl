"""
Helpers for paths. The checks (:func:`path_exists`, :func:`path_is_file`, :func:`path_is_dir`) return ``False`` for any
path that can't be checked, on every version of Python; use them for paths from users.
"""

import os
from pathlib import Path, PurePosixPath

from xtl_core.system.compatibility.py313 import path_exists, path_is_dir, path_is_file

__all__ = ['absolute_path', 'path_exists', 'path_is_dir', 'path_is_file']


def absolute_path(path: str | os.PathLike, *, keep_posix: bool = False) -> Path:
    """
    The absolute path, without ``..`` in it. Unlike :meth:`pathlib.Path.resolve`, it keeps symbolic links.

    :param path: The path; a relative one starts at the current directory.
    :param keep_posix: Leave a path that starts with ``/`` as it is on Windows too, where it would get a drive: for
        paths that may be on another computer.
    """
    path = Path(path)
    if keep_posix and not path.is_absolute() and PurePosixPath(path.as_posix()).is_absolute():
        return path
    return Path(os.path.abspath(path))
