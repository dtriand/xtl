"""
Helpers for paths. The checks (:func:`path_exists`, :func:`path_is_file`, :func:`path_is_dir`) return ``False`` for any
path that can't be checked, on every version of Python; use them for paths from users.
"""

from collections.abc import Iterable
import os
from pathlib import Path, PurePosixPath
import stat

from xtl_core.system.compatibility.py313 import path_exists, path_is_dir, path_is_file

__all__ = [
    'absolute_path',
    'directory_size',
    'expand_path',
    'has_extension',
    'keep_latest',
    'last_changed',
    'path_exists',
    'path_is_dir',
    'path_is_file',
    'shorten_path',
]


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


def expand_path(path: str | os.PathLike) -> Path:
    """
    A path with its environment variables and ``~`` expanded. Variables that aren't set stay as they are.

    :param path: The path, e.g. ``'$HOME/data'`` or ``'~/data'``.
    """
    return Path(os.path.expandvars(path)).expanduser()


def shorten_path(path: str | os.PathLike, directory: str | os.PathLike | None = None) -> Path:
    """
    A path for messages: relative to a directory if it is within it, otherwise as it is.

    :param path: The path.
    :param directory: The directory (default: the current one).
    """
    path = Path(path)
    try:
        return path.relative_to(Path.cwd() if directory is None else directory)
    except ValueError:
        return path


def has_extension(path: str | os.PathLike, *extensions: str) -> bool:
    """
    Whether a file name ends in one of the extensions, in upper or lower case. An extension can have several parts:
    ``a.cbf.gz`` ends in ``.cbf.gz``, and also in ``.gz``. A name that is only the extension, e.g. ``.gz``, has none.

    :param path: The path.
    :param extensions: The extensions, e.g. ``'.cbf.gz'``; the first dot can be left out.
    """
    name = Path(path).name.lower()
    endings = (f'.{extension.lower().removeprefix(".")}' for extension in extensions)
    return any(name.endswith(ending) and name != ending for ending in endings)


def keep_latest(paths: Iterable[str | os.PathLike], number: int) -> None:
    """
    Delete all files but those that were changed last. Files that are gone already, or that can't be deleted, are
    skipped.

    :param paths: The files.
    :param number: How many to keep.
    """
    times = []
    for path in paths:
        try:
            times.append((os.stat(path).st_mtime_ns, os.fspath(path)))
        except OSError:
            continue  # e.g. removed in the meantime
    for _, path in sorted(times, reverse=True)[number:]:
        try:
            os.unlink(path)
        except OSError:
            continue


def last_changed(path: str | os.PathLike) -> float:
    """
    When a file was changed last, in seconds since the epoch. A directory was changed when the newest thing in it, at any
    depth, was. Symbolic links aren't followed, and what can't be read in a directory is left out.

    :param path: The file or directory.
    :raises OSError: If it doesn't exist or can't be read.
    """
    info = os.lstat(path)
    newest = info.st_mtime
    if stat.S_ISDIR(info.st_mode):
        for root, directories, files in os.walk(path):
            for name in (*directories, *files):
                try:
                    newest = max(newest, os.lstat(os.path.join(root, name)).st_mtime)
                except OSError:
                    continue  # e.g. removed in the meantime
    return newest


def directory_size(directory: str | os.PathLike) -> int:
    """
    The size of all files in a directory and those below it, in bytes. Symbolic links aren't followed, and what can't be
    read is left out.

    :param directory: The directory.
    """
    size = 0
    for root, _, files in os.walk(directory):
        for file in files:
            try:
                size += os.lstat(os.path.join(root, file)).st_size
            except OSError:
                continue  # e.g. removed in the meantime
    return size
