from __future__ import annotations

import logging
import os
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, NoReturn, Optional, TypeAlias

from xtl import settings
from xtl_core.options import Option, Options
from xtl.shared.directories import create_temp_dir
from xtl_core.system.compatibility import OS_POSIX
from xtl_core.system.compatibility.py310 import StrEnum
from xtl_core.system.compatibility.py313 import path_exists
from xtl_core.utils.strings import change_case


__all__ = [
    'DirectoryMode',
    'RunDirectory',
    'JobDirectoryType',
    'check_job_prefix',
    'default_job_prefix',
    'temporary_directory',
]


logger = logging.getLogger(__name__)


_NAME = r'[A-Za-z0-9._-]*[A-Za-z0-9_-]'
"""What a job prefix or a label may look like: safe in a path on any system (Windows drops a dot at the end)."""

_MAX_ATTEMPTS = 100
"""How often :meth:`RunDirectory.claim` tries, so that a directory that can't be claimed doesn't hang the job."""


class DirectoryMode(StrEnum):
    """What a type of job needs its job directory for (``Job._directory_mode``), from the least to the most demanding."""

    NONE = 'none'
    """The job works without a directory. One that its configuration gives isn't created up front, and is deleted after
    a successful run if the run created it."""

    TEMPORARY = 'temporary'
    """The job works in a directory, a temporary one unless its configuration gives another. It's deleted after a
    successful run if the run created it."""

    PERMANENT = 'permanent'
    """The job's output is worth keeping: its configuration must give a directory, which is never deleted."""


def check_job_prefix(prefix: str) -> str:
    """
    Check that a prefix can start the name of a job directory.

    :param prefix: The prefix.
    :raises ValueError: If it has anything but letters, digits, ``.``, ``_`` and ``-``, or a dot at the end.
    :return: The prefix.
    """
    if not re.fullmatch(_NAME, prefix):
        raise ValueError(
            f'Job prefixes may have letters, digits, `.`, `_` and `-`, and no dot at the end, got {prefix!r}'
        )
    return prefix


def default_job_prefix(job_cls: type) -> str:
    """
    The prefix of a job class that sets none: ``<package>_<name>``, with the package that the class is defined in, and
    the name of the class in snake case, without ``Job`` at the end. E.g. ``xtl_saxs_compare`` for ``SAXSCompareJob`` in
    ``xtl.scattering.jobs.compare``. A class of a script has no package, and gets its name only.

    :param job_cls: The job class.
    """
    package = job_cls.__module__.split('.')[0]
    # NB: A script's module has another name in the worker processes of a pool
    if package in ('__main__', '__mp_main__'):
        package = ''
    name = change_case(job_cls.__name__.removesuffix('Job') or 'Job', 'snake')
    # Python allows more in names than a directory should have, e.g. accents
    parts = (re.sub(r'[^A-Za-z0-9_]', '', part).strip('_') for part in (package, name))
    return '_'.join(part for part in parts if part) or 'job'


def temporary_directory(prefix: str) -> Path:
    """
    A new path in xtl's temporary directory (:data:`~xtl.shared.directories.XTL_TEMP_DIR`), ``<prefix>_<random>``. It
    isn't created: the job does that when it runs. The temporary directory itself is, and stays for other jobs.

    :param prefix: Start of the name, the ``_job_prefix`` of the job.
    :raises OSError: If the temporary directory can't be created, or isn't safe to use.
    """
    return create_temp_dir() / f'{prefix}_{uuid.uuid4().hex}'


class RunDirectory(Options):
    """
    A numbered directory for one run of a job, next to those of other runs: ``<parent>/<prefix>_run<NN>[_<label>]``,
    e.g. ``xtl_autoproc_run02_p21``. The prefix is that of the job that claims it (``_job_prefix``). It has no path
    until :meth:`claim` creates it, so it isn't a path itself.
    """

    parent: Path = Option(desc='Directory that holds the directories of the runs')
    label: Optional[str] = Option(
        default=None,
        regex=f'^{_NAME}$',
        desc='Label at the end of the name of the directory: letters, digits, `.`, `_` and `-`',
    )

    def claim(self, prefix: str) -> Path:
        """
        Create the directory of a new run, with its parents. Its number is one above the highest that this prefix has in
        the parent directory, whatever the labels. Each call makes a directory of its own, also when several threads,
        processes or computers claim at once.

        On POSIX systems, the directories that this creates get ``settings.jobs.permissions.directories`` (unless
        ``settings.jobs.permissions.update = False``); parents that existed keep their own.

        :param prefix: Start of the name of the directory, the ``_job_prefix`` of the job.
        :return: The path of the directory.
        :raises OSError: If the directory can't be created.
        :raises ValueError: If the prefix can't be used in the name of a directory.
        """
        check_job_prefix(prefix)
        # Deepest first
        new_parents = [p for p in (self.parent, *self.parent.parents) if not path_exists(p)]
        self.parent.mkdir(parents=True, exist_ok=True)
        # NB: Update permissions from the start, so that the directory is never open to more users than it should be
        update = OS_POSIX and settings.jobs.permissions.update
        mode = settings.jobs.permissions.directories.decimal if update else 0o777
        taken = 0
        for attempt in range(_MAX_ATTEMPTS):
            number = max([taken, *self._runs(prefix).values()]) + 1
            directory = self.parent / self._name(prefix, number)
            try:
                # NB: Creating a directory is atomic, also on network disks, so only one run gets this name
                directory.mkdir(mode=mode)
            except FileExistsError:
                # Another run was faster. The listing of a network disk may not show it yet, hence `taken`
                taken = number
                continue

            # A run with another label may have got the same number at the same time. Whoever sees the other gives way,
            #  so that at most one of them keeps the number
            if not any(n == number for name, n in self._runs(prefix).items() if name != directory.name):
                if update:
                    self._set_permissions([directory, *new_parents], mode)
                return directory
            directory.rmdir()
            # Random sleep, so that the two don't meet again; longer with every attempt, for many runs at once
            time.sleep(random.uniform(0, min(0.01 * 2**attempt, 0.5)))
        raise FileExistsError(f'Could not claim a run directory for {prefix!r} in {self.parent}')

    def __truediv__(self, other: Any) -> NoReturn:
        """
        Not supported, for code that takes this for the path of a directory.

        :raises TypeError: Always.
        """
        raise TypeError(
            f'Cannot join {str(other)!r} to a {type(self).__name__}: it has no path until it is claimed. '
            f'Use the `directory` of the job, or the `job_directory` of its results'
        )

    @staticmethod
    def _set_permissions(directories: Iterable[Path], mode: int) -> None:
        """
        Set the permissions of new directories; one that can't be changed is reported. This is needed after
        ``mkdir(mode=...)`` too, whose permissions are cut by the umask.
        """
        for directory in directories:
            try:
                directory.chmod(mode)
            except OSError as e:
                logger.warning('Failed to set the permissions of %s: %s', directory, e)

    def _name(self, prefix: str, number: int) -> str:
        """The name of the directory with a run number."""
        name = f'{prefix}_run{number:02d}'
        return f'{name}_{self.label}' if self.label else name

    def _runs(self, prefix: str) -> dict[str, int]:
        """The names in the parent directory that belong to runs with this prefix, with any label, and their numbers."""
        pattern = re.compile(rf'{re.escape(prefix)}_run([0-9]+)(?:_.*)?')
        matches = (pattern.fullmatch(name) for name in os.listdir(self.parent))
        return {match.group(): int(match.group(1)) for match in matches if match}


JobDirectoryType: TypeAlias = Path | RunDirectory | None
"""The ``job_directory`` of a configuration: a path, a run directory that the job claims, or None."""
