from __future__ import annotations

import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Iterable, NoReturn, Optional, TypeAlias

from xtl import settings
from xtl_core.options import Option, Options
from xtl_core.options.validators import cast_as_temp_dir_if_none
from xtl_core.system.compatibility import OS_POSIX
from xtl_core.system.compatibility.py313 import path_exists


__all__ = ['RunDirectory', 'JobDirectoryType', 'cast_as_job_directory']


logger = logging.getLogger(__name__)


_NAME = r'^[A-Za-z0-9._-]*[A-Za-z0-9_-]$'
"""What a job name or a label may look like: safe in a path on any system (Windows drops a dot at the end)."""

_MAX_ATTEMPTS = 100
"""How often :meth:`RunDirectory.claim` tries, so that a directory that can't be claimed doesn't hang the job."""


class RunDirectory(Options):
    """
    A numbered directory for one run of a job, next to those of other runs: ``<parent>/xtl_<job>_run<NN>[_<label>]``,
    e.g. ``xtl_autoproc_run02_p21``. It has no path until :meth:`claim` creates it, so it isn't a path itself.
    """

    parent: Path = Option(desc='Directory that holds the directories of the runs')
    job: str = Option(regex=_NAME, desc='Name of the job in the name of the directory')
    label: Optional[str] = Option(
        default=None,
        regex=_NAME,
        desc='Label at the end of the name of the directory: letters, digits, `.`, `_` and `-`',
    )

    def claim(self) -> Path:
        """
        Create the directory of a new run, with its parents. Its number is one above the highest that this job has in
        the parent directory, whatever the labels. Each call makes a directory of its own, also when several threads,
        processes or computers claim at once.

        On POSIX systems, the directories that this creates get ``settings.jobs.permissions.directories`` (unless
        ``settings.jobs.permissions.update = False``); parents that existed keep their own.

        :return: The path of the directory.
        :raises OSError: If the directory can't be created.
        """
        # Deepest first
        new_parents = [p for p in (self.parent, *self.parent.parents) if not path_exists(p)]
        self.parent.mkdir(parents=True, exist_ok=True)
        # NB: Update permissions from the start, so that the directory is never open to more users than it should be
        update = OS_POSIX and settings.jobs.permissions.update
        mode = settings.jobs.permissions.directories.decimal if update else 0o777
        taken = 0
        for attempt in range(_MAX_ATTEMPTS):
            number = max([taken, *self._runs().values()]) + 1
            directory = self.parent / self._name(number)
            try:
                # NB: Creating a directory is atomic, also on network disks, so only one run gets this name
                directory.mkdir(mode=mode)
            except FileExistsError:
                # Another run was faster. The listing of a network disk may not show it yet, hence `taken`
                taken = number
                continue

            # A run with another label may have got the same number at the same time. Whoever sees the other gives way,
            #  so that at most one of them keeps the number
            if not any(n == number for name, n in self._runs().items() if name != directory.name):
                if update:
                    self._set_permissions([directory, *new_parents], mode)
                return directory
            directory.rmdir()
            # Random sleep, so that the two don't meet again; longer with every attempt, for many runs at once
            time.sleep(random.uniform(0, min(0.01 * 2**attempt, 0.5)))
        raise FileExistsError(f'Could not claim a run directory for {self.job!r} in {self.parent}')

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

    def _name(self, number: int) -> str:
        """The name of the directory with a run number."""
        name = f'xtl_{self.job}_run{number:02d}'
        return f'{name}_{self.label}' if self.label else name

    def _runs(self) -> dict[str, int]:
        """The names in the parent directory that belong to runs of this job, with any label, and their numbers."""
        pattern = re.compile(rf'xtl_{re.escape(self.job)}_run([0-9]+)(?:_.*)?')
        matches = (pattern.fullmatch(name) for name in os.listdir(self.parent))
        return {match.group(): int(match.group(1)) for match in matches if match}


JobDirectoryType: TypeAlias = Path | RunDirectory | None
"""The ``job_directory`` of a configuration: a path, a run directory that the job claims, or None."""


def cast_as_job_directory(value: Any, prefix: str = 'xtl_') -> Path | RunDirectory:
    """
    Cast the ``job_directory`` of a configuration that always needs one: None to a new path in the temporary directory
    (see :func:`~xtl_core.options.validators.cast_as_temp_dir_if_none`), a dict (a serialized :class:`RunDirectory`)
    to a run directory, and anything else to a path. A run directory is left as it is.

    :param value: The value of the option.
    :param prefix: Prefix of the name of the temporary directory.
    """
    if isinstance(value, RunDirectory):
        return value
    if isinstance(value, dict):
        return RunDirectory.from_dict(value)
    return cast_as_temp_dir_if_none(value, prefix=prefix)
