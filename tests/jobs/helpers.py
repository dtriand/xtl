"""
Pools and jobs shared by the tests of :mod:`xtl.jobs`.

Jobs are defined at module level, so that worker processes can import them. Don't import ``tests.conftest`` here: it
recreates a directory when it's imported, which fails when several workers do so at once.
"""

import asyncio
import time
from pathlib import Path
from typing import Callable

from xtl.jobs.config import JobConfig
from xtl.jobs.directories import DirectoryMode, RunDirectory
from xtl.jobs.jobs import Job
from xtl.jobs.pools import AsyncPool, MultiprocessPool, SimplePool, ThreadedPool

POOLS = [SimplePool, AsyncPool, ThreadedPool, MultiprocessPool]
WORKER_POOLS = [ThreadedPool, MultiprocessPool]


async def until(condition: Callable[[], bool], timeout: float = 20) -> None:
    """Wait until `condition()` is true; fail after `timeout` seconds (a process pool takes a while to start)."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        await asyncio.sleep(0.02)


def claim(run_directory: RunDirectory) -> Path:
    """Claim a run directory in a worker process."""
    return run_directory.claim('xtl_test')


class KeepsDirectory(Job[JobConfig]):
    """Writes a file in its directory, which it keeps, and returns the path that its configuration has by then."""

    _job_prefix = 'xtl_test'
    _directory_mode = DirectoryMode.PERMANENT

    async def _execute(self):
        (self.directory / 'output.txt').write_text(self.job_id)
        return self.config.job_directory


class FailsAfterClaim(KeepsDirectory):
    """Writes its file, then fails; it wouldn't keep its directory if it succeeded."""

    _directory_mode = DirectoryMode.TEMPORARY

    async def _execute(self):
        await super()._execute()
        raise ValueError('boom')


class Talker(Job[JobConfig]):
    """Logs one record per level and returns its id."""

    async def _execute(self):
        self.logger.debug('debug from %s', self.job_id)
        self.logger.info('info from %s', self.job_id)
        self.logger.warning('warning from %s', self.job_id)
        return self.job_id


class Failing(Job[JobConfig]):
    async def _execute(self):
        raise ValueError('boom')


class Sleeper(Job[JobConfig]):
    """Runs long enough to be cancelled."""

    async def _execute(self):
        await asyncio.sleep(2)


class SlowToStop(Job[JobConfig]):
    """Takes a while to stop when it is cancelled, as external programs do."""

    started = 0

    async def _execute(self):
        type(self).started += 1
        try:
            await asyncio.sleep(20)
        finally:
            await asyncio.sleep(0.3)


class Naps(Job[JobConfig]):
    """Returns its id; a job whose id starts with `slow` takes longer."""

    async def _execute(self):
        await asyncio.sleep(0.2 if self.job_id.startswith('slow') else 0.01)
        return self.job_id
