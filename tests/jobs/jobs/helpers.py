"""
Jobs shared by the tests of :mod:`xtl.jobs.jobs`, and what their loggers say.
"""

import logging

from xtl.jobs.config import JobConfig, SteppedJobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.jobs import Job
from xtl_core.options import Option


class Records(logging.Handler):
    """Collects the records of a job's logger."""

    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self, level: int = logging.NOTSET) -> list[str]:
        return [r.getMessage() for r in self.records if r.levelno >= level]


def recorded(job: Job) -> Records:
    """Replace the handlers of a job's logger with one that collects its records, down to DEBUG."""
    records = Records()
    job.logger.handlers[:] = [records]
    job.logger.setLevel(logging.DEBUG)
    return records


def run_stepped(job_cls, steps=None, job_directory=None):
    job = job_cls(job_id=job_cls.__name__)
    job.configure(SteppedJobConfig(steps=steps or {}, job_directory=job_directory))
    return job.run()


class ValueConfig(JobConfig):
    value: int = Option(default=0, desc='Returned by the job')
    should_fail: bool = Option(default=False, desc='Raise instead')
    tags: list[str] = Option(default_factory=list, desc='Returned by the job')


class ReturnsValue(Job[ValueConfig]):
    async def _execute(self):
        if self.config.should_fail:
            raise ValueError('Job execution failed')
        return self.config.value


class SeesDirectory(Job[JobConfig]):
    """Works in its directory, as batch jobs do: returns whether it existed while the job ran, writes a file in it
    and, if asked, one next to it."""

    _directory_mode = DirectoryMode.TEMPORARY
    beside: str | None = None

    async def _execute(self):
        directory = self.config.job_directory
        exists = directory.is_dir()
        (directory / 'output.txt').write_text('done')
        if self.beside:
            (directory.parent / self.beside).write_text('another job')
        return exists


class LooksForDirectory(Job[JobConfig]):
    """Doesn't work in its directory: returns whether it existed while the job ran."""

    async def _execute(self):
        return self.config.job_directory.exists()
