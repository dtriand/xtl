from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xtl_core.system.compatibility.py310 import StrEnum
from xtl_core.system.compatibility.py313 import path_exists

if TYPE_CHECKING:
    from xtl.jobs.provenance import JobSummary

__all__ = ['JobStatus', 'JobResults', 'SteppedJobResults', 'BatchResults']


class JobStatus(StrEnum):
    """
    Where a job submitted to a pool stands. The pool sets it, in the process that opened the pool, the same way in every
    pool type.
    """

    SUBMITTED = 'submitted'
    """Submitted, not launched yet"""
    QUEUED = 'queued'
    """Launched, waiting for a slot"""
    RUNNING = 'running'
    """Has a slot: running in the pool's event loop, or handed to a worker thread or process"""
    DONE = 'done'
    """Finished without an error"""
    FAILED = 'failed'
    """Finished with an error, or the pool failed to run it"""
    CANCELLED = 'cancelled'
    """Cancelled while running or waiting; in a thread or process pool, stopped by the time the pool exits"""

    @property
    def is_finished(self) -> bool:
        """
        Whether the job has stopped for the pool: done, failed or cancelled.
        """
        return self in (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED)


@dataclass
class JobResults:
    """
    Dataclass to hold the results of a single job.
    """

    job_id: str
    """The unique identifier of the job."""

    data: Any | None = None
    """Optional data returned by the job."""

    error: Any | None = None
    """Error that occurred during job execution, if any."""

    job_directory: Path | None = None
    """The directory of the job after it ran, e.g. the run directory that it claimed. None if there is none: the job had
    no directory, never got to create it, or removed it on success."""

    summary: 'JobSummary | None' = None
    """The summary of the results, if the job has one (``Job._summary``) and it could be read."""

    @property
    def success(self) -> bool:
        """
        Whether the job completed successfully without errors.
        """
        return self.error is None

    def _drop_removed_directories(self) -> None:
        """Set ``job_directory`` to None if the directory doesn't exist."""
        if self.job_directory is not None and not path_exists(self.job_directory):
            self.job_directory = None


@dataclass(frozen=True)
class BatchResults:
    """
    Dataclass to hold the results of a batch file execution.
    """

    stdout: str
    """Standard output captured from the batch execution, read as UTF-8; other bytes are replaced with ``\ufffd``."""

    stderr: str
    """Standard error captured from the batch execution, read like ``stdout``."""

    return_code: int
    """Return code from the batch execution."""


@dataclass
class SteppedJobResults(JobResults):
    """
    Dataclass to hold the results of a stepped job, which includes results and data from all steps.
    """

    steps: dict[str, JobResults] = field(default_factory=dict)
    """A dictionary mapping step names to their results."""

    def _drop_removed_directories(self) -> None:
        """As for any job, and for the steps: their directories go with the one of the stepped job."""
        super()._drop_removed_directories()
        for step in self.steps.values():
            if step is not None:
                step._drop_removed_directories()
