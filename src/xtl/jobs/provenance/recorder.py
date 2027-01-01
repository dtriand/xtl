"""
Writes the record of a job while it runs.
"""

from __future__ import annotations

import asyncio
import contextlib
from contextvars import Token
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from xtl_core.utils.paths import path_exists

from .artifacts import ArtifactRef, register_outputs
from .records import RECORD_NAME, ErrorInfo, RunRecord, current_run, environment, new_run_id, now, write_record

if TYPE_CHECKING:
    from xtl.jobs.jobs import Job

__all__ = ['RunRecorder']


class RunRecorder:
    """
    Records one run of a job in its job directory: :meth:`start` writes the record as the run starts, and
    :meth:`finish` completes it. What goes in it comes from the job's ``_provenance_*()`` methods. A record that can't
    be written, or an error in one of these methods, is reported in the job's log, and the job runs all the same.
    """

    def __init__(self, job: Job):
        """
        :param job: The job, which has a job directory.
        """
        self._job = job
        self._logger = job.logger
        self._record: RunRecord | None = None
        # When the record was first written (ns), by the clock of its file system; None if it couldn't be
        self._mtime: int | None = None
        self._token: Token[Optional[str]] | None = None

    async def start(self) -> None:
        """
        Write the record of the run as it starts (``running``, with its inputs). From here until :meth:`finish`, the
        runs that this one starts in the same process take it as their parent.
        """
        job = self._job
        try:
            inputs = await asyncio.to_thread(job._provenance_inputs)
        except Exception as e:
            self._logger.warning('Could not reference the inputs of the job for its record: %s', e)
            inputs = []
        try:
            data = job.serialize()
        except Exception as e:
            # E.g. a class that can't be imported by its path (defined in a function)
            self._logger.warning('Could not serialize the job for its record: %s', e)
            data = None
        self._record = RunRecord(
            run_id=new_run_id(),
            parent_id=current_run.get(),
            kind='step' if job._is_step else 'run',
            slug=job.__class__.__name__,
            status='running',
            started=now(),
            directory=job.directory.resolve(),
            job=data,
            env=environment(),
            inputs=inputs,
        )
        await self._write()
        with contextlib.suppress(OSError):
            self._mtime = (job.directory / RECORD_NAME).stat().st_mtime_ns
        self._token = current_run.set(self._record.run_id)

    async def finish(self, result: Any, error: BaseException | None) -> None:
        """
        Complete the record of the run, if it got as far as having one: its status, the end time, the error and, unless
        the run was cancelled, its outputs, its metrics and the versions of its programs.

        :param result: What the job's ``_execute()`` returned; None if it raised.
        :param error: Why the run failed, or its cancellation; None if it succeeded.
        """
        if self._token is not None:
            current_run.reset(self._token)
            self._token = None
        record = self._record
        if record is None:
            return

        job = self._job
        cancelled = isinstance(error, asyncio.CancelledError)
        if not cancelled:
            # A failed run may have outputs and metrics too, but a hook needn't cope with one
            level = logging.WARNING if error is None else logging.DEBUG
            try:
                record.outputs = await asyncio.to_thread(self._existing_outputs, result, error is not None)
            except Exception as e:
                self._logger.log(level, 'Could not reference the outputs of the job for its record: %s', e)
            try:
                record.metrics = job._provenance_metrics(result)
            except Exception as e:
                self._logger.log(level, 'Could not get the metrics of the job for its record: %s', e)
            try:
                versions = await asyncio.to_thread(job._provenance_versions, result)
                if known := {name: str(version) for name, version in versions.items() if version is not None}:
                    record.env['dependencies'] = known
            except Exception as e:
                self._logger.log(level, 'Could not get the versions of the programs for the record of the job: %s', e)
        record.status = 'succeeded' if error is None else 'cancelled' if cancelled else 'failed'
        record.finished = now()
        record.error = ErrorInfo.from_exception(error) if error is not None else None
        # NB: A cancelled run doesn't wait for a thread
        await self._write(in_thread=not cancelled)
        if not cancelled:
            register_outputs(record)

    def _existing_outputs(self, result: Any, failed: bool) -> list[ArtifactRef]:
        """
        The outputs that the job declares, without the files that don't exist and, if the run failed, those last written
        before it started: an earlier run wrote them, not this one.
        """
        outputs = []
        for output in self._job._provenance_outputs(result):
            if not path_exists(output.path):
                self._logger.debug('Output left out of the record, since it does not exist: %s', output.path)
            elif failed and self._is_older_than_run(output.path):
                self._logger.debug('Output left out of the record, since it is older than the run: %s', output.path)
            else:
                outputs.append(output)
        return outputs

    def _is_older_than_run(self, path: Path) -> bool:
        """
        Whether a file was last written before the run started. Its time is compared with that of the record written
        then, not with this computer's clock, which may differ from that of a file server. Never for directories: their
        time doesn't change with the files further down.
        """
        if self._mtime is None or path.is_dir():
            return False
        return path.stat().st_mtime_ns < self._mtime

    async def _write(self, in_thread: bool = True) -> None:
        """Write the record in the job directory; a record that can't be written is reported."""
        try:
            if in_thread:
                await asyncio.to_thread(write_record, self._record, self._job.directory)
            else:
                write_record(self._record, self._job.directory)
        except Exception as e:
            self._logger.warning('Could not write the record of the job: %s', e)
