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

from xtl.jobs.exceptions import JobFailedError
from xtl_core.utils.paths import path_exists

from .artifacts import ArtifactRef, artifact, register_outputs
from .records import RECORD_NAME, ErrorInfo, RunRecord, current_run, environment, new_run_id, now, write_record
from .runs import SUMMARY_NAME, JobRun

if TYPE_CHECKING:
    from xtl.jobs.jobs import Job

    from .runs import JobSummary, Outcome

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
        self._summary: JobSummary | None = None
        self._is_summarized = False

    @property
    def summary(self) -> JobSummary | None:
        """The summary of the run; None if the job has none, or if it couldn't or shouldn't be read."""
        return self._summary

    async def start(self) -> None:
        """
        Write the record of the run as it starts (``running``, with its inputs), and delete the summary of an earlier
        run in the same directory. From here until :meth:`finish`, the runs that this one starts in the same process
        take it as their parent.
        """
        job = self._job
        try:
            (job.directory / SUMMARY_NAME).unlink(missing_ok=True)
        except OSError as e:
            self._logger.warning('Could not delete the summary of an earlier run: %s', e)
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

    async def summarize(self) -> JobFailedError | None:
        """
        Read the summary of a run that succeeded, if the job has one (``Job._summary``), and log what is missing if the
        results are only partial. A summary that can't be read is reported, and the run has succeeded all the same.

        :return: Why the run failed after all, by the outcome in the summary; None if it didn't.
        """
        outcome = await self._read_summary(logging.WARNING)
        if outcome is None or outcome.status == 'complete':
            return None
        if outcome.status == 'partial':
            self._logger.warning('The results of the job are partial: %s', outcome.text or 'no reason given')
            return None
        error = JobFailedError(outcome.text or 'The job gave no usable results')
        self._logger.error('Job failed: %s', error)
        return error

    async def finish(self, result: Any, error: BaseException | None) -> None:
        """
        Complete the record of the run, if it got as far as having one: its status, the end time, the error and, unless
        the run was cancelled, its outputs, its metrics and the versions of its programs. Also saves the summary, and
        adds what it says to the record; what the job's own ``_provenance_*()`` methods give has priority.

        If the run failed before :meth:`summarize`, the summary is read here, but not if the directory existed before
        the run, since it may hold the output of an earlier one.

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
            if error is not None and not self._is_summarized and job.directory in job._created_directories:
                await self._read_summary(level)
            if self._summary is not None:
                await self._add_summary(level, failed=error is not None)
        record.status = 'succeeded' if error is None else 'cancelled' if cancelled else 'failed'
        record.finished = now()
        record.error = ErrorInfo.from_exception(error) if error is not None else None
        # NB: A cancelled run doesn't wait for a thread
        await self._write(in_thread=not cancelled)
        if not cancelled:
            register_outputs(record)

    async def _read_summary(self, level: int) -> Outcome | None:
        """
        Read the summary of the run, if the job has one.

        :param level: The level at which an error is logged.
        :return: The outcome in the summary; None if there is none.
        """
        self._is_summarized = True
        job = self._job
        if job._summary is None:
            return None
        try:
            # NB: Reads files, which mustn't hold up the other jobs of the event loop
            summary = await asyncio.to_thread(job._summary.from_run, JobRun(job.directory, self._record, job))
            outcome = summary.get_outcome()
        except Exception as e:
            self._logger.log(level, 'Could not summarize the results of the job: %s', e)
            return None
        self._summary = summary
        return outcome

    async def _add_summary(self, level: int, failed: bool) -> None:
        """
        Save the summary in the job directory, and add what it says to the record.

        :param level: The level at which an error is logged.
        :param failed: Whether the run failed.
        """
        summary, record = self._summary, self._record
        files = {}
        try:
            path = self._job.directory / SUMMARY_NAME
            files['results'] = await asyncio.to_thread(summary.to_json, path, overwrite=True)
        except Exception as e:
            self._logger.log(level, 'Could not save the summary of the job: %s', e)
        try:
            record.metrics = summary.get_metrics() | {'outcome': summary.get_outcome().status} | record.metrics
            if versions := summary.get_versions() | record.env.get('dependencies', {}):
                record.env['dependencies'] = versions
            roles = {output.role for output in record.outputs}
            files = {role: path for role, path in (summary.get_files() | files).items() if role not in roles}
            record.outputs += await asyncio.to_thread(self._existing_files, files, failed)
        except Exception as e:
            self._logger.log(level, 'Could not add the summary of the job to its record: %s', e)

    def _existing_files(self, files: dict[str, Path], failed: bool) -> list[ArtifactRef]:
        """References to files by their role, without those that :meth:`_without_missing` leaves out."""
        return self._without_missing([artifact(path, role) for role, path in files.items()], failed)

    def _existing_outputs(self, result: Any, failed: bool) -> list[ArtifactRef]:
        """The outputs that the job declares, without those that :meth:`_without_missing` leaves out."""
        return self._without_missing(self._job._provenance_outputs(result), failed)

    def _without_missing(self, declared: list[ArtifactRef], failed: bool) -> list[ArtifactRef]:
        """
        Outputs without the files that don't exist and, if the run failed, those last written before it started: an
        earlier run wrote them, not this one.
        """
        outputs = []
        for output in declared:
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
