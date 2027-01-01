"""
Jobs that run a batch file.
"""

import asyncio
from typing import TYPE_CHECKING, Any, Generic, Optional, TypeVar

from xtl.jobs.batchfiles import BatchFileStatus
from xtl.jobs.config import BatchJobConfig
from xtl.jobs.dependencies import dependency_name
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.exceptions import DependencyError, SubprocessError
from xtl.jobs.jobs.base import Job
from xtl.jobs.results import BatchResults
from xtl.jobs.shells import GUARD_MESSAGE, GUARD_RETURN_CODE

if TYPE_CHECKING:
    from xtl.jobs.batchfiles import BatchFile
    from xtl.jobs.provenance import ArtifactRef
    from xtl.jobs.shells import ShellType
    from xtl.jobs.sites import ComputeSiteType


__all__ = ['BatchJob']


BatchJobConfigType = TypeVar('BatchJobConfigType', bound=BatchJobConfig)


class BatchJob(Job[BatchJobConfig], Generic[BatchJobConfigType]):
    """
    This is a concrete implementation of Job for executing batch files. Batch files can be customized based on the
    underlying operating system and get dynamically rendered using the provided BatchJobConfig and context.

    The batch file and its logs go in the job directory, a temporary one unless the configuration gives another.
    """

    _directory_mode = DirectoryMode.TEMPORARY

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._config: BatchJobConfig | None
        self._batch: Optional[BatchFile] = None

    @property
    def config(self) -> BatchJobConfig | None:
        """
        Get the configuration of the batch job.
        """
        return self._config

    def _select_site_and_shell(self) -> tuple['ComputeSiteType', 'ShellType']:
        """
        The compute site and shell that run the batch file, from the configuration and the job's dependencies (see
        :meth:`~xtl.jobs.config.BatchJobConfig.select_site_and_shell`).
        """
        if self.config is None:
            return super()._select_site_and_shell()
        return self.config.select_site_and_shell(self.dependencies())

    async def _execute(self) -> Any | None:
        # Check if batch configuration is available
        cfg = self.config
        if not cfg:
            raise ValueError('Job is not configured.')

        # The directory itself is created by `run()`
        job_dir = self.directory
        if not job_dir:
            raise ValueError('Job configuration does not specify `job_directory`')

        # Create batch file, on the compute site and in the shell that its dependencies were checked on
        self.logger.debug('Creating batch file in %s', job_dir)
        site, shell = self._select_site_and_shell()
        batch = cfg.get_batch(
            context=self.context,
            dependencies=self.dependencies(),
            compute_site=site,
            shell=shell,
            programs=self.programs(),
        )
        batch.logger = self.logger  # the compute site reports to this job
        self._batch = batch

        # Save batch file
        self._batch_files.add(batch.file)
        try:
            batch.save(update_permissions=True)
            self.logger.debug('Batch file created: %s', batch.file)
        except OSError as e:
            self.logger.error('Failed to save batch file: %s', batch.file)
            raise e

        # Make sure log files exist
        try:
            cfg.stdout.touch(exist_ok=True)
            cfg.stderr.touch(exist_ok=True)
            self.logger.debug('Log files initialized: stdout=%s, stderr=%s', cfg.stdout, cfg.stderr)
        except OSError as e:
            self.logger.error('Failed to create log files: stdout=%s, stderr=%s', cfg.stdout, cfg.stderr)
            raise e

        # Execute the batch file
        try:
            await batch.execute(stdout=cfg.stdout, stderr=cfg.stderr, batch_args=cfg.arguments)
        except asyncio.CancelledError as e:
            # A local site stops the batch itself when it's cancelled; a batch that still runs is stopped here
            if batch.status == BatchFileStatus.RUNNING:
                await batch.cancel()
            raise e

        # Handle result
        process = batch.process
        if process is None:
            raise RuntimeError('Batch execution finished without a process')
        rc = process.returncode
        if rc is None:
            raise RuntimeError('Batch execution finished without a return code')
        # NB: A program may write in any encoding, which mustn't fail the job; the log files keep the bytes as they were
        results = BatchResults(
            stdout=cfg.stdout.read_text(encoding='utf-8', errors='replace'),
            stderr=cfg.stderr.read_text(encoding='utf-8', errors='replace'),
            return_code=rc,
        )

        self._check_guards(results)
        self._check_results(results)
        self.logger.debug('Batch execution completed successfully')

        return results

    def _check_guards(self, results: BatchResults) -> None:
        """
        Fail the job if a guard line ended the batch file, before any of its commands ran (see
        :meth:`~xtl.jobs.shells.BaseShell.get_guard_command`). A guard is told by its message too, since a program can
        return the same code for its own reasons.

        :param results: The return code and output of the batch file.
        :raises DependencyError: If an executable of the job's dependencies wasn't found.
        """
        if results.return_code != GUARD_RETURN_CODE:
            return
        lines = {line.strip() for line in results.stderr.splitlines()}
        for dependency in self._batch.dependencies:
            for executable in sorted(dependency.provides):
                if GUARD_MESSAGE.format(executable=executable) in lines:
                    name = dependency_name(dependency)
                    raise DependencyError(
                        f'Executable {executable} not found by {self._batch.file} (required for {name})',
                        dependencies=(name,),
                    )

    def _check_results(self, results: BatchResults) -> None:
        """
        Decide whether the batch file succeeded, once it has ended by itself: the job fails with what this raises. By
        default, any return code but 0 is a failure. Override it for a program whose return code says something else.
        It isn't called if an executable of the job's dependencies wasn't found; the job has failed by then.

        :param results: The return code and output of the batch file.
        :raises SubprocessError: If the batch file failed.
        """
        if results.return_code != 0:
            raise SubprocessError(
                f'Batch execution of {self._batch.file} failed with return code {results.return_code}',
                command=(self._batch.file, *self.config.arguments),
            )

    @property
    def context(self) -> dict:
        """
        Get the context for rendering batch file templates: the configuration's
        :meth:`~xtl.jobs.config.BatchJobConfig.get_context`.
        """
        cfg = self.config
        if not cfg:
            raise ValueError('Job is not configured.')
        return cfg.get_context()

    def _provenance_outputs(self, result: Any) -> list['ArtifactRef']:
        """The batch file and its standard output and error, for the job's record."""
        from xtl.jobs.provenance import artifact

        cfg = self.config
        batch = [artifact(self._batch.file, 'batch')] if self._batch is not None else []
        return batch + [artifact(cfg.stdout, 'stdout'), artifact(cfg.stderr, 'stderr')]
