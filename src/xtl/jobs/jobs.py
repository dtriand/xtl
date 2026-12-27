import abc
import asyncio
import contextlib
import contextvars
from copy import deepcopy
import logging
from pathlib import Path
import re
import shutil
import time
from typing import (
    Any,
    AsyncIterator,
    ClassVar,
    Generic,
    Optional,
    Type,
    TypeVar,
    TYPE_CHECKING,
    get_args,
    overload,
    Literal,
)

from pydantic import field_validator

if TYPE_CHECKING:
    from xtl.jobs.pools import (
        PoolProtocol,
        PoolType,
        JobPool,
        BasePool,
        SimplePool,
        AsyncPool,
        ThreadedPool,
        MultiprocessPool,
    )
    from xtl.jobs.batchfiles import BatchFile
    from xtl.jobs.shells import ShellType
    from xtl.jobs.sites import ComputeSiteType
    from xtl.jobs.steps import StepSpec, JobContext
    from xtl.jobs.provenance import ArtifactRef, RunRecord

from xtl import settings
from xtl.math.uuid import UUIDFactory
from xtl_core.system.compatibility import OS_POSIX
from xtl_core.utils.imports import import_object, import_path
from xtl_core.utils.mappings import deepmerge
from xtl_core.utils.paths import absolute_path, path_exists
from xtl_core.utils.strings import format_duration
from xtl_core.options import Option, Options
from xtl_core.system.os.permissions import chmod_recursively
from xtl.jobs.exceptions import DependencyError, SubprocessError
from xtl.jobs.batchfiles import BatchFileStatus
from xtl.jobs.config import JobConfig, BatchJobConfig, SteppedJobConfig
from xtl.jobs.dependencies import dependency_name, ensure_dependencies, select_site_and_shell
from xtl.jobs.directories import (
    DirectoryMode,
    RunDirectory,
    check_job_prefix,
    default_job_prefix,
    temporary_directory,
)
from xtl.jobs.logging import (
    NOT_LIVE,
    HandlerConfig,
    JobNameFilter,
    LoggerConfig,
    MissingPlaceholderError,
    get_logger_config,
    pass_through,
)
from xtl.jobs.resources import Resources, get_rc_manager
from xtl.jobs.results import JobResults, BatchResults, SteppedJobResults
from xtl.jobs.shells import GUARD_MESSAGE, GUARD_RETURN_CODE


__all__ = ['Job', 'BatchJob', 'SteppedJob', 'JobData']


uuid = UUIDFactory()

HOUSEKEEPING_LOCK = '__xtl_housekeeping__'
"""Name of the lock of every pool under which its jobs create, delete and set the permissions of their directories,
before and after :meth:`Job._execute`. Not the pool's default lock: a job's own code may hold that one while it runs
another job, whose housekeeping would then wait forever."""


class _DummyLock:
    """
    A dummy lock context manager for job execution outside of a pool.
    """

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


class JobData(Options):
    """
    Serializable data class for transporting job information and configuration.
    """

    job_cls: str = Option(..., desc='Import path of the Job class, e.g. "xtl.foo.bar.MyJob"')

    job_id: str = Option(..., desc='Unique identifier for this job instance')

    config: dict[str, Any] | None = Option(..., desc='Job configuration')

    log_handlers: dict[str, dict[str, Any]] = Option(
        default_factory=dict, desc="Specs of the job's handlers from its pool, by name, as JSON-ready dicts"
    )

    pool_label: str | None = Option(default=None, desc="Label of the job's pool, for the `{pool}` placeholder")

    def get_job_cls(self) -> Type['Job']:
        """
        Dynamically import and return the Job class specified by `job_cls`.
        """
        return import_object(self.job_cls)

    @field_validator('job_cls', mode='before')
    @classmethod
    def validate_job_cls(cls, value: Any) -> str:
        try:
            job_cls = import_object(value)
        except ImportError as exc:
            raise ValueError(f'Invalid `job_cls`: {value!r}') from exc
        if not isinstance(job_cls, type) or not issubclass(job_cls, Job):
            raise TypeError(f'`job_cls` must be a subclass of {Job.__name__}, got {value!r}')
        return value


JobConfigType = TypeVar('JobConfigType', bound=JobConfig)
BatchJobConfigType = TypeVar('BatchJobConfigType', bound=BatchJobConfig)


class Job(abc.ABC, Generic[JobConfigType]):
    # Note that this class variable is updated in __init_subclass__ when the subclass
    #  is defined with a generic parameter, e.g., Job[Config].
    _config_class: ClassVar[Type[JobConfig]] = JobConfig
    """The configuration class for this job type."""

    _logging_level: ClassVar[int] = logging.INFO
    """Default logging level for the loggers of this job type."""

    _job_prefix: ClassVar[str] = 'xtl_job'
    """Start of the names of the directories that are made for this job type: ``<prefix>_run<NN>[_<label>]`` for a run
    directory (see :class:`~xtl.jobs.directories.RunDirectory`), ``<prefix>_<random>`` for a temporary one. By default,
    each class gets one from its package and name (see :func:`~xtl.jobs.directories.default_job_prefix`); one that a
    class sets also holds for the classes that inherit from it."""

    _job_prefix_from_name: ClassVar[bool] = True
    """Whether ``_job_prefix`` follows from the class's name: neither the class nor one it inherits from has set it."""

    _directory_mode: ClassVar[DirectoryMode] = DirectoryMode.NONE
    """Whether the job works without a directory, in a temporary one unless its configuration gives another, or only in
    one that its configuration gives and that is kept (see :class:`~xtl.jobs.directories.DirectoryMode`). The steps of
    a job with a permanent directory (see :meth:`_create_child`) keep theirs too."""

    _provenance: ClassVar[bool] = False
    """Whether the job writes a record of each run (``xtl-run.json``) in its job directory, if it has one (see
    :mod:`xtl.jobs.provenance`). Its steps (see :meth:`_create_child`) write theirs too. The record goes with the
    directory, unless that is permanent (``_directory_mode``)."""

    _resources: ClassVar[Resources | None] = None
    """Maximum resources that the job can use, unless explicitly overriden in `JobConfig`"""

    _dependencies: ClassVar[frozenset[str]] = frozenset()
    """Names of the external programs that the job needs, as in ``settings.dependencies`` (e.g. ``{'atsas'}``)"""

    _programs: ClassVar[frozenset[str] | None] = None
    """The executables of the dependencies that the job runs (e.g. ``{'datcmp'}``); the job doesn't fail if others are
    missing. By default, all that the dependencies provide"""

    def __init__(
        self,
        config: JobConfigType | None = None,
        *,
        job_id: str | None = None,
        logger: 'logging.Logger' = None,
        logger_config: LoggerConfig | None = None,
    ):
        """
        Abstract base class for asynchronous jobs execution.

        :param config: Optional, the configuration of the job, an instance of the job's configuration class (see
            :meth:`configure`). A job without one can be configured later.
        :param job_id: Optional, an identifier for the job, used as given; it must be usable in file names and
            commands (no ``| / \\ : * ? " < >``). If not provided, a random ID is generated. A pool makes sure its
            jobs' IDs are unique; two jobs given the same ID outside a pool share a logger.
        :param logger: Optional, a custom logger for the job. If not provided,
            a logger will be created using the job's :attr:`label` and `logger_config`.
        :param logger_config: Optional, the logging configuration of the job, also
            passed on to its child jobs. If not provided, the default of this job type
            is used.
        :raises ValueError: If `job_id` isn't usable in file names and commands (see :meth:`check_job_id`), or if the
            job needs a permanent directory and `config` gives none.
        """
        self._job_id = self.check_job_id(str(job_id)) if job_id is not None else uuid.random(settings.jobs.job_digits)

        # Attach a logger
        self._logger_config: LoggerConfig = logger_config or self._default_logger_config()
        self._logger = logger or self.get_logger(self.label, logger_config)

        # Job state
        self._is_running = False
        self._is_complete = False
        self._error: BaseException | None = None
        # The job directory and its parents that the run created, deepest first (see `run()`)
        self._created_directories: list[Path] = []
        # The batch files of the job and its steps, which keep their own permissions; one set, shared with the steps,
        #  since a stepped job's directory holds theirs
        self._batch_files: set[Path] = set()

        # The record of the run, if the job records its provenance, and whether the job is a step of another
        self._record: Optional['RunRecord'] = None
        # When the record was first written (ns), by the clock of its file system; None if it couldn't be
        self._record_mtime: int | None = None
        self._is_step = False
        # Whether the job is a step of one that keeps its directory
        self._parent_keeps_directory = False

        # Pool integration
        self._pool: Optional['BasePool'] = None

        # Specs of handlers from the pool, by name, and the pool's label (set by the pool on submission)
        self._log_handlers: dict[str, HandlerConfig] = {}
        self._pool_label: str | None = None
        # Whether the job has said where its log file is, and so also says how it ended
        self._says_how_it_ended = False

        # Initialize config
        self._config: JobConfigType | None = None
        if config is not None:
            self.configure(config)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        # Dependencies and programs as frozensets, whichever collection the class gives them in (a string is one name)
        for attribute in ('_dependencies', '_programs'):
            names = cls.__dict__.get(attribute)
            if names is not None:
                setattr(cls, attribute, frozenset({names} if isinstance(names, str) else names))

        # A mistake in these fails here, not when the job makes its directory
        if '_job_prefix' in cls.__dict__:
            check_job_prefix(cls._job_prefix)
            cls._job_prefix_from_name = False
        elif cls._job_prefix_from_name:
            cls._job_prefix = default_job_prefix(cls)
        cls._directory_mode = DirectoryMode(cls._directory_mode)

        # Check if the class was defined with a generic parameter
        config_class = None
        if hasattr(cls, '__orig_bases__'):
            # Iterate over the base classes
            for base in cls.__orig_bases__:
                # Check if the base class is a generic type, since Job is generic
                if hasattr(base, '__origin__'):
                    # Check if the base class is Job or a subclass of Job (e.g. BatchJob)
                    if issubclass(base.__origin__, Job):
                        # Get the type arguments of the Job generic
                        args = get_args(base)
                        if args and len(args) > 0:
                            # The first argument should be the JobConfig type
                            config_class = args[0]
                            break

        if config_class is not None:
            # Check if the config_class inherits from JobConfig
            if not isinstance(config_class, type) or not issubclass(config_class, JobConfig):
                raise TypeError(
                    f'{JobConfigType.__name__} must be a subclass of '
                    f'{JobConfig.__name__}, '
                    f'got {config_class.__name__ if isinstance(config_class, type) else type(config_class).__name__}'
                )
            # Update the _config_class of the subclass with the new config type
            cls._config_class = config_class
        else:
            # Default to JobConfig if no specific type is provided
            cls._config_class = JobConfig

    @classmethod
    def dependencies(cls) -> frozenset[str]:
        """
        Names of the external programs that this job type needs (``_dependencies``), as in ``settings.dependencies``.
        """
        return cls._dependencies

    @classmethod
    def programs(cls) -> frozenset[str] | None:
        """
        The programs of its dependencies that this job type runs (``_programs``), or None for all that they provide.
        """
        return cls._programs

    def _select_site_and_shell(self) -> tuple['ComputeSiteType', 'ShellType']:
        """
        The compute site and shell that the job's dependencies are checked on: those they set in the settings, or the
        defaults (see :func:`~xtl.jobs.dependencies.select_site_and_shell`).
        """
        return select_site_and_shell(self.dependencies())

    async def _check_dependencies(self) -> None:
        """
        Make sure that the job's dependencies can be found, before it runs (see
        :func:`~xtl.jobs.dependencies.ensure_dependencies`). A dependency is checked once per compute site and shell;
        later checks use the outcome remembered in the settings.

        :raises DependencyError: If a dependency is missing.
        """
        dependencies = self.dependencies()
        if not dependencies or not settings.dependencies.check:
            return
        site, shell = self._select_site_and_shell()
        # NB: A check runs a shell, which mustn't hold up the other jobs of the event loop
        await asyncio.to_thread(ensure_dependencies, dependencies, site, shell, programs=self.programs())

    def configure(self, config: JobConfigType) -> None:
        """
        Configure a job instance.

        :param config: Configuration of the job.
        :raises TypeError: If `config` is not an instance of the expected configuration class for this job type.
        :raises ValueError: If the job needs a permanent directory (``_directory_mode``) and `config` gives none.
        """
        config_class = self.__class__._config_class
        if not isinstance(config, config_class):
            raise TypeError(f'Expected config of type {config_class.__name__}, got {type(config).__name__}')
        self._check_permanent_directory(config)
        self._config = config

    def _check_permanent_directory(self, config: JobConfigType | None) -> None:
        """
        Check that a job that needs a permanent directory gets one.

        :raises ValueError: If `config` gives none.
        """
        if self._directory_mode is DirectoryMode.PERMANENT and (config is None or config.job_directory is None):
            raise ValueError(
                f'{self.__class__.__name__} keeps its output, so its configuration must set `job_directory`: '
                f'a path or a {RunDirectory.__name__}'
            )

    @property
    def config(self) -> JobConfigType | None:
        """
        Get the configuration of the job.
        """
        return self._config

    @property
    def directory(self) -> Path | None:
        """
        The path of the job directory. None if the job has none, or if it's a run directory or a temporary one, which
        get their path when the job starts (see :meth:`claim_directory`).
        """
        cfg = self.config
        if cfg is None or isinstance(cfg.job_directory, RunDirectory):
            return None
        return cfg.job_directory

    async def claim_directory(self) -> Path | None:
        """
        Give the job directory its path, if it has none yet:

        - a run directory is claimed, which creates it (see :meth:`RunDirectory.claim()
          <xtl.jobs.directories.RunDirectory.claim>`); the jobs of a pool claim one at a time;
        - a job that needs a directory and wasn't given one gets a temporary path, which its run creates.

        The path goes in a copy of the configuration, which replaces the job's; the one that the job was given stays as
        it is, for other runs. The name of the directory starts with the job's ``_job_prefix``.

        :meth:`run` does this when the job starts, so there's no need to call it. A run directory that was claimed
        before the run is a path like any other by then, and is kept after it.

        :return: The path of the job directory (see :attr:`directory`).
        :raises OSError: If the directory can't be created.
        """
        self._use_temporary_directory()
        if not self._has_unclaimed_directory:
            return self.directory
        async with self.lock(HOUSEKEEPING_LOCK):
            # NB: Not in a thread, which would go on after a cancellation and leave a directory behind
            directory = self.config.job_directory.claim(self._job_prefix)
        self._set_directory(directory)
        # Without the parents, which are for other runs too
        self._created_directories = [directory]
        self.logger.info('Run directory: %s', directory)
        return directory

    def _use_temporary_directory(self) -> None:
        """
        Give a job that needs a directory, and whose configuration has none, a temporary path, which isn't created yet.

        :raises OSError: If xtl's temporary directory can't be used.
        """
        cfg = self.config
        if self._directory_mode is DirectoryMode.TEMPORARY and cfg is not None and cfg.job_directory is None:
            self._set_directory(temporary_directory(self._job_prefix))

    def _set_directory(self, directory: Path) -> None:
        """Put the path of the job directory in a copy of the configuration, which replaces the job's."""
        # NB: Without validation, which would check all the other options again
        self._config = self.config.model_copy(update={'job_directory': directory})

    @property
    def _has_unclaimed_directory(self) -> bool:
        """Whether the job directory is a run directory that the job has yet to claim."""
        cfg = self.config
        return cfg is not None and isinstance(cfg.job_directory, RunDirectory)

    @property
    def _keeps_directory(self) -> bool:
        """Whether the job directory stays after a successful run: it's permanent, or that of the parent job is."""
        return self._directory_mode is DirectoryMode.PERMANENT or self._parent_keeps_directory

    @property
    def _deletes_directory(self) -> bool:
        """Whether the job deletes its directory after a successful run. One that existed before the job stays."""
        created = self.directory in self._created_directories
        return created and not (self._keeps_directory or settings.jobs.keep_temp)

    @property
    def job_id(self) -> str:
        """
        Get the unique identifier of the job. It can be used as it is in file names and commands.
        """
        return self._job_id

    @staticmethod
    def check_job_id(job_id: str) -> str:
        """
        Check that a job id can be used as it is in file names and commands.

        :param job_id: The job id.
        :raises ValueError: If it is empty, or holds one of ``| / \\ : * ? " < >`` or a control character.
        :return: The job id.
        """
        # Not allowed in file names on Windows, or meaningful to shells
        unsafe = re.compile(r'[|/\\:*?"<>\x00-\x1f]')
        if not job_id or unsafe.search(job_id):
            raise ValueError(
                'Job ids must be usable in file names and commands, without | / \\ : * ? " < > or control characters, '
                f'got {job_id!r}'
            )
        return job_id

    @classmethod
    def label_of(cls, job_id: str) -> str:
        """
        How a job of this class with the id `job_id` is shown: a pool's number, ``<JobClass>-<i>``, as
        ``<JobClass>|<i>`` (like a pool's :attr:`~xtl.jobs.pools.BasePool.label`); any other id as it is.

        :param job_id: The job's id.
        """
        if match := re.fullmatch(rf'{re.escape(cls.__name__)}-([0-9]+)', job_id):
            return f'{cls.__name__}|{match.group(1)}'
        return job_id

    @property
    def label(self) -> str:
        """
        How this job is shown, on screen and in the name of its logger (see :meth:`label_of`). Since an id can't hold
        ``|``, two jobs of different ids never have the same label.
        """
        return self.label_of(self._job_id)

    @property
    def is_running(self) -> bool:
        """
        Check if the job is currently running.
        """
        return self._is_running

    @property
    def is_complete(self) -> bool:
        """
        Check if the job execution has completed.
        """
        return self._is_complete

    @property
    def pool(self) -> Optional['BasePool']:
        """
        Get the job pool associated with this job, if any.
        """
        return self._pool

    @pool.setter
    def pool(self, pool: Optional['BasePool']) -> None:
        from xtl.jobs.pools import PoolProtocol

        # Duck typing to enable attaching of real BasePool subclasses but also ProxyPool in worker threads/processes
        if pool is not None and not isinstance(pool, PoolProtocol):
            raise TypeError(f'`pool` must implement {PoolProtocol.__name__}, got {type(pool).__name__}')
        self._pool = pool

    @overload
    def get_pool(
        self,
        pool_type: "Literal['simple', JobPool.SIMPLE]" = 'simple',
        max_jobs: int | None = 1,
        *,
        resources: Resources | None = None,
        **kwargs,
    ) -> 'contextlib.AbstractAsyncContextManager[SimplePool]': ...

    @overload
    def get_pool(
        self,
        pool_type: "Literal['async', JobPool.ASYNC]",
        max_jobs: int | None = 1,
        *,
        resources: Resources | None = None,
        **kwargs,
    ) -> 'contextlib.AbstractAsyncContextManager[AsyncPool]': ...

    @overload
    def get_pool(
        self,
        pool_type: "Literal['threads', JobPool.THREADS]",
        max_jobs: int | None = 1,
        *,
        resources: Resources | None = None,
        **kwargs,
    ) -> 'contextlib.AbstractAsyncContextManager[ThreadedPool]': ...

    @overload
    def get_pool(
        self,
        pool_type: "Literal['processes', JobPool.PROCESSES]",
        max_jobs: int | None = 1,
        *,
        resources: Resources | None = None,
        **kwargs,
    ) -> 'contextlib.AbstractAsyncContextManager[MultiprocessPool]': ...

    @contextlib.asynccontextmanager
    async def get_pool(
        self,
        pool_type: 'PoolType' = 'simple',
        max_jobs: int | None = 1,
        *,
        resources: Resources | None = None,
        **kwargs,
    ) -> AsyncIterator['BasePool']:
        """
        Open a pool inside this job, its logger under the job's. The pool's share comes from the lease of the pool
        that runs this job, if any (see :meth:`ResourceManager.ceiling() <xtl.jobs.resources.ResourceManager.ceiling>`),
        and the pool waits on entering while other pools hold it.

        :param pool_type: Type of the pool.
        :param max_jobs: The maximum number of concurrent jobs, lowered with a warning to what the pool can be
            granted in its dimension (``jobs``, ``threads`` or ``processes``); None for all of it.
        :param resources: Optional resources to request for the pool, capped to what it can be granted.
        :param kwargs: More arguments for the pool.
        :raises ValueError: If `pool_type` is unknown.
        """
        from xtl.jobs.pools import JobPool

        granted = get_rc_manager().ceiling()
        effective = resources.cap_to(granted) if resources is not None else granted

        # Determine which resource dimension should cap the max_jobs for the pool
        pool = JobPool(pool_type)
        if pool in [JobPool.SIMPLE, JobPool.ASYNC]:
            limit = effective.jobs
            dimension = 'jobs'
        elif pool == JobPool.THREADS:
            limit = effective.threads
            dimension = 'threads'
        elif pool == JobPool.PROCESSES:
            limit = effective.processes
            dimension = 'processes'
        else:
            raise ValueError(f'Unknown pool type: {pool_type}')

        # Warn and cap if over-requested
        pool_cls = pool.get()
        if max_jobs is None:
            max_jobs = limit
        elif max_jobs > limit:
            self.logger.warning(
                'The requested max_jobs=%(max_jobs)d exceeds granted '
                '%(dimension)s=%(limit)d for %(pool_type)s, capping to %(limit)d',
                {'max_jobs': max_jobs, 'dimension': dimension, 'limit': limit, 'pool_type': pool_cls.__name__},
            )
            max_jobs = limit

        # Allocate the appropriate budget
        budget = Resources(jobs=max_jobs, threads=effective.threads, processes=effective.processes)

        # Yield the pool, its logger under this job's
        kwargs.setdefault('parent_logger', self.logger)
        async with pool_cls(max_jobs=max_jobs, resources=budget, **kwargs) as child:
            yield child

    def get_resources(self) -> Resources | None:
        """
        Get the resources associated with this job, if any. The resolution order is as follows (first
        non-``None`` wins):

        1. ``self.config.resources`` - per instance override _via_ ``JobConfig``
        2. ``Job._resources`` - class-level declaration
        3. ``None`` - implies no resource limits

        :returns: A ``Resources`` ceiling, or ``None`` if no resource limit.
        """
        if self._config is not None:
            resources = self._config.resources
            if resources is not None:
                return resources
        return self._resources

    @abc.abstractmethod
    async def _execute(self) -> Any | None:
        """
        The actual task of the job. Needs to be implemented by subclasses.

        :returns: Optional, any data to be included in the JobResults.
        """
        ...

    async def run(self) -> JobResults | None:
        """
        Run the job payload asynchronously. Any exceptions raised during job execution are logged and not raised.

        :raises asyncio.CancelledError: If the job gets cancelled.
        :returns: A JobResults object if the job completed execution (even with errors), or None if the job is
            already running, has completed running or got cancelled by the user.
        """
        if self._is_running:
            self._logger.warning('Job is already running')
            return None

        if self._is_complete:
            self._logger.warning('Job has already completed')
            return None

        result = None
        handlers = []
        run_token = None
        launched = False
        started = time.monotonic()
        claims = self._has_unclaimed_directory
        try:
            self._is_running = True
            if not claims:
                self._use_temporary_directory()
                # Before anything creates them (a file handler makes its file's directory), so that the job knows
                #  which directories it made, and removes only those on success
                self._created_directories = self._missing_directories()
                handlers = self._open_log_handlers()
            # For a job without a configuration, which `configure()` didn't get to check
            self._check_permanent_directory(self.config)
            # A job that can't run leaves no directory behind
            await self._check_dependencies()
            if claims:
                await self.claim_directory()
                # Only now, since a log file may go in the directory
                handlers = self._open_log_handlers()
            elif self._directory_mode is not DirectoryMode.NONE or self._records_provenance:
                self._make_job_directory()
            launched = True
            # The runs that this one starts in this process take it as their parent
            run_token = await self._start_record()
            self._logger.debug('Launching job')
            result = await self._execute()
            self._is_complete = True
            self._logger.debug('Job completed successfully')
        except asyncio.CancelledError as e:
            self._error = e
            if e.args:
                self._logger.warning('Job cancellation requested with reason: %s', e.args[0])
            else:
                self._logger.warning('Job was cancelled')
            raise
        except Exception as e:
            self._error = e
            if isinstance(e, SubprocessError):
                self._logger.error(
                    'Job failed with subprocess error: %s, cmd_args: %s',
                    e.message,
                    repr(e.command),
                    exc_info=settings.jobs.tracebacks,
                )
            else:
                self._logger.error('Job failed due to an exception: %s', str(e), exc_info=settings.jobs.tracebacks)
        finally:
            self._is_running = False

            # For SteppedJobs, check if any of the steps failed
            #  NB: `result` is None if `_execute` raised; anything but a 2-tuple is reported by `SteppedJob.run()`
            if isinstance(self, SteppedJob) and isinstance(result, tuple) and len(result) == 2:
                # SteppedJob._execute returns a tuple (step_results, data)
                result: tuple[dict[str, JobResults | None], dict[str, Any]]
                for i, r in enumerate(result[0].values()):
                    if isinstance(r, JobResults):
                        if not r.success:
                            self._error = r.error

            if self._error:
                self._logger.debug('Job aborted successfully')
            if self._says_how_it_ended:
                self._log_outcome(time.monotonic() - started)

            if run_token is not None:
                from xtl.jobs.provenance import current_run

                current_run.reset(run_token)
            await self._finish_record(result)

            # Close the job's own handlers before its directory is cleaned up (an open file can't be deleted on Windows)
            self._close_log_handlers(handlers)

            if not self._error:
                # Clean files when no errors occurred
                await self._tidy_up()
            elif launched and not isinstance(self._error, asyncio.CancelledError):
                # What a failed run leaves is for others to read too. A cancelled run stops at once, and one that
                #  never got to its directory leaves it alone
                await self._update_permissions()

        results = JobResults(job_id=self._job_id, data=result, error=self._error, job_directory=self.directory)
        results._drop_removed_directories()
        return results

    @property
    def _records_provenance(self) -> bool:
        """Whether this run is recorded: the job records its provenance and has a job directory."""
        return self._provenance and self.directory is not None

    async def _start_record(self) -> 'contextvars.Token | None':
        """
        Write the record of the run as it starts (``running``, with its inputs), if the run is recorded. A record
        that can't be written is reported, and the job runs all the same.

        :return: The token that makes this run the parent of those it starts, for resetting it after the run; None
            if the run isn't recorded.
        """
        if not self._records_provenance:
            return None
        from xtl.jobs import provenance

        try:
            inputs = await asyncio.to_thread(self._provenance_inputs)
        except Exception as e:
            self.logger.warning('Could not reference the inputs of the job for its record: %s', e)
            inputs = []
        try:
            job = self.serialize()
        except Exception as e:
            # E.g. a class that can't be imported by its path (defined in a function)
            self.logger.warning('Could not serialize the job for its record: %s', e)
            job = None
        self._record = provenance.RunRecord(
            run_id=provenance.new_run_id(),
            parent_id=provenance.current_run.get(),
            kind='step' if self._is_step else 'run',
            slug=self.__class__.__name__,
            status='running',
            started=provenance.now(),
            job=job,
            env=provenance.environment(),
            inputs=inputs,
        )
        await self._write_record()
        with contextlib.suppress(OSError):
            self._record_mtime = (self.directory / provenance.RECORD_NAME).stat().st_mtime_ns
        return provenance.current_run.set(self._record.run_id)

    async def _finish_record(self, result: Any) -> None:
        """
        Complete the record of the run, if there is one: its status, the end time, the error and, unless the run was
        cancelled, its outputs, its metrics and the versions of its programs. A record that can't be written is
        reported, and the run's outcome stands.

        :param result: What :meth:`_execute` returned; None if it raised.
        """
        record = self._record
        if record is None:
            return
        from xtl.jobs import provenance

        error = self._error
        cancelled = isinstance(error, asyncio.CancelledError)
        if not cancelled:
            # A failed run may have outputs and metrics too, but a hook needn't cope with one
            level = logging.WARNING if error is None else logging.DEBUG
            try:
                record.outputs = await asyncio.to_thread(self._existing_outputs, result)
            except Exception as e:
                self.logger.log(level, 'Could not reference the outputs of the job for its record: %s', e)
            try:
                record.metrics = self._provenance_metrics(result)
            except Exception as e:
                self.logger.log(level, 'Could not get the metrics of the job for its record: %s', e)
            try:
                versions = await asyncio.to_thread(self._provenance_versions, result)
                if known := {name: str(version) for name, version in versions.items() if version is not None}:
                    record.env['dependencies'] = known
            except Exception as e:
                self.logger.log(level, 'Could not get the versions of the programs for the record of the job: %s', e)
        record.status = 'succeeded' if error is None else 'cancelled' if cancelled else 'failed'
        record.finished = provenance.now()
        record.error = provenance.ErrorInfo.from_exception(error) if error is not None else None
        # NB: A cancelled run doesn't wait for a thread
        await self._write_record(in_thread=not cancelled)
        if not cancelled:
            provenance.register_outputs(record)

    def _existing_outputs(self, result: Any) -> list['ArtifactRef']:
        """
        The outputs that the job declares (see :meth:`_provenance_outputs`), without the files that don't exist and, if
        the run failed, those last written before it started: an earlier run wrote them, not this one.
        """
        outputs = []
        for output in self._provenance_outputs(result):
            if not path_exists(output.path):
                self.logger.debug('Output left out of the record, since it does not exist: %s', output.path)
            elif self._error is not None and self._is_older_than_run(output.path):
                self.logger.debug('Output left out of the record, since it is older than the run: %s', output.path)
            else:
                outputs.append(output)
        return outputs

    def _is_older_than_run(self, path: Path) -> bool:
        """
        Whether a file was last written before the run started. Its time is compared with that of the record written
        then, not with this computer's clock, which may differ from that of a file server. Never for directories: their
        time doesn't change with the files further down.
        """
        if self._record_mtime is None or path.is_dir():
            return False
        return path.stat().st_mtime_ns < self._record_mtime

    async def _write_record(self, in_thread: bool = True) -> None:
        """Write the record of the run in the job directory; a record that can't be written is reported."""
        from xtl.jobs.provenance import write_record

        try:
            if in_thread:
                await asyncio.to_thread(write_record, self._record, self.directory)
            else:
                write_record(self._record, self.directory)
        except Exception as e:
            self.logger.warning('Could not write the record of the job: %s', e)

    def _provenance_inputs(self) -> list['ArtifactRef']:
        """
        The files that the job reads, for its record, before it runs (see :func:`xtl.jobs.provenance.artifact`).
        None by default; called in a thread.
        """
        return []

    def _provenance_outputs(self, result: Any) -> list['ArtifactRef']:
        """
        The files that the job wrote, for its record, after it succeeded or failed, but not after a cancellation (see
        :func:`xtl.jobs.provenance.artifact`). Files that don't exist are left out of the record, and so are, after a
        failure, files older than the run, so there is no need to check. None by default; called in a thread.

        :param result: What :meth:`_execute` returned; None if it raised. An error that this method raises after a
            failure is only logged at the DEBUG level.
        """
        return []

    def _provenance_metrics(self, result: Any) -> dict[str, Any]:
        """
        Scalars that describe the run, for its record, after it succeeded or failed, but not after a cancellation, by
        flat dotted keys (e.g. ``'frames.merged'``). None by default.

        :param result: What :meth:`_execute` returned; None if it raised. An error that this method raises after a
            failure is only logged at the DEBUG level.
        """
        return {}

    def _provenance_versions(self, result: Any) -> dict[str, str | None]:
        """
        The versions of the external programs that the job ran, by name (e.g. ``{'xds': '...'}``), for
        ``env['dependencies']`` in its record; those that are None are left out. Called after the job succeeded or
        failed, but not after a cancellation, since programs often tell their version only in their output. None by
        default; called in a thread.

        :param result: What :meth:`_execute` returned; None if it raised. An error that this method raises after a
            failure is only logged at the DEBUG level.
        """
        return {}

    def _log_handler_specs(self) -> dict[str, HandlerConfig]:
        """
        The specs of this job's own handlers: its pool's, with the ones from its config added, replaced or (with
        None) switched off by name.
        """
        specs = dict(self._log_handlers)
        cfg = self.config
        if cfg is not None:
            for name, spec in cfg.log_handlers.items():
                if spec is None:
                    specs.pop(name, None)
                else:
                    specs[name] = spec
        return specs

    def _open_log_handlers(self) -> list[tuple[logging.Handler, int]]:
        """
        Build this job's own handlers from their specs, with the placeholders filled in, and attach them to its
        logger. The logger is lowered to what the handlers want, if that's lower than its level. The first message says
        where the job's log file is, if it was asked for one.

        :return: The handlers, with the logger's level before, for :meth:`_close_log_handlers`.
        """
        specs = self._log_handler_specs()
        if not specs:
            return []

        job_dir = self.directory
        values = {
            'job_directory': str(job_dir) if job_dir is not None else None,
            'job_id': self.job_id,
            'job_class': self.__class__.__name__,
            'pool': self._pool_label.replace('|', '_') if self._pool_label else None,
        }

        level = self._logger.getEffectiveLevel()
        opened = []
        for name, spec in specs.items():
            try:
                handler = spec.fill(values).get_handler()
            except MissingPlaceholderError as e:
                # E.g. a file in the job's directory, for a job that has none: nothing to warn about
                self._logger.debug('Skipped log handler %r: %s', name, e)
                continue
            except Exception as e:
                self._logger.warning('Skipped log handler %r: %s', name, e)
                continue
            # A handler without a level of its own gets the job's, so that a lower one doesn't widen it
            if handler.level == logging.NOTSET:
                handler.setLevel(level)
            handler.addFilter(JobNameFilter.for_logger(self._logger))
            self._logger.addHandler(handler)
            opened.append(handler)

        previous = self._logger.level
        if opened:
            lowest = min(h.level for h in opened)
            if lowest < level:
                self._logger.setLevel(lowest)
        if not self._is_step:
            self._log_log_file(opened)
        return [(handler, previous) for handler in opened]

    def _log_log_file(self, handlers: list[logging.Handler]) -> None:
        """
        Log where the job's own log file is, and whether it's deleted if the job succeeds. That is for the log of the
        pool, from which :class:`~xtl.shared.cli.log_files.LogFile` reads it, so it isn't shown on live displays. The
        messages of steps are in the file of their parent job.

        :param handlers: The job's own handlers.
        """
        self._says_how_it_ended = True
        file = next((Path(h.baseFilename) for h in handlers if isinstance(h, logging.FileHandler)), None)
        if file is None:
            self._logger.info('Job log: none', extra=NOT_LIVE)
            return
        directory = self.directory
        is_temporary = (
            directory is not None and self._deletes_directory and file.is_relative_to(absolute_path(directory))
        )
        self._logger.info('Job log: %s (%s)', file, 'temporary' if is_temporary else 'permanent', extra=NOT_LIVE)

    def _log_outcome(self, seconds: float) -> None:
        """
        Log how the job ended, for the same readers as :meth:`_log_log_file`. So the log of the pool has it, also when the
        job's own is deleted.

        :param seconds: How long the job ran.
        """
        if self._error is not None and not isinstance(self._error, asyncio.CancelledError):
            outcome = 'failed'
        elif self._error is None and self._is_complete:
            outcome = 'completed'
        else:
            # Cancelled, or Ctrl+C
            outcome = 'stopped'
        self._logger.info('Job finished: %s (%s)', outcome, format_duration(seconds), extra=NOT_LIVE)

    def _close_log_handlers(self, handlers: list[tuple[logging.Handler, int]]) -> None:
        """
        Detach and close the handlers from :meth:`_open_log_handlers`, and put back the logger's level.
        """
        for handler, previous in handlers:
            self._logger.removeHandler(handler)
            with contextlib.suppress(Exception):
                handler.close()
            self._logger.setLevel(previous)

    def _missing_directories(self) -> list[Path]:
        """
        The job directory and those of its parents that don't exist yet, deepest first: what creating the job
        directory makes.
        """
        directory = self.directory
        missing = []
        while directory is not None and not path_exists(directory):
            missing.append(directory)
            parent = directory.parent
            directory = parent if parent != directory else None
        return missing

    def _make_job_directory(self) -> None:
        """
        Create the job directory, with its parents, if it doesn't exist yet. On POSIX systems, the directories that
        this creates get ``settings.jobs.permissions.directories`` (unless ``settings.jobs.permissions.update =
        False``); a directory that existed keeps its own.

        :raises OSError: If it can't be created.
        """
        job_dir = self.directory
        if job_dir is None:
            return
        if not job_dir.is_dir():
            self.logger.debug('Creating job directory: %s', job_dir)
            try:
                job_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.logger.error('Failed to create job directory: %s', job_dir)
                raise

        if not (OS_POSIX and settings.jobs.permissions.update):
            return
        # NB: `chmod()`, since `mkdir(mode=...)` is cut by the umask; deepest first, so that permissions without
        #  `x` for the owner don't lock the job out of the directories below
        mode = settings.jobs.permissions.directories.decimal
        for directory in self._created_directories:
            try:
                directory.chmod(mode)
            except OSError as e:
                self.logger.warning('Failed to set the permissions of %s: %s', directory, e)

    async def _tidy_up(self) -> None:
        """
        Performs a series of housekeeping tasks after job execution:
        1. Deletes the job directory, if the job created it, and the parents that creating it made, if they are
           empty (unless the directory is permanent, that of its parent job is, or ``settings.jobs.keep_temp =
           True``). A directory that existed before the job stays, as do its files.
        2. Updates the permissions of the files and directories that stay (see :meth:`_update_permissions`).
        """
        # Skip when no job_directory was created
        job_dir = self.directory
        if job_dir is None or not job_dir.exists():
            return

        if self._deletes_directory:
            self.logger.debug('Cleaning up job directory: %s', job_dir)
            async with self.lock(HOUSEKEEPING_LOCK):
                shutil.rmtree(job_dir, ignore_errors=True)
                # NB: rmtree goes on past what it can't delete (e.g. a file that is still open on Windows)
                if not job_dir.exists():
                    self._remove_created_parents(job_dir)
            if job_dir.exists():
                self.logger.warning('Job directory %s could not be removed completely', job_dir)
            else:
                self.logger.debug('Job directory cleaned up successfully')
        else:
            if job_dir not in self._created_directories:
                self.logger.debug('Keeping job directory %s, which existed before the job', job_dir)
            await self._update_permissions()

    async def _update_permissions(self) -> None:
        """
        Give the job directory, and all files and directories in it, the permissions in ``settings.jobs.permissions``,
        on POSIX systems (unless ``settings.jobs.permissions.update = False``). The batch files of the job and its
        steps keep their own, so that they can still be executed. Permissions that can't be changed are reported, and
        the run's outcome stands.
        """
        if not (OS_POSIX and settings.jobs.permissions.update):
            return
        job_dir = self.directory
        if job_dir is None or not job_dir.exists():
            return

        try:
            self.logger.debug(
                'Updating permissions (f: %s, d: %s) in job directory: %s',
                settings.jobs.permissions.files.octal,
                settings.jobs.permissions.directories.octal,
                job_dir,
            )
            async with self.lock(HOUSEKEEPING_LOCK):
                chmod_recursively(
                    job_dir,
                    files_permissions=settings.jobs.permissions.files,
                    directories_permissions=settings.jobs.permissions.directories,
                    skip_files=self._batch_files,
                )
            self.logger.debug('Permissions updated successfully')
        except OSError as e:
            self.logger.error(
                'Failed to update permissions in job directory %s due to error: %s',
                job_dir,
                str(e),
                exc_info=settings.jobs.tracebacks,
            )

    def _remove_created_parents(self, job_dir: Path) -> None:
        """
        Remove the parents of the job directory that creating it made, deepest first, as long as they are empty: a
        parent that holds anything else (e.g. another job's directory) stays, and so do the ones above it.
        """
        for parent in self._created_directories:
            if parent == job_dir:
                continue
            try:
                parent.rmdir()
            except OSError:
                self.logger.debug('Keeping %s, which is not empty', parent)
                return

    def lock(self, name: str | None = None) -> Any:
        """
        Context manager to acquire a lock during job execution.

        :param name: Optional name of the lock.
        """
        if self._pool is None:
            # If no pool is set, return a dummy lock that does nothing
            self.logger.debug('No pool to lock; requested a lock outside a pool context manager')
            return _DummyLock()
        # Use the pool's lock
        return self._pool.get_lock(name)

    @property
    def logger(self) -> logging.Logger:
        """
        Get the logger associated with this job.
        """
        return self._logger

    @property
    def logger_config(self) -> LoggerConfig:
        """
        Get the logging configuration of this job, which its child jobs inherit.
        """
        return self._logger_config

    @classmethod
    def _default_logger_config(cls) -> LoggerConfig:
        """
        The default logging configuration of this job type, built from the current settings.
        """
        return get_logger_config(level=cls._logging_level)

    @classmethod
    def get_logger(cls, job_id: str, config: LoggerConfig = None) -> logging.Logger:
        """
        Get or create a logger for the job with the given ID. If `config` is not
        specified, a logger that xtl hasn't configured yet gets the default
        configuration of this job type. If a logger already exists, but a new
        ``config`` is provided, the handlers will get reconfigured.

        :param job_id: Unique identifier of the job.
        :param config: Optional logging configuration.
        """
        # Cast job_id to string
        if not isinstance(job_id, str):
            job_id = str(job_id)

        # Create or fetch logger
        logger = logging.getLogger(job_id)

        if config is not None:
            # If a `config` was passed, configure/reconfigure the logger
            if not isinstance(config, LoggerConfig):
                raise TypeError(f'Expected a {LoggerConfig.__name__} instance, got {type(config).__name__}')
            config.configure(logger)
        else:
            # When no `config` is passed, use the default of this job type
            has_xtl_handlers = any(getattr(h, '_xtl_owned', False) for h in logger.handlers)
            if not has_xtl_handlers:
                cls._default_logger_config().configure(logger)
        return logger

    @overload
    def serialize(self) -> dict[str, Any]: ...

    @overload
    def serialize(self, as_dict: Literal[True]) -> dict[str, Any]: ...

    @overload
    def serialize(self, as_dict: Literal[False]) -> JobData: ...

    def serialize(self, as_dict: bool = True) -> dict[str, Any] | JobData:
        """
        Serialize the job to a dictionary for storage or transmission.

        :param as_dict: If True, serialize the job as a dictionary. If False, return a JobData instance.
        :return: A JobData or a dict instance.
        """
        cfg = self.config
        job_data = JobData(
            job_cls=import_path(self.__class__),
            job_id=self.job_id,
            config=cfg.to_dict() if cfg else None,
            log_handlers={name: spec.to_spec(mode='json') for name, spec in self._log_handlers.items()},
            pool_label=self._pool_label,
        )
        if as_dict:
            return job_data.to_dict()
        return job_data

    @classmethod
    def deserialize(
        cls, data: JobData | dict[str, Any], *, logger: logging.Logger | None = None
    ) -> 'Job[JobConfigType]':
        """
        Deserialize a job from a JobData instance or raw dict. The logging configuration doesn't travel with the job:
        the side that runs it decides where its records go.

        :param data: Job or dict instance.
        :param logger: Optional, the logger of the job, used as is. If not provided, the logger is fetched with
            :meth:`get_logger`, which configures it only if xtl hasn't done so yet.
        :return: A configured Job instance
        """
        if isinstance(data, dict):
            jdata = JobData.from_dict(data)
        elif isinstance(data, JobData):
            jdata = data
        else:
            raise TypeError(f'Expected a {JobData.__name__} instance or dict, got {type(data).__name__}')

        job_cls = jdata.get_job_cls()
        config_cls = job_cls._config_class
        config = config_cls.from_dict(jdata.config) if jdata.config else None

        job = job_cls(config, job_id=jdata.job_id, logger=logger or job_cls.get_logger(job_cls.label_of(jdata.job_id)))
        job._log_handlers = {name: HandlerConfig.from_spec(spec) for name, spec in jdata.log_handlers.items()}
        job._pool_label = jdata.pool_label
        return job

    def _create_child(
        self,
        job_cls: type['Job'],
        config: JobConfig,
        *,
        suffix: str | int,
        logger_config: LoggerConfig | None = None,
        inherit_pool: bool = True,
    ) -> 'Job':
        """
        Spawn a child Job that inherits the configuration from the current Job.

        The child's logger is a child of this job's logger (``<parent logger>.<suffix>``). It has no handlers of its
        own and propagates its records to this job's logger, so they reach the same handlers, wherever the job runs.
        A child of a job that keeps its directory (``_directory_mode``) or records its provenance (``_provenance``) does
        the same, and its record says it's a step.

        :param job_cls: Job class to spawn.
        :param config: Configuration to use for the child job.
        :param suffix: Suffix to use for the child job ID.
        :param logger_config: Optional logging configuration for the child job, instead of using this job's handlers.
        :param inherit_pool: Whether the child job should inherit the current pool.
        :returns: The spawned child Job instance.
        """
        child_id = f'{self.job_id}.{suffix}'

        # Create the child's logger under this job's logger
        child_logger = self.logger.getChild(str(suffix))
        if logger_config is not None:
            logger_config.configure(child_logger)
        else:
            # No handlers of its own (other than foreign ones); inherit the level and propagate to the parent
            pass_through(child_logger)

        # Spawn child job
        # NB: The child remembers its override or, since it uses this job's handlers, this job's config
        child = job_cls(
            config, job_id=child_id, logger=child_logger, logger_config=logger_config or self._logger_config
        )
        # NB: Not the parent's mode, with which a child that needs no directory would create one
        child._parent_keeps_directory = self._keeps_directory
        # NB: An instance attribute, over the child class's own
        child._provenance = child._provenance or self._provenance
        child._is_step = True
        child._batch_files = self._batch_files

        # Optionally propagate pool
        if inherit_pool:
            pool: PoolProtocol | None = self._pool
            if pool is None:
                self.logger.debug('No pool to propagate to child job: %s', child_id)
            else:
                self.logger.debug('Propagating pool %s to child job: %s', pool.pool_id, child_id)
                child.pool = pool

        return child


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


class SteppedJob(Job[SteppedJobConfig], Generic[JobConfigType]):
    """
    This is a concrete implementation of a Job with multiple sequential steps. Any subclasses need to define their own
    ``_steps`` class variable with a tuple of ``StepSpec`` that specify the list of steps. Any other Job can be used as
    a step, including BatchJob and SteppedJob.

    The steps' directories go in the job's own. Its ``_directory_mode`` is the most demanding of its steps', unless the
    class sets another: none if no step needs a directory, a temporary one for batch jobs, and a permanent one, which
    the configuration must give, if a step needs that.
    """

    _steps: ClassVar[tuple['StepSpec', ...]] = ()

    _directory_mode_from_steps: ClassVar[bool] = True
    """Whether ``_directory_mode`` follows from the steps: neither the class nor one it inherits from has set it."""

    def __init_subclass__(cls, **kwargs):
        # NB: Before `Job` puts the mode in every class
        sets_mode = '_directory_mode' in cls.__dict__
        super().__init_subclass__(**kwargs)
        if sets_mode:
            cls._directory_mode_from_steps = False
        elif cls._directory_mode_from_steps:
            # The steps' directories go in the job directory, so it's needed as much as the most demanding of theirs
            modes = [spec.job_cls._directory_mode for spec in cls._steps]
            cls._directory_mode = max(modes, key=list(DirectoryMode).index, default=DirectoryMode.NONE)
        # Steps are looked up, overridden and reported by name
        names = [spec.name for spec in cls._steps]
        if duplicates := sorted({name for name in names if names.count(name) > 1}):
            raise ValueError(f'Duplicate step names in {cls.__name__}._steps: {", ".join(duplicates)}')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._progress: tuple[dict[str, JobResults | None], dict[str, Any]] = ({}, {})
        """The results and data of the steps so far, kept if a step's hook raises"""

    @classmethod
    def dependencies(cls) -> frozenset[str]:
        """
        Names of the external programs that this job type needs: its own (``_dependencies``) and those of its steps,
        and of their steps, without building their configurations. The job checks them before its first step, on the
        compute site and in the shell that they set in the settings, or the defaults; a step whose configuration picks
        another site or shell checks them again when it starts.
        """
        names = set(cls._dependencies)
        for spec in cls._steps:
            names |= spec.job_cls.dependencies()
        return frozenset(names)

    @classmethod
    def programs(cls) -> frozenset[str] | None:
        """
        The programs that this job type runs: its own (``_programs``) and those of its steps, or None if it and its
        steps have no dependencies.
        """
        if not cls.dependencies():
            return None
        programs = set()
        for names, some in (
            (cls._dependencies, cls._programs),
            *((spec.job_cls.dependencies(), spec.job_cls.programs()) for spec in cls._steps),
        ):
            if some is None:
                # All that its dependencies provide
                some = {exe for dep in settings.dependencies.resolve(names) for exe in dep.provides}
            programs |= some
        return frozenset(programs)

    def configure(self, config: SteppedJobConfig) -> None:
        """
        Configure a stepped job instance, checking its step overrides (``config.steps``): each key must name one of
        the job's steps, and each override must be a dict of options of that step's configuration class. Values are
        checked when the step's configuration is built, together with its defaults.

        :param config: Configuration of the job.
        :raises TypeError: If `config` is not of the expected class, or a step's override isn't a dict.
        :raises ValueError: If an override names an unknown step, or an unknown option of a step.
        """
        super().configure(config)
        specs = {spec.name: spec for spec in self._steps}
        for name, overrides in config.steps.items():
            spec = specs.get(name)
            if spec is None:
                raise ValueError(
                    f'Unknown step {name!r} in `steps`; the steps of {self.__class__.__name__} are: '
                    f'{", ".join(specs) or "none"}'
                )
            if not isinstance(overrides, dict):
                raise TypeError(f'The override of step {name!r} must be a dict, got {type(overrides).__name__}')
            fields = spec.config_cls.model_fields
            known = set(fields) | {field.alias for field in fields.values() if field.alias}
            if unknown := sorted(set(overrides) - known):
                raise ValueError(
                    f'Unknown options for step {name!r} ({spec.config_cls.__name__}): {", ".join(unknown)}'
                )

    def _get_step_config(self, step_name: str, ctx: 'JobContext') -> JobConfig | BatchJobConfig:
        # Check for configuration
        parent_config = self.config
        if not parent_config:
            raise ValueError('Job is not configured.')

        # Iterate over _steps and get the spec with matching name
        spec = next((s for s in self._steps if s.name == step_name), None)
        if spec is None:
            raise ValueError(f'Unknown job step: {step_name}')

        # Deep copy defaults to prevent mutation
        defaults = deepcopy(spec.defaults)

        # Compute dynamic defaults
        self.logger.debug('Determining dynamic defaults')
        dynamic_defaults = spec.dynamic_defaults(ctx)

        # Deep copy the overrides from the configuration
        overrides = deepcopy(parent_config.steps.get(spec.name, {}))

        # Prepare the payload, by overriding defaults
        payload = deepmerge(deepmerge(defaults, dynamic_defaults), overrides)

        # Return JobConfig instance
        return spec.config_cls(**payload)

    async def _execute(self) -> tuple[dict[str, JobResults | None], dict[str, Any]]:
        from xtl.jobs.steps import JobContext

        # Initialize a JobContext to pass to steps for sharing state and results
        ctx = JobContext(parent=self)
        step_results: dict[str, JobResults | None] = ctx.results  # Passing the dicts from ctx by reference
        shared_data: dict[str, Any] = ctx.data  #  for type checking reasons
        self._progress = (step_results, shared_data)

        # Execute steps sequentially
        for i, spec in enumerate(self._steps, start=1):
            # Check whether to skip current step
            if spec.condition(ctx):
                self.logger.info(
                    'Executing step %(i)d/%(n)d: %(step)s', {'i': i, 'n': len(self._steps), 'step': spec.name}
                )
                self.logger.debug('Preparing %(config_cls)s', {'config_cls': spec.config_cls.__name__})
            else:
                self.logger.info(
                    'Skipping step %(i)d/%(n)d: %(step)s', {'i': i, 'n': len(self._steps), 'step': spec.name}
                )
                continue

            # Get the config for the current step, merging defaults and dynamic defaults from the StepSpec with any
            #  overrides from the JobConfig
            step_config = self._get_step_config(spec.name, ctx=ctx)

            # Propagate parent's job directory, if it has one
            if self.directory is not None:
                step_config.job_directory = self.directory / f'{i}_{spec.name}'

            self.logger.debug('Preparing %(job_cls)s', {'job_cls': spec.job_cls.__name__})

            # Create preconfigured job
            job = self._create_child(job_cls=spec.job_cls, config=step_config, suffix=i)

            # Run the job step
            self.logger.debug('Running %(job_cls)s', {'job_cls': spec.job_cls.__name__})
            ctx.step = job  # set the current step in the context
            results = await job.run()

            # Check for errors and abort if the step failed
            if results and not results.success:
                self.logger.error('Aborting job due to an error in step: %(step)s', {'step': spec.name})
                step_results[spec.name] = results
                return step_results, shared_data

            # Apply post-processing if specified in the StepSpec
            if spec.post_processor is not None:
                self.logger.debug('Post-processing results for step: %(step)s', {'step': spec.name})
                shared_data |= spec.post_processor(results, ctx)

            # Store results in the context for access by subsequent steps
            step_results[spec.name] = results
            ctx.step = None  # clear the current step from the context
            self.logger.debug(
                'Step %(i)d/%(n)d completed: %(step)s', {'i': i, 'n': len(self._steps), 'step': spec.name}
            )

        self.logger.info('All steps completed')
        return step_results, shared_data

    async def run(self) -> SteppedJobResults | None:
        base_results = await super().run()
        if base_results is None:
            return None

        # Extract steps and context data from base_results
        raw = base_results.data
        if raw is None and base_results.error is not None:
            # `_execute` raised (e.g. a step's condition, defaults or post-processor, or a bad option value): keep
            #  the steps done so far
            raw = self._progress
        if not (isinstance(raw, tuple) and len(raw) == 2):
            raise TypeError(
                f'{self.__class__.__name__}._execute() must return a 2-tuple (steps, data), got {type(raw).__name__!r}'
            )
        steps: dict[str, JobResults] = raw[0]
        data: dict[str, Any] = raw[1]

        # Cast the results to SteppedJobResults
        stepped_results = SteppedJobResults(
            job_id=base_results.job_id,
            steps=steps,
            data=data,
            error=base_results.error,
            job_directory=base_results.job_directory,
        )
        # A step may have kept its directory, which then went with this job's
        stepped_results._drop_removed_directories()

        # Check for errors in any of the steps and set the overall error if any step failed
        for step in stepped_results.steps.values():
            if step.error:
                stepped_results.error = step.error
                break

        return stepped_results
