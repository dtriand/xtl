"""
Jobs made of steps, which are jobs themselves.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, ClassVar, Generic, Optional

from pydantic import model_validator

from xtl import settings
from xtl.jobs.config import BatchJobConfig, JobConfig, SteppedJobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.jobs.base import Job, JobConfigType
from xtl.jobs.jobs.batch import BatchJob
from xtl.jobs.results import JobResults, SteppedJobResults
from xtl_core.options import Option, Options
from xtl_core.utils.mappings import deepmerge


__all__ = ['JobContext', 'StepSpec', 'SteppedJob']


class StepSpec(Options):
    model_config = Options.model_config | {'frozen': True}

    name: str = Option(..., desc='Name of the step')
    desc: Optional[str] = Option(default=None, desc='Optional description of the step')
    job_cls: type[Job | BatchJob] = Option(
        ..., desc='Class of the job to execute for this step. Must be a subclass of Job.'
    )
    config_cls: type[JobConfig | BatchJobConfig] = Option(
        ..., desc='Class of the configuration for this step. Must be a subclass of JobConfig.'
    )
    defaults: dict[str, Any] = Option(
        default_factory=dict,
        desc='Default values for the step configuration. Keys should match the fields of the config class.',
    )
    dynamic_defaults: Callable[[JobContext], dict[str, Any]] = Option(
        default_factory=lambda: lambda ctx: {},
        desc='A function that takes the JobContext and returns a dictionary of dynamic default values for the '
        'step configuration. This can be used to set defaults based on the results of previous steps.',
    )
    condition: Callable[[JobContext], bool] = Option(
        default_factory=lambda: lambda ctx: True,
        desc='A function that takes the JobContext and returns a boolean indicating whether or not to execute '
        'the current step.',
    )
    post_processor: Optional[Callable[[JobResults | None, JobContext], dict[str, Any]]] = Option(
        default=None,
        desc='An optional function that takes the JobContext and the result of the step, and can modify the '
        'results before being stored to the JobContext.',
    )

    @model_validator(mode='after')
    def _check_config_cls(self):
        # Otherwise the step fails only when it starts, after the steps before it have run
        expected = self.job_cls._config_class
        if not issubclass(self.config_cls, expected):
            raise ValueError(
                f'Step {self.name!r}: config_cls must be a subclass of {expected.__name__}, the configuration of '
                f'{self.job_cls.__name__}, got {self.config_cls.__name__}'
            )
        return self

    def __repr__(self):
        return (
            f'{StepSpec.__name__}<{self.job_cls.__name__}[{self.config_cls.__name__}]>(name={self.name!r}, '
            f'defaults={self.defaults!r}, dynamic_defaults={self.dynamic_defaults!r}, '
            f'post_processor={self.post_processor!r})'
        )

    def __rich_repr__(self):
        yield f'<{self.job_cls.__name__}[{self.config_cls.__name__}]>'
        yield 'name', self.name
        yield 'desc', self.desc
        yield 'defaults', self.defaults
        yield 'dynamic_defaults', self.dynamic_defaults
        yield 'post_processor', self.post_processor


class JobContext(Options):
    parent: Job = Option(
        ..., desc='The parent job that is executing the steps. This can be used to access shared resources or state.'
    )
    step: Optional[Job | BatchJob] = Option(
        default=None,
        desc='The current step job being executed. This will be set when a step is running, and can be used to '
        'access the step configuration or other attributes.',
    )
    results: dict[str, Any] = Option(
        default_factory=dict,
        desc='A dictionary to store results from each step. Steps can read and write to this dictionary to share data.',
    )
    data: dict[str, Any] = Option(
        default_factory=dict, desc='A dictionary to store any additional data or state that may be shared across steps.'
    )


class SteppedJob(Job[SteppedJobConfig], Generic[JobConfigType]):
    """
    This is a concrete implementation of a Job with multiple sequential steps. Any subclasses need to define their own
    ``_steps`` class variable with a tuple of ``StepSpec`` that specify the list of steps. Any other Job can be used as
    a step, including BatchJob and SteppedJob.

    The steps' directories go in the job's own. Its ``_directory_mode`` is the most demanding of its steps', unless the
    class sets another: none if no step needs a directory, a temporary one for batch jobs, and a permanent one, which
    the configuration must give, if a step needs that.
    """

    _steps: ClassVar[tuple[StepSpec, ...]] = ()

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

    def _get_step_config(self, step_name: str, ctx: JobContext) -> JobConfig | BatchJobConfig:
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

    def _find_error(self, result: Any) -> BaseException | None:
        """
        The error of the first step that failed, which fails the job; None if all steps succeeded.
        """
        if not (isinstance(result, tuple) and len(result) == 2):
            return None  # Reported by `run()`
        steps = [step for step in result[0].values() if isinstance(step, JobResults)]
        return next((step.error for step in steps if not step.success), None)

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
            summary=base_results.summary,
        )
        # A step may have kept its directory, which then went with this job's
        stepped_results._drop_removed_directories()
        return stepped_results
