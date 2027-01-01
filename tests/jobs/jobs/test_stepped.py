"""
Tests for the specifications of steps, the context they share, and how a stepped job runs them.
"""

import logging
import tempfile

import pytest

from tests.jobs.helpers import Failing
from tests.jobs.jobs.helpers import (
    LooksForDirectory,
    ReturnsValue,
    SeesDirectory,
    ValueConfig,
    recorded,
    run_stepped,
)
from xtl.jobs.config import BatchJobConfig, JobConfig, SteppedJobConfig
from xtl.jobs.jobs import BatchJob, Job, JobContext, SteppedJob, StepSpec
from xtl.jobs.results import SteppedJobResults


class ReturnsTags(Job[ValueConfig]):
    async def _execute(self):
        self.config.tags.append('touched')  # must not reach the spec's defaults
        return self.config.tags


class TwoSteps(SteppedJob[SteppedJobConfig]):
    _steps = (
        StepSpec(name='one', job_cls=ReturnsValue, config_cls=ValueConfig),
        StepSpec(name='two', job_cls=ReturnsValue, config_cls=ValueConfig),
    )


class Configured(SteppedJob[SteppedJobConfig]):
    """Defaults, dynamic defaults from the first step's result, overrides, a condition and a post-processor."""

    _steps = (
        StepSpec(name='first', job_cls=ReturnsValue, config_cls=ValueConfig, defaults={'value': 1}),
        StepSpec(
            name='second',
            job_cls=ReturnsValue,
            config_cls=ValueConfig,
            defaults={'value': 2},
            dynamic_defaults=lambda ctx: {'value': ctx.results['first'].data * 10},
            post_processor=lambda results, ctx: {'second_doubled': results.data * 2},
        ),
        StepSpec(
            name='skipped',
            job_cls=Failing,
            config_cls=JobConfig,
            condition=lambda ctx: ctx.data.get('second_doubled') == 0,
        ),
    )


def _raises(*args):
    raise RuntimeError('hook failed')


class TestStepSpec:
    def test_defaults(self):
        spec = StepSpec(name='a', job_cls=ReturnsValue, config_cls=ValueConfig)
        ctx = JobContext(parent=ReturnsValue(job_id='p'))
        assert spec.condition(ctx) is True
        assert spec.dynamic_defaults(ctx) == {}
        assert spec.defaults == {}
        assert spec.post_processor is None
        assert spec.desc is None

    def test_frozen(self):
        spec = StepSpec(name='a', job_cls=ReturnsValue, config_cls=ValueConfig)
        with pytest.raises(Exception):
            spec.name = 'b'

    def test_job_cls_must_be_a_job(self):
        with pytest.raises(Exception):
            StepSpec(name='a', job_cls=int, config_cls=JobConfig)

    def test_config_cls_must_fit_the_job(self):
        with pytest.raises(Exception, match='config_cls must be a subclass of BatchJobConfig'):
            StepSpec(name='a', job_cls=BatchJob, config_cls=JobConfig)
        # A subclass of the job's configuration is fine
        StepSpec(name='a', job_cls=Job, config_cls=ValueConfig)
        StepSpec(name='b', job_cls=BatchJob, config_cls=BatchJobConfig)

    def test_repr(self):
        spec = StepSpec(name='a', job_cls=ReturnsValue, config_cls=ValueConfig, defaults={'value': 1})
        assert repr(spec).startswith("StepSpec<ReturnsValue[ValueConfig]>(name='a', defaults={'value': 1}")
        rich = list(spec.__rich_repr__())
        assert rich[0] == '<ReturnsValue[ValueConfig]>'
        assert ('name', 'a') in rich


class TestJobContext:
    def test_defaults_not_shared(self):
        parent = ReturnsValue(job_id='p')
        first, second = JobContext(parent=parent), JobContext(parent=parent)
        first.results['a'] = 1
        first.data['b'] = 2
        assert second.results == {} and second.data == {}
        assert first.step is None


class TestSteppedJob:
    def test_config_class(self):
        assert SteppedJob._config_class is SteppedJobConfig

    @pytest.mark.parametrize(
        'steps, error, match',
        [
            ({'three': {}}, ValueError, "Unknown step 'three' in `steps`; the steps of TwoSteps are: one, two"),
            ({'one': {'shuold_fail': True}}, ValueError, "Unknown options for step 'one'.*shuold_fail"),
            ({'one': [True]}, TypeError, "override of step 'one' must be a dict"),
        ],
    )
    def test_configure_checks_step_overrides(self, steps, error, match):
        with pytest.raises(error, match=match):
            TwoSteps(SteppedJobConfig(steps=steps))

    def test_configure_without_steps(self):
        class NoSteps(SteppedJob[SteppedJobConfig]):
            pass

        with pytest.raises(ValueError, match='the steps of NoSteps are: none'):
            NoSteps(SteppedJobConfig(steps={'one': {}}))

    def test_get_step_config(self):
        job = TwoSteps(SteppedJobConfig(steps={'two': {'should_fail': True}}))
        assert job._get_step_config('two', ctx=None).should_fail is True
        with pytest.raises(ValueError, match='Unknown job step: three'):
            job._get_step_config('three', ctx=None)
        with pytest.raises(ValueError, match='Job is not configured'):
            TwoSteps()._get_step_config('one', ctx=None)

    def test_duplicate_step_names(self):
        with pytest.raises(ValueError, match='Duplicate step names in Duplicate._steps: same'):

            class Duplicate(SteppedJob[SteppedJobConfig]):
                _steps = (
                    StepSpec(name='same', job_cls=ReturnsValue, config_cls=ValueConfig),
                    StepSpec(name='same', job_cls=ReturnsValue, config_cls=ValueConfig),
                )

    @pytest.mark.asyncio
    async def test_run(self):
        result = await run_stepped(Configured)
        assert isinstance(result, SteppedJobResults)
        assert result.success
        assert {name: r.data for name, r in result.steps.items()} == {'first': 1, 'second': 10}
        assert result.data == {'second_doubled': 20}

    @pytest.mark.asyncio
    async def test_run_with_overrides(self):
        # Overrides win over both kinds of defaults
        result = await run_stepped(Configured, steps={'first': {'value': 3}, 'second': {'value': 7}})
        assert {name: r.data for name, r in result.steps.items()} == {'first': 3, 'second': 7}

    @pytest.mark.asyncio
    async def test_run_skips_a_step(self):
        result = await run_stepped(Configured)
        assert 'skipped' not in result.steps

    @pytest.mark.asyncio
    async def test_run_copies_the_defaults(self):
        class Twice(SteppedJob[SteppedJobConfig]):
            _steps = (
                StepSpec(name='a', job_cls=ReturnsTags, config_cls=ValueConfig, defaults={'tags': ['x']}),
                StepSpec(name='b', job_cls=ReturnsTags, config_cls=ValueConfig, defaults={'tags': ['x']}),
            )

        result = await run_stepped(Twice)
        assert [r.data for r in result.steps.values()] == [['x', 'touched'], ['x', 'touched']]
        assert Twice._steps[0].defaults == {'tags': ['x']}

    @pytest.mark.asyncio
    async def test_run_stops_at_a_failing_step(self):
        class Stops(SteppedJob[SteppedJobConfig]):
            _steps = (
                StepSpec(name='ok', job_cls=ReturnsValue, config_cls=ValueConfig),
                StepSpec(name='fails', job_cls=Failing, config_cls=JobConfig),
                StepSpec(name='never', job_cls=ReturnsValue, config_cls=ValueConfig),
            )

        result = await run_stepped(Stops)
        assert not result.success
        assert list(result.steps) == ['ok', 'fails']
        assert isinstance(result.error, ValueError) and result.error is result.steps['fails'].error

    @pytest.mark.asyncio
    async def test_run_fails_with_the_first_failed_step(self):
        class GoesOn(SteppedJob[SteppedJobConfig]):
            """Runs its steps itself, also after one fails; one of them gives no results."""

            async def _execute(self):
                failed = [await Failing(JobConfig(), job_id=f's5.{i}').run() for i in range(2)]
                return {'none': None, 'first': failed[0], 'second': failed[1]}, {}

        job = GoesOn(SteppedJobConfig(), job_id='s5')
        records = recorded(job)
        result = await job.run()
        assert result.error is result.steps['first'].error is not None
        assert 'Job completed successfully' not in records.messages()

    @pytest.mark.asyncio
    async def test_run_step_directories(self, tmp_path):
        class Keeps(SteppedJob[SteppedJobConfig]):
            _steps = (StepSpec(name='only', job_cls=ReturnsValue, config_cls=ValueConfig),)

        job = Keeps(job_id='k')
        job.configure(SteppedJobConfig(job_directory=tmp_path))
        directories = []
        original = job._create_child

        def spy(job_cls, config, suffix, **kwargs):
            directories.append(config.job_directory)
            return original(job_cls=job_cls, config=config, suffix=suffix, **kwargs)

        job._create_child = spy
        await job.run()
        assert directories == [tmp_path / '1_only']

    @pytest.mark.asyncio
    async def test_run_step_directories_go_with_the_job(self, tmp_path):
        class Sees(SteppedJob[SteppedJobConfig]):
            _steps = (StepSpec(name='only', job_cls=SeesDirectory, config_cls=JobConfig),)

        job = Sees(job_id='s')
        job.configure(SteppedJobConfig(job_directory=tmp_path / 'job'))
        result = await job.run()
        assert result.success
        assert result.steps['only'].data is True  # the step's directory existed while it ran
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_run_plain_step_gets_no_directory(self, tmp_path):
        class Mixed(SteppedJob[SteppedJobConfig]):
            _steps = (
                StepSpec(name='plain', job_cls=LooksForDirectory, config_cls=JobConfig),
                StepSpec(name='works', job_cls=SeesDirectory, config_cls=JobConfig),
            )

        job = Mixed(job_id='m')
        directories = []
        original = job._execute

        async def watch():
            # What the steps' directories look like at the end of the run, before the job's tidy-up
            result = await original()
            directories.extend(sorted(p.name for p in (tmp_path / 'job').iterdir()))
            return result

        job._execute = watch
        job.configure(SteppedJobConfig(job_directory=tmp_path / 'job'))
        result = await job.run()
        assert result.success
        assert result.steps['plain'].data is False
        assert result.steps['works'].data is True
        assert directories == []  # the working step's own directory went with its success
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_run_step_makes_no_temporary_directory(self, tmp_path, monkeypatch):
        # The step would make one on its own, but works in the job's directory
        temp = tmp_path / 'temp'
        temp.mkdir()
        monkeypatch.setattr(tempfile, 'tempdir', str(temp))

        class Sees(SteppedJob[SteppedJobConfig]):
            _steps = (StepSpec(name='only', job_cls=SeesDirectory, config_cls=JobConfig),)

        job = Sees(job_id='t')
        job.configure(SteppedJobConfig(job_directory=tmp_path / 'job'))
        assert (await job.run()).success
        assert list(temp.iterdir()) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize('hook', ['condition', 'dynamic_defaults', 'post_processor'])
    async def test_run_keeps_earlier_steps_when_a_hook_raises(self, hook):
        class Hooked(SteppedJob[SteppedJobConfig]):
            _steps = (
                StepSpec(name='done', job_cls=ReturnsValue, config_cls=ValueConfig, defaults={'value': 5}),
                StepSpec(name='hooked', job_cls=ReturnsValue, config_cls=ValueConfig, **{hook: _raises}),
            )

        result = await run_stepped(Hooked)
        assert not result.success
        assert isinstance(result.error, RuntimeError)
        assert result.steps['done'].data == 5

    @pytest.mark.asyncio
    async def test_run_keeps_earlier_steps_with_a_bad_option_value(self):
        class Later(SteppedJob[SteppedJobConfig]):
            _steps = (
                StepSpec(name='done', job_cls=ReturnsValue, config_cls=ValueConfig, defaults={'value': 5}),
                StepSpec(name='bad', job_cls=ReturnsValue, config_cls=ValueConfig),
            )

        # Option names are checked when the job is configured, values when the step's configuration is built
        result = await run_stepped(Later, steps={'bad': {'value': 'not a number'}})
        assert not result.success
        assert result.steps['done'].data == 5

    @pytest.mark.asyncio
    async def test_run_only_once(self):
        job = TwoSteps(SteppedJobConfig(), job_id='s1')
        assert (await job.run()).success
        assert await job.run() is None

    @pytest.mark.asyncio
    async def test_run_unconfigured(self):
        result = await TwoSteps(job_id='s2').run()
        assert isinstance(result.error, ValueError)
        assert result.steps == {}

    @pytest.mark.asyncio
    async def test_run_checks_what_execute_returns(self):
        class Custom(SteppedJob[SteppedJobConfig]):
            async def _execute(self):
                return {'not': 'a tuple'}

        with pytest.raises(TypeError, match=r'Custom._execute\(\) must return a 2-tuple'):
            await Custom(SteppedJobConfig(), job_id='s3').run()

    @pytest.mark.asyncio
    async def test_run_without_a_pool_logs_no_warnings(self):
        job = TwoSteps(SteppedJobConfig(), job_id='s4')
        records = recorded(job)
        assert (await job.run()).success
        assert records.messages(logging.WARNING) == []
