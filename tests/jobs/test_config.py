import logging
import pickle
import tempfile
from pathlib import Path

import pytest

from tests.conftest import skipif_not_windows
from xtl import settings
from xtl.jobs.batchfiles import BatchFile
from xtl.jobs.config import BatchJobConfig, JobConfig, SiteResources, SteppedJobConfig
from xtl.jobs.directories import RunDirectory
from xtl.jobs.exceptions import DependencyError
from xtl.jobs.logging import StreamHandlerConfig
from xtl.jobs.policies import NiceCommandPolicy
from xtl.jobs.resources import Resources
from xtl.jobs.shells import BashShell, DefaultShell, PowerShell, Shell
from xtl.jobs.sites import ComputeSite, LocalSite, ModulesSite
from xtl.nanobragg.jobs.nanobragg import NanoBraggBatchJobConfig
from xtl.scattering.jobs.atsas import DatcmpBatchJobConfig
from xtl_core.system.os.permissions import FilePermissions

SYSTEM_SHELL = Shell(DefaultShell().name)


class TestJobConfig:
    def test_defaults(self):
        config = JobConfig()
        assert config.job_directory is None
        assert config.resources is None
        assert config.log_handlers == {}

    def test_resources(self):
        assert JobConfig(resources=Resources(jobs=2)).resources == Resources(jobs=2, threads=1, processes=1)

    def test_log_handlers_round_trip(self):
        config = JobConfig(log_handlers={'console': StreamHandlerConfig(stream='stderr'), 'file': None})
        assert config.to_dict()['log_handlers']['file'] is None
        for restored in (JobConfig.from_dict(config.to_dict()), JobConfig.from_json(config.to_json())):
            restored = restored.log_handlers
            assert isinstance(restored['console'], StreamHandlerConfig)
            assert restored['console'].stream == 'stderr'
            assert restored['file'] is None


CONFIGS = [
    pytest.param(JobConfig, {}, id='job'),
    pytest.param(SteppedJobConfig, {}, id='stepped'),
    pytest.param(BatchJobConfig, {}, id='batch'),
    pytest.param(NanoBraggBatchJobConfig, {'input': 'options.json'}, id='nanobragg'),
    pytest.param(DatcmpBatchJobConfig, {'input': ['a.dat']}, id='atsas'),
]


@pytest.mark.parametrize('config_cls, options', CONFIGS)
class TestRunDirectoryInConfigs:
    """Every configuration takes a run directory as its ``job_directory``, also those that redefine the field."""

    def test_accepted(self, tmp_path, config_cls, options):
        run_directory = RunDirectory(parent=tmp_path, job='test', label='p21')
        config = config_cls(job_directory=run_directory, **options)
        assert config.job_directory == run_directory
        repr(config), config.to_toml()
        assert list(tmp_path.iterdir()) == []

    def test_assigned(self, tmp_path, config_cls, options):
        # As when a job claims its directory: from a run directory to a path
        run_directory = RunDirectory(parent=tmp_path, job='test')
        config = config_cls(**options)
        config.job_directory = run_directory
        assert config.job_directory == run_directory
        config.job_directory = tmp_path / 'claimed'
        assert config.job_directory == tmp_path / 'claimed'

    def test_round_trip(self, tmp_path, config_cls, options):
        run_directory = RunDirectory(parent=tmp_path, job='test', label='p21')
        config = config_cls(job_directory=run_directory, **options)
        restored = [
            config_cls.from_dict(config.to_dict()),
            config_cls.from_json(config.to_json()),
            pickle.loads(pickle.dumps(config)),
        ]
        for other in restored:
            assert isinstance(other.job_directory, RunDirectory)
            assert other.job_directory == run_directory

    def test_paths_stay_paths(self, tmp_path, config_cls, options):
        for value in (tmp_path, str(tmp_path)):
            config = config_cls(job_directory=value, **options)
            assert config.job_directory == tmp_path
            assert config_cls.from_json(config.to_json()).job_directory == tmp_path

    def test_bad_run_directory(self, tmp_path, config_cls, options):
        with pytest.raises(ValueError, match='job_directory'):
            config_cls(job_directory={'parent': str(tmp_path), 'job': 'a b'}, **options)


class TestSiteResources:
    def test_defaults(self):
        resources = SiteResources()
        assert (resources.cpus, resources.memory, resources.gpus, resources.timeout) == (1, 1.0, 0, None)
        assert (resources.no_tasks, resources.no_nodes) == (1, 1)

    @pytest.mark.parametrize(
        'field, value', [('cpus', 0), ('memory', -1), ('gpus', -1), ('no_tasks', 0), ('no_nodes', 0)]
    )
    def test_bounds(self, field, value):
        with pytest.raises(Exception):
            SiteResources(**{field: value})


class TestBatchJobConfig:
    def test_job_directory_default(self):
        first, second = BatchJobConfig(), BatchJobConfig()
        for config in (first, second):
            assert config.job_directory.parent == Path(tempfile.gettempdir())
            assert config.job_directory.name.startswith('xtl_batch_')
        assert first.job_directory != second.job_directory

    def test_job_directory_default_not_created(self, tmp_path, monkeypatch):
        # Building, copying, dumping or pickling a config leaves nothing on disk: the job creates its directory
        monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
        config = BatchJobConfig()
        copy = config.model_copy()
        config.to_dict(), config.to_toml(), repr(config), pickle.loads(pickle.dumps(config))
        assert copy.job_directory == config.job_directory
        assert list(tmp_path.iterdir()) == []

    def test_paths(self, tmp_path):
        config = BatchJobConfig(job_directory=str(tmp_path), filename='run')
        assert config.job_directory == tmp_path
        # The batch file's extension is the shell's, chosen when the batch file is built
        assert config.get_file(PowerShell()) == tmp_path / 'run.ps1'
        assert config.get_file(BashShell()) == tmp_path / 'run.sh'
        assert config.stdout == tmp_path / 'run.stdout.log'
        assert config.stderr == tmp_path / 'run.stderr.log'

    def test_no_paths_before_the_claim(self, tmp_path):
        config = BatchJobConfig(job_directory=RunDirectory(parent=tmp_path, job='test'), filename='run')
        assert (config.stdout, config.stderr) == (None, None)
        for needs_a_path in (lambda: config.get_file(BashShell()), config.get_batch, config.to_slurm):
            with pytest.raises(ValueError, match='has no path until the job claims it'):
                needs_a_path()
        config.job_directory = tmp_path
        assert config.stdout == tmp_path / 'run.stdout.log'
        assert config.get_file(BashShell()) == tmp_path / 'run.sh'

    def test_permissions(self, monkeypatch):
        assert BatchJobConfig(permissions='750').permissions == FilePermissions('750')
        assert BatchJobConfig(permissions=0o750).permissions == FilePermissions('750')
        assert BatchJobConfig(permissions='750').to_dict()['permissions'] == '750'
        # The default follows the settings when the config is created
        monkeypatch.setattr(settings.jobs.permissions, 'scripts', FilePermissions('711'))
        assert BatchJobConfig().permissions == FilePermissions('711')

    def test_compute_site(self, monkeypatch):
        assert BatchJobConfig(compute_site='modules').compute_site == ComputeSite.MODULES
        # Not set: chosen when the batch file is built
        assert BatchJobConfig().compute_site is None

    def test_templates(self, tmp_path):
        config = BatchJobConfig(job_directory=tmp_path, templates={SYSTEM_SHELL: 'echo __WHO__'})
        assert config.compatible_shells == {SYSTEM_SHELL}
        assert config.get_template(DefaultShell()) == 'echo __WHO__'
        assert config.get_template(SYSTEM_SHELL) == 'echo __WHO__'
        assert config.get_context() == {}
        assert BatchJobConfig(job_directory=tmp_path).get_template(DefaultShell()) is None

    def test_get_batch(self, tmp_path):
        config = BatchJobConfig(job_directory=tmp_path, templates={SYSTEM_SHELL: 'echo __WHO__'})
        batch = config.get_batch(context={'WHO': 'me'})
        assert isinstance(batch, BatchFile)
        assert batch.file == config.get_file(DefaultShell())
        assert batch.get_content() == 'echo me'

    def test_get_batch_with_a_site_and_shell(self, tmp_path):
        config = BatchJobConfig(job_directory=tmp_path, templates={Shell.POWERSHELL: 'Write-Output __WHO__'})
        batch = config.get_batch(context={'WHO': 'me'}, compute_site=ModulesSite(), shell=PowerShell())
        assert (type(batch.compute_site), batch.shell, batch.file) == (
            ModulesSite,
            PowerShell(),
            tmp_path / 'batch_job.ps1',
        )
        assert batch.get_content() == 'Write-Output me'

    def test_round_trip(self, tmp_path):
        config = BatchJobConfig(
            job_directory=tmp_path, default_shell=Shell.POWERSHELL, templates={Shell.POWERSHELL: 'x'}
        )
        data = config.to_dict()
        assert 'shell' not in data and 'file' not in data
        restored = BatchJobConfig.from_dict(data)
        assert (restored.default_shell, restored.compute_site) == (Shell.POWERSHELL, None)
        assert restored.select_site_and_shell()[1] == PowerShell()

    def test_to_slurm_names_and_logs(self, tmp_path):
        config = BatchJobConfig(job_directory=tmp_path, name='fit', description='a fit')
        args = config.to_slurm()
        assert args[:2] == ['--job-name=fit', '--comment=a fit']
        assert args[-2:] == [f'--output={config.stdout}', f'--error={config.stderr}']
        assert BatchJobConfig(job_directory=tmp_path).to_slurm()[0].startswith('--cpus=')


class TestSiteAndShellChoice:
    """
    The compute site and shell are chosen when the batch file is built, from the configuration, the settings of the
    job's dependencies, the compute site and the templates.
    """

    @pytest.fixture(autouse=True)
    def dependencies(self, monkeypatch):
        """Dependencies without a site, shell or policy of their own, and `local` as the default site."""
        monkeypatch.setattr(settings.jobs, 'compute_site', 'local')
        for _, dep in settings.dependencies.items():
            for field in ('compute_site', 'shell', 'policy'):
                monkeypatch.setattr(dep, field, None)

    @staticmethod
    def choose(dependencies=None, **config):
        site, shell = BatchJobConfig(**config).select_site_and_shell(dependencies)
        return type(site), Shell(shell.name)

    def test_defaults(self, monkeypatch):
        assert self.choose() == (LocalSite, SYSTEM_SHELL)
        monkeypatch.setattr(settings.jobs, 'compute_site', 'modules')
        assert self.choose() == (ModulesSite, SYSTEM_SHELL)

    def test_configuration(self):
        assert self.choose(compute_site='modules', default_shell=Shell.POWERSHELL) == (ModulesSite, Shell.POWERSHELL)

    def test_dependencies(self):
        settings.dependencies.atsas.compute_site = 'modules'
        settings.dependencies.atsas.shell = 'powershell'
        assert self.choose(['atsas']) == (ModulesSite, Shell.POWERSHELL)
        # The configuration first
        assert self.choose(['atsas'], compute_site='local', default_shell=Shell.CMD) == (LocalSite, Shell.CMD)

    def test_dependency_policy(self):
        settings.dependencies.atsas.policy = 'nice'
        site, _ = BatchJobConfig().select_site_and_shell(['atsas'])
        assert isinstance(site.policy, NiceCommandPolicy)  # not its name, which is equal to the enum member
        assert site.prepare_command('datcmp') == 'nice -n 10 datcmp'
        assert BatchJobConfig().select_site_and_shell()[0].policy is None

    @pytest.mark.parametrize('field, values', [('compute_site', ('local', 'modules')), ('shell', ('cmd', 'bash'))])
    def test_dependencies_that_disagree(self, field, values):
        setattr(settings.dependencies.atsas, field, values[0])
        setattr(settings.dependencies.easybragg, field, values[1])
        with pytest.raises(DependencyError, match=f'different values of `{field}`') as error:
            self.choose(['atsas', 'easybragg'])
        assert error.value.dependencies == ('atsas', 'easybragg')
        # One that doesn't set it agrees with any
        assert self.choose(['atsas', 'autoproc'])

    def test_disagreement_overridden_by_the_configuration(self):
        settings.dependencies.atsas.compute_site = 'local'
        settings.dependencies.easybragg.compute_site = 'modules'
        assert self.choose(['atsas', 'easybragg'], compute_site='modules')[0] == ModulesSite

    def test_shell_without_a_template_raises(self):
        with pytest.raises(ValueError, match='Shell cmd is not one'):
            self.choose(default_shell=Shell.CMD, templates={Shell.BASH: 'x'})

    def test_a_template_of_the_shell(self):
        # The system's shell has no template: one that has
        other = Shell.BASH if SYSTEM_SHELL != Shell.BASH else Shell.CMD
        assert self.choose(templates={other: 'x'}) == (LocalSite, other)
        assert self.choose(templates={other: 'x', SYSTEM_SHELL: 'y'}) == (LocalSite, SYSTEM_SHELL)

    @pytest.fixture
    def bash_only_site(self, monkeypatch):
        monkeypatch.setattr(ModulesSite, '_supported_shells', frozenset({Shell.BASH}))
        monkeypatch.setattr(ModulesSite, '_default_shell', Shell.BASH)
        return 'modules'

    def test_restricting_site_uses_its_shell(self, bash_only_site):
        assert self.choose(compute_site=bash_only_site) == (ModulesSite, Shell.BASH)
        assert self.choose(compute_site=bash_only_site, templates={Shell.BASH: 'x', Shell.CMD: 'y'})[1] == Shell.BASH

    def test_restricting_site_refuses_another_shell(self, bash_only_site):
        with pytest.raises(ValueError, match='Shell cmd is not one'):
            self.choose(compute_site=bash_only_site, default_shell=Shell.CMD)

    @skipif_not_windows
    def test_no_shared_shell_falls_back_to_the_system_with_a_warning(self, bash_only_site, caplog):
        # A cmd template only: nothing in common with a bash-only site, so the system's shell, with a warning
        dependencies_logger = logging.getLogger('xtl.jobs.dependencies')
        dependencies_logger.addHandler(caplog.handler)
        try:
            assert self.choose(compute_site=bash_only_site, templates={Shell.CMD: 'x'}) == (ModulesSite, Shell.CMD)
        finally:
            dependencies_logger.removeHandler(caplog.handler)
        assert 'No shell that both compute site ModulesSite and the job allow' in caplog.text


def test_stepped_job_config():
    assert SteppedJobConfig().steps == {}
    assert SteppedJobConfig(steps={'a': {'value': 1}}).steps == {'a': {'value': 1}}
