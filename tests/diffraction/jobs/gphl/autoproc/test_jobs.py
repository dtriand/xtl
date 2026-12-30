import logging
from pathlib import Path
import pickle
import shlex
import shutil

import pytest

from tests.conftest import skipif_not_linux
from xtl import settings
from xtl.diffraction.images.sweeps import ImageSweep
from xtl.diffraction.jobs.gphl.autoproc.jobs import (
    AutoPROCBatchJob,
    AutoPROCBatchJobConfig,
    AutoPROCProcessJob,
    AutoPROCProcessJobConfig,
    AutoPROCProcessWFJob,
    AutoPROCProcessWFJobConfig,
    AutoPROCSummaryJob,
    AutoPROCSummaryJobConfig,
    AutoPROCWorkflowBatchJob,
    AutoPROCWorkflowBatchJobConfig,
    input_artifacts,
    move_links,
)
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions
from xtl.diffraction.jobs.gphl.autoproc.results import RESULTS_NAME, AutoPROCResults
from xtl.jobs.config import BatchJobConfig
from xtl.jobs.directories import DirectoryMode, RunDirectory
from xtl.jobs.jobs import BatchJob, Job
from xtl.jobs.policies import CommandPolicy
from xtl.jobs.pools import MultiprocessPool
from xtl.jobs.provenance import read_record
from xtl.jobs.results import BatchResults
from xtl.jobs.shells import Shell
from xtl_core.options.exceptions import OptionsValidationError

from ..test_autoproc_results_reference import Run
from .helpers import StandInProcessJob, StandInProcessWFJob

RESULTS = ['truncate-unique.mtz', 'staraniso_alldata-unique.mtz', 'report.pdf', 'report_staraniso.pdf']

# Tells how it was called, and writes a few files as autoPROC does
PROGRAM = """\
#!/bin/bash
echo "$(basename "$0")" "$@"
while [ $# -gt 0 ]; do
    case "$1" in
        -M) macro="$2" ;;
        -d|-o) output="$2" ;;
    esac
    shift 2
done
mkdir "$output" && cp "$macro" "$output/used.dat"
echo iso > "$output/truncate-unique.mtz"
echo '<a href="a.log">a</a>' > "$output/summary.html"
echo oops 1>&2
exit 3
"""


def config(directory, sweeps: int = 1, **kwargs) -> AutoPROCBatchJobConfig:
    sweep = ImageSweep(directory='/raw', template='x_####.cbf', first_image=1, last_image=5)
    return AutoPROCBatchJobConfig(**{'sweeps': [sweep] * sweeps, 'idn': 'a', 'job_directory': directory, **kwargs})


def workflow_config(directory, **kwargs) -> AutoPROCWorkflowBatchJobConfig:
    sweep = ImageSweep(directory='/raw', template='x_####.cbf', first_image=1, last_image=5)
    return AutoPROCWorkflowBatchJobConfig(sweeps=[sweep], nml_file='/raw/x.nml', job_directory=directory, **kwargs)


def command(config_: BatchJobConfig) -> list[str]:
    """The command in the batch file, which has a comment before it."""
    template = config_.get_batch(context=config_.get_context(), shell=Shell.BASH.get(), compute_site=None)
    comment, line = template._lines
    assert comment == '# Run autoPROC'
    return shlex.split(line)


class TestConfig:
    def test_command(self, tmp_path):
        directory = tmp_path / "it's a run"
        macro, output = str(directory / 'xtl_autoPROC.dat'), str(directory / 'autoproc')
        assert command(config(directory)) == ['process', '-M', macro, '-d', output]
        nml = str(Path('/raw/x.nml'))
        assert command(workflow_config(directory)) == ['aP_wf_process', '-i', nml, '-M', macro, '-o', output]

    def test_programs(self):
        # The other one may be missing
        assert AutoPROCBatchJob.programs() == {'process'}
        assert AutoPROCWorkflowBatchJob.programs() == {'aP_wf_process'}

    def test_files(self, tmp_path):
        for config_, name in ((config(tmp_path), 'process'), (workflow_config(tmp_path), 'process_wf')):
            assert config_.get_file(Shell.BASH.get()) == tmp_path / f'{name}.sh'
            assert config_.stdout == tmp_path / f'{name}.stdout.log'
            assert config_.stderr == tmp_path / f'{name}.stderr.log'
            assert config_.macro_file == tmp_path / 'xtl_autoPROC.dat'

    def test_relative_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert config('run').output_directory == tmp_path / 'run' / 'autoproc'

    def test_unclaimed_directory(self, tmp_path):
        config_ = config(RunDirectory(parent=tmp_path))
        for name in ('macro_file', 'output_directory', 'copies'):
            with pytest.raises(ValueError, match='no path until the job starts'):
                getattr(config_, name)

    @pytest.mark.parametrize('job_cls, make', [(AutoPROCBatchJob, config), (AutoPROCWorkflowBatchJob, workflow_config)])
    def test_round_trips(self, job_cls, make, tmp_path):
        config_ = make(tmp_path, options=AutoPROCOptions(space_group='P 21', macros=['SlsPXIII']))
        restored = Job.deserialize(job_cls(config_).serialize())
        assert type(restored) is job_cls
        for other in (
            restored.config,
            type(config_).from_json(config_.to_json()),
            pickle.loads(pickle.dumps(config_)),
        ):
            assert type(other) is type(config_)
            assert other.to_dict() == config_.to_dict()
            assert other.to_macro() == config_.to_macro()

    def test_input_is_checked(self, tmp_path):
        with pytest.raises(OptionsValidationError, match='The ID can only have'):
            config(tmp_path, idn='a b')


class TestRun:
    """Without a program: a stand-in for the batch file writes the output."""

    @pytest.fixture
    def run(self, tmp_path, monkeypatch, caplog):
        async def run_(job_cls, config_, files: dict[str, bytes], return_code: int = 0):
            async def execute(job):
                job._batch = None
                job.config.output_directory.mkdir()
                for name, data in files.items():
                    (job.config.output_directory / name).write_bytes(data)
                results = BatchResults(stdout='', stderr='', return_code=return_code)
                job._check_results(results)
                return results

            monkeypatch.setattr(BatchJob, '_execute', execute)
            monkeypatch.setattr(settings.dependencies, 'check', False)
            logger = logging.getLogger('test_autoproc_jobs')
            with caplog.at_level(logging.INFO, logger=logger.name):
                return await job_cls(config_, logger=logger).run()

        return run_

    @pytest.mark.asyncio
    async def test_copies(self, run, tmp_path, caplog):
        files = {name: name.encode() for name in [*RESULTS, 'as01.dat', 'as02.dat', 'other.mtz']}
        files['summary.html'] = b'<a href="a.log">\xff</a>\r\n'
        results = await run(AutoPROCBatchJob, config(tmp_path / 'run', sweeps=2), files)
        assert results.error is None and results.data.return_code == 0

        directory = tmp_path / 'run'
        copied = {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
        macro = copied.pop('xtl_autoPROC.dat').decode()
        assert '-Id "as01,/raw,x_####.cbf,1,5"' in macro and '\r' not in macro
        del files['other.mtz']
        assert copied == files | {'summary.html': b'<a href="autoproc/a.log">\xff</a>\r\n'}
        assert (directory / 'autoproc' / 'summary.html').read_bytes() == files['summary.html']  # as it was
        assert not caplog.records

    @pytest.mark.asyncio
    async def test_prefix_and_workflow(self, run, tmp_path):
        config_ = workflow_config(tmp_path, options=AutoPROCOptions(mtz={'dataset_name': 'x'}))
        await run(AutoPROCWorkflowBatchJob, config_, dict.fromkeys([*RESULTS, '001.dat'], b''))
        assert {path.name for path in tmp_path.iterdir()} == {
            'autoproc',
            'xtl_autoPROC.dat',
            'x_truncate-unique.mtz',
            'x_staraniso_alldata-unique.mtz',
            'report.pdf',
            'report_staraniso.pdf',
            '001.dat',
        }

    @pytest.mark.asyncio
    async def test_failed_run(self, run, tmp_path, caplog):
        results = await run(AutoPROCBatchJob, config(tmp_path), {'truncate-unique.mtz': b'iso'}, return_code=3)
        assert results.error is None and results.data.return_code == 3
        assert (tmp_path / 'truncate-unique.mtz').read_bytes() == b'iso'
        assert [record.getMessage() for record in caplog.records] == ['process ended with return code 3']

    @pytest.mark.asyncio
    async def test_failed_copy(self, run, tmp_path, monkeypatch, caplog):
        copy = shutil.copy

        def full(source, target):
            if source.name == 'truncate-unique.mtz':
                raise OSError('No space left')
            return copy(source, target)

        monkeypatch.setattr(shutil, 'copy', full)
        results = await run(AutoPROCBatchJob, config(tmp_path), dict.fromkeys(RESULTS, b''))
        assert results.error is None
        assert (tmp_path / 'report.pdf').exists() and not (tmp_path / 'truncate-unique.mtz').exists()
        (record,) = caplog.records
        assert record.levelname == 'WARNING' and record.getMessage().endswith('truncate-unique.mtz: No space left')

    @pytest.mark.asyncio
    async def test_used_directory(self, run, tmp_path):
        (tmp_path / 'xtl_autoPROC.dat').write_text('earlier')
        results = await run(AutoPROCBatchJob, config(tmp_path), {})
        assert isinstance(results.error, FileExistsError)
        assert (tmp_path / 'xtl_autoPROC.dat').read_text() == 'earlier'


class TestSummary:
    @pytest.fixture
    def summarize(self, caplog):
        async def summarize_(run: Run, directory, **kwargs):
            config_ = AutoPROCSummaryJobConfig(
                output_directory=run.autoproc, sweep_ids=run.ids, job_directory=directory, **kwargs
            )
            logger = logging.getLogger('test_autoproc_summary')
            with caplog.at_level(logging.INFO, logger=logger.name):
                results = await AutoPROCSummaryJob(config_, logger=logger).run()
            assert results.error is None
            # Saved, whatever the outcome, and nothing else is
            assert [path.name for path in directory.iterdir()] == [RESULTS_NAME]
            assert AutoPROCResults.from_json(directory / RESULTS_NAME) == results.data
            return results.data

        return summarize_

    @pytest.mark.asyncio
    @pytest.mark.parametrize('ids', [['test'], ['tests01', 'tests02']])
    async def test_complete(self, summarize, tmp_path, caplog, ids):
        run = Run(tmp_path, ids)
        results = await summarize(run, run.directory / '2_summary')
        assert results.outcome == 'complete'
        assert [sweep.sweep_id for sweep in results.sweeps] == ids
        assert results.directory == run.autoproc
        assert pickle.loads(pickle.dumps(results)) == results  # for process pools
        assert not caplog.records

    @pytest.mark.asyncio
    async def test_isotropic_only(self, summarize, tmp_path, caplog):
        run = Run(tmp_path, ['test'])
        for file in run.autoproc.glob('*staraniso*'):
            file.unlink()
        results = await summarize(run, tmp_path / 'summary')
        assert results.outcome == 'isotropic_only' and results.isotropic is not None
        assert [record.getMessage() for record in caplog.records] == [
            'autoPROC wrote only the isotropic reflections',
            'Some results could not be read: staraniso_alldata-unique.xml: The file is missing',
        ]

    @pytest.mark.asyncio
    async def test_failed(self, summarize, tmp_path, caplog):
        run = Run(tmp_path, ['test'])
        shutil.rmtree(run.autoproc)
        stdout = tmp_path / 'process.stdout.log'
        stdout.write_text('\n  autoPROC\n\n      Version:  1.2.3\n')
        results = await summarize(run, tmp_path / 'summary', stdout=stdout)
        assert results.outcome == 'failed'
        assert results.versions == {'autoproc': '1.2.3'}
        assert [record.getMessage() for record in caplog.records] == ['autoPROC wrote no merged reflections']

    @pytest.mark.asyncio
    async def test_unreadable_files(self, summarize, tmp_path, caplog):
        run = Run(tmp_path, [f'tests{i:02d}' for i in range(1, 8)])
        (run.autoproc / 'truncate-unique.xml').write_text('<AutoProcContainer>')
        for file in run.autoproc.rglob('CORRECT.LP'):
            file.unlink()
        results = await summarize(run, tmp_path / 'summary')
        assert results.outcome == 'complete' and results.isotropic is None
        (record,) = caplog.records
        assert 'truncate-unique.xml: ' in record.getMessage()
        assert record.getMessage().endswith(f'; and {len(results.problems) - 5} more')

    def test_round_trip(self, tmp_path):
        config_ = AutoPROCSummaryJobConfig(
            output_directory=tmp_path, sweep_ids=['a', 'b'], stdout=tmp_path / 'out.log', job_directory=tmp_path
        )
        restored = Job.deserialize(AutoPROCSummaryJob(config_).serialize())
        assert type(restored) is AutoPROCSummaryJob
        assert restored.config.to_dict() == config_.to_dict()


class TestProcessJobs:
    """The two steps together, with a stand-in for the program."""

    @pytest.fixture
    def run(self, tmp_path) -> Run:
        """The output that the stand-in copies."""
        return Run(tmp_path / 'made', ['test'])

    @staticmethod
    def config(run: Run, directory, **kwargs) -> AutoPROCProcessJobConfig:
        sweep = ImageSweep(directory=run.directory, template='x_####.cbf', first_image=1, last_image=9)
        return AutoPROCProcessJobConfig(**{'sweeps': [sweep], 'idn': 'test', 'job_directory': directory, **kwargs})

    @pytest.mark.asyncio
    async def test_complete(self, run, tmp_path):
        config_ = self.config(run, RunDirectory(parent=tmp_path / 'processed', label='p21'))
        results = await StandInProcessJob(config_).run()
        assert results.success
        directory = tmp_path / 'processed' / 'xtl_process_run01_p21'
        assert results.job_directory == directory
        assert {path.name for path in directory.iterdir()} == {'xtl-run.json', '1_process', '2_summary'}
        assert {path.name for path in (directory / '2_summary').iterdir()} == {'xtl-run.json', RESULTS_NAME}
        assert {'autoproc', 'xtl_autoPROC.dat', 'truncate-unique.mtz', 'xtl-run.json'} < {
            path.name for path in (directory / '1_process').iterdir()
        }
        assert results.data['results'].outcome == 'complete'
        assert results.data['results'] == AutoPROCResults.from_json(directory / '2_summary' / RESULTS_NAME)

    @pytest.mark.asyncio
    async def test_isotropic_only(self, run, tmp_path):
        for file in run.autoproc.glob('*staraniso*'):
            file.unlink()
        results = await StandInProcessJob(self.config(run, tmp_path / 'run')).run()
        assert results.success and results.data['results'].outcome == 'isotropic_only'
        assert read_record(tmp_path / 'run').metrics['outcome'] == 'isotropic_only'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('kept, see', [('summary.html', 'summary.html'), (None, 'process.stdout.log')])
    async def test_failed(self, run, tmp_path, kept, see):
        for file in run.autoproc.iterdir():
            if file.name != kept:
                file.unlink()
        results = await StandInProcessJob(self.config(run, tmp_path / 'run')).run()
        assert type(results.error) is RuntimeError
        assert str(results.error).startswith('autoPROC wrote no merged reflections, see ')
        assert str(results.error).endswith(see)
        # What is known is there all the same
        assert list(results.steps) == ['process', 'summary'] and results.data['results'].outcome == 'failed'
        record = read_record(tmp_path / 'run')
        assert record.status == 'failed' and record.error.message == str(results.error)
        assert record.metrics == {'outcome': 'failed'}
        assert record.env['dependencies'] == {'autoproc': '1.2.3'}
        roles = {'stdout', 'stderr', 'results'} | ({'summary'} if kept else set())
        assert {output.role for output in record.outputs} == roles

    @pytest.mark.asyncio
    async def test_failed_step(self, run, tmp_path):
        # The error is that of the step, and there are no results
        directory = tmp_path / 'run'
        (directory / '1_process').mkdir(parents=True)
        (directory / '1_process' / 'xtl_autoPROC.dat').touch()
        results = await StandInProcessJob(self.config(run, directory)).run()
        assert isinstance(results.error, FileExistsError)
        assert 'results' not in results.data and not (directory / '2_summary').exists()
        record = read_record(directory)
        assert record.status == 'failed' and record.outputs == [] and record.metrics == {}

    @pytest.mark.asyncio
    async def test_record(self, run, tmp_path):
        mtz, macro = tmp_path / 'ref.mtz', tmp_path / 'own.macro'
        mtz.touch()
        macro.touch()
        options = AutoPROCOptions(
            reference_mtz=mtz, macros=['SlsPXIII', macro.as_posix()], mtz={'dataset_name': 'xtal'}
        )
        directory = tmp_path / 'run'
        await StandInProcessJob(self.config(run, directory, options=options)).run()

        record = read_record(directory)
        assert (record.status, record.slug) == ('succeeded', 'StandInProcessJob')
        assert [(item.role, item.path) for item in record.inputs] == [
            ('images', run.directory),
            ('mtz.reference', mtz),
            ('macro', macro),
        ]
        assert record.inputs[0].meta == {
            'sweep_id': 'test',
            'template': 'x_####.cbf',
            'first_image': 1,
            'last_image': 9,
        }
        outputs = {output.role: output for output in record.outputs}
        assert outputs['mtz.aniso'].path == directory / '1_process' / 'xtal_staraniso_alldata-unique.mtz'
        assert outputs['correct.test'].path == directory / '1_process' / 'autoproc' / 'CORRECT.LP'
        assert outputs['results'].path == directory / '2_summary' / RESULTS_NAME
        assert record.metrics['isa'] == 30.5
        assert record.env['dependencies'] == {'autoproc': '1.2.3', 'xds': '20200103'}

        # The steps have records too, and their files name them
        process, summary = (read_record(directory / name) for name in ('1_process', '2_summary'))
        assert process.parent_id == summary.parent_id == record.run_id
        assert {'macro', 'stdout', 'mtz.iso', 'summary', 'dat.test'} <= {output.role for output in process.outputs}
        assert outputs['mtz.aniso'].produced_by == process.run_id
        assert outputs['results'].produced_by == summary.run_id
        assert summary.metrics == record.metrics

        # The run can be done again from its record
        again = Job.deserialize(record.job)
        assert type(again) is StandInProcessJob and again.config.options.to_dict() == options.to_dict()

    @pytest.mark.asyncio
    async def test_failed_copy(self, run, tmp_path, monkeypatch):
        # Then the record has the original
        def full(source, target):
            raise OSError('No space left')

        monkeypatch.setattr(shutil, 'copy', full)
        results = await StandInProcessJob(self.config(run, tmp_path / 'run')).run()
        assert results.success
        (mtz,) = (item for item in read_record(tmp_path / 'run').outputs if item.role == 'mtz.iso')
        assert mtz.path == tmp_path / 'run' / '1_process' / 'autoproc' / 'truncate-unique.mtz'

    @pytest.mark.asyncio
    async def test_workflow(self, tmp_path):
        run = Run(tmp_path / 'made', ['001', '002'])
        nml = tmp_path / 'x.nml'
        nml.touch()
        sweep = ImageSweep(directory=run.directory, template='x_####.cbf', first_image=1, last_image=9)
        config_ = AutoPROCProcessWFJobConfig(sweeps=[sweep] * 2, nml_file=nml, job_directory=tmp_path / 'run')
        results = await StandInProcessWFJob(config_).run()
        assert results.success
        assert {path.name for path in (tmp_path / 'run').iterdir()} == {'xtl-run.json', '1_process_wf', '2_summary'}
        assert [sweep.isa for sweep in results.data['results'].sweeps] == [30.5, 30.5]
        assert [item.role for item in read_record(tmp_path / 'run').inputs] == ['images', 'images', 'nml']

    @pytest.mark.asyncio
    async def test_override_of_a_step(self, run, tmp_path):
        # Only what is given changes, and the summary follows
        (run.autoproc / 'test.dat').rename(run.autoproc / 'other.dat')
        config_ = self.config(
            run,
            tmp_path / 'run',
            options=AutoPROCOptions(space_group='P 21', wavelength=1.5),
            steps={'process': {'idn': 'other', 'options': {'wavelength': 2.5}}},
        )
        results = await StandInProcessJob(config_).run()
        macro = (tmp_path / 'run' / '1_process' / 'xtl_autoPROC.dat').read_text()
        assert 'wave=2.5' in macro and 'symm=P1211' in macro
        assert results.data['results'].sweeps[0].sweep_id == 'other'
        assert 'dat.other' in results.data['results'].files

    @pytest.mark.asyncio
    async def test_process_pool(self, run, tmp_path):
        directory = RunDirectory(parent=tmp_path / 'processed')
        configs = [self.config(run, directory) for _ in range(2)]
        async with MultiprocessPool(max_jobs=2) as pool:
            pool.submit(StandInProcessJob, configs)
            results = await pool.launch()
        assert [result.success for result in results] == [True, True]
        assert {result.job_directory.name for result in results} == {'xtl_process_run01', 'xtl_process_run02'}
        for result in results:
            assert result.data['results'].path('mtz.aniso').is_relative_to(result.job_directory)
            assert read_record(result.job_directory).status == 'succeeded'

    def test_jobs(self, tmp_path):
        assert AutoPROCProcessJob.programs() == {'process'}
        assert AutoPROCProcessWFJob.programs() == {'aP_wf_process'}
        assert [step.name for step in AutoPROCProcessJob._steps] == ['process', 'summary']
        assert [step.name for step in AutoPROCProcessWFJob._steps] == ['process_wf', 'summary']
        sweep = {'directory': '/raw', 'template': 'x_####.cbf', 'first_image': 1, 'last_image': 5}
        for job_cls, config_ in (
            (AutoPROCProcessJob, AutoPROCProcessJobConfig(sweeps=[sweep], job_directory=tmp_path)),
            (
                AutoPROCProcessWFJob,
                AutoPROCProcessWFJobConfig(sweeps=[sweep], nml_file='/raw/x.nml', job_directory=tmp_path),
            ),
        ):
            restored = Job.deserialize(job_cls(config_).serialize())
            assert type(restored) is job_cls and type(restored.config) is type(config_)
            assert restored.config.to_dict() == config_.to_dict()  # with the same ID

    def test_directories(self):
        """All of them keep their output, so none runs without a directory."""
        for job_cls, prefix in (
            (AutoPROCBatchJob, 'xtl_autoproc'),
            (AutoPROCWorkflowBatchJob, 'xtl_autoproc_wf'),
            (AutoPROCSummaryJob, 'xtl_autoproc_summary'),
            (AutoPROCProcessJob, 'xtl_process'),
            (AutoPROCProcessWFJob, 'xtl_process_wf'),
        ):
            assert (job_cls._job_prefix, job_cls._directory_mode) == (prefix, DirectoryMode.PERMANENT)
        sweep = {'directory': '/raw', 'template': 'x_####.cbf', 'first_image': 1, 'last_image': 5}
        with pytest.raises(ValueError, match='must set `job_directory`'):
            AutoPROCProcessJob(AutoPROCProcessJobConfig(sweeps=[sweep]))

    def test_hdf5_input(self):
        sweep = {'directory': '/raw', 'template': 'x_master.h5'}
        (item,) = input_artifacts(AutoPROCProcessJobConfig(sweeps=[sweep], idn='test'))
        assert item.path == Path('/raw/x_master.h5').resolve()
        assert item.meta == {'sweep_id': 'test', 'template': 'x_master.h5'}


@skipif_not_linux
class TestProgram:
    """With a batch file that runs a stand-in for the program."""

    @pytest.fixture(autouse=True)
    def programs(self, tmp_path, monkeypatch):
        directory = tmp_path / 'bin'
        directory.mkdir()
        for name in ('process', 'aP_wf_process'):
            (directory / name).write_text(PROGRAM)
            (directory / name).chmod(0o755)
        monkeypatch.setattr(settings.dependencies.autoproc, 'path', directory)
        settings.dependencies.clear_checks()
        yield
        settings.dependencies.clear_checks()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('policy', [None, CommandPolicy.NICE])
    async def test_process(self, tmp_path, monkeypatch, policy):
        monkeypatch.setattr(settings.dependencies.autoproc, 'policy', policy)
        directory = tmp_path / "it's a run"
        results = await AutoPROCBatchJob(config(directory)).run()
        assert results.error is None
        output = directory / 'autoproc'
        assert results.data == BatchResults(
            stdout=f'process -M {directory / "xtl_autoPROC.dat"} -d {output}\n', stderr='oops\n', return_code=3
        )
        assert (output / 'used.dat').read_text() == (directory / 'xtl_autoPROC.dat').read_text()
        assert (directory / 'truncate-unique.mtz').read_text() == 'iso\n'
        assert (directory / 'summary.html').read_text() == '<a href="autoproc/a.log">a</a>\n'

    @pytest.mark.asyncio
    async def test_workflow(self, tmp_path):
        directory = tmp_path / 'run'
        results = await AutoPROCWorkflowBatchJob(workflow_config(directory)).run()
        assert results.error is None
        macro, output = directory / 'xtl_autoPROC.dat', directory / 'autoproc'
        assert results.data.stdout == f'aP_wf_process -i /raw/x.nml -M {macro} -o {output}\n'
        assert (directory / 'truncate-unique.mtz').exists()

    @pytest.mark.asyncio
    async def test_both_steps(self, tmp_path):
        sweep = {'directory': '/raw', 'template': 'x_####.cbf', 'first_image': 1, 'last_image': 5}
        for job_cls, config_ in (
            (AutoPROCProcessJob, AutoPROCProcessJobConfig(sweeps=[sweep], job_directory=tmp_path / 'a')),
            (
                AutoPROCProcessWFJob,
                AutoPROCProcessWFJobConfig(sweeps=[sweep], nml_file='/raw/x.nml', job_directory=tmp_path / 'b'),
            ),
        ):
            results = await job_cls(config_).run()
            assert results.error is None
            assert results.data['results'].outcome == 'isotropic_only'  # whatever the return code
            assert read_record(config_.job_directory).status == 'succeeded'


class TestLinks:
    @pytest.mark.parametrize(
        'link, expected',
        [
            ('a.log', 'autoproc/a.log'),
            ('./a.log', 'autoproc/./a.log'),
            ('sub/a.html#b', 'autoproc/sub/a.html#b'),
            ('{output}/a.log', 'autoproc/a.log'),
            ('file://{output}/a.log', 'autoproc/a.log'),
            ('{output}_2/a.log', None),  # another directory
            ('/docs/a.html', None),
            ('file:///docs/a.html#b', None),
            ('https://example.com/a', None),
            ('mailto:a@example.com', None),
            ('#a', None),
            ('', None),
        ],
    )
    def test_link(self, link, expected):
        output = Path('/run/autoproc')
        link = link.replace('{output}', output.as_posix())
        for html in (
            '<a href="{}">a</a>',
            "<a class='x' href='{}'>a</a>",
            '<A\nHREF = "{}">',
            '<img src="{}" alt="b">',
        ):
            assert move_links(html.format(link), output) == html.format(link if expected is None else expected)

    def test_other_text_stays(self):
        html = '<script>modal.src = "a.png"; b.href="c"</script><p title="a.log">href="a.log"</p><a name="b">'
        assert move_links(html, Path('/run/autoproc')) == html

    def test_several(self):
        html = '<a href="a.png"><img width="1" src="a.png"></a> <a href="#b">b</a>'
        assert move_links(html, Path('/run/autoproc')) == (
            '<a href="autoproc/a.png"><img width="1" src="autoproc/a.png"></a> <a href="#b">b</a>'
        )

    @skipif_not_linux
    def test_symlink(self, tmp_path):
        (tmp_path / 'real' / 'autoproc').mkdir(parents=True)
        (tmp_path / 'link').symlink_to(tmp_path / 'real')
        html = f'<a href="{(tmp_path / "real").resolve()}/autoproc/a.log">'
        assert move_links(html, tmp_path / 'link' / 'autoproc') == '<a href="autoproc/a.log">'
