"""
The jobs that run autoPROC.
"""

import asyncio
from pathlib import Path
import re
import shutil
from typing import Any

from pydantic import ConfigDict

from xtl.diffraction.images.sweeps import ImageSweep
from xtl.diffraction.jobs.gphl.autoproc.inputs import AutoPROCInput, AutoPROCInputBase, AutoPROCWorkflowInput
from xtl.diffraction.jobs.gphl.autoproc.results import FILES, RESULTS_NAME, AutoPROCResults
from xtl.jobs.config import BatchJobConfig, JobConfig, SteppedJobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.jobs import BatchJob, Job, SteppedJob
from xtl.jobs.provenance import ArtifactRef, artifact
from xtl.jobs.results import BatchResults, JobResults
from xtl.jobs.shells import Shell
from xtl.jobs.steps import StepSpec
from xtl_core.options import Option
from xtl_core.utils.paths import absolute_path

MACRO_NAME = 'xtl_autoPROC.dat'
"""File name of the macro that is given to autoPROC."""


class AutoPROCBatchJobConfigBase(AutoPROCInputBase, BatchJobConfig):
    """What the configurations of the batch jobs have in common."""

    # NB: The computed fields of a batch job are in its JSON, and would be errors when it is read back
    model_config = ConfigDict(extra='ignore')

    name: str | None = Option(default='xtl.autoproc', desc='Name of the batch job')
    description: str | None = Option(default='autoPROC batch job', desc='Description of the batch job')
    # NB: A single command, since a policy such as `nice` fails on shell builtins
    templates: dict[Shell, str] = Option(
        default_factory=lambda: {
            Shell.BASH: (
                '# Run autoPROC__XTL_NL__'  # keeps the lines apart
                '__AUTOPROC_EXEC__ __AUTOPROC_ARGS__'
            )
        },
        desc='Templates for the content of the batch file for different shells',
    )

    @property
    def macro_file(self) -> Path:
        """
        The macro file that is given to autoPROC.

        :raises ValueError: If the job directory has no path yet, as before the start of a job in a run directory.
        """
        return absolute_path(self._get_directory()) / MACRO_NAME

    @property
    def nml_copy(self) -> Path | None:
        """The copy of the namelist file that the job writes for the program, if it needs one."""
        return None

    @property
    def output_directory(self) -> Path:
        """
        The directory that autoPROC creates for its output.

        :raises ValueError: If the job directory has no path yet, as before the start of a job in a run directory.
        """
        return absolute_path(self._get_directory()) / 'autoproc'

    @property
    def copies(self) -> dict[str, Path]:
        """
        Where the main results are copied to, by their role in :attr:`AutoPROCResults.files
        <xtl.diffraction.jobs.gphl.autoproc.results.AutoPROCResults.files>`.

        :raises ValueError: If the job directory has no path yet, as before the start of a job in a run directory.
        """
        directory = self.output_directory.parent
        prefix = f'{self.options.mtz.dataset_name}_' if self.options.mtz.dataset_name else ''
        return {
            **{role: directory / f'{prefix}{FILES[role]}' for role in ('mtz.iso', 'mtz.aniso')},
            **{role: directory / FILES[role] for role in ('report.iso', 'report.aniso', 'summary')},
            **{f'dat.{id_}': directory / f'{id_}.dat' for id_ in self.sweep_ids},
        }

    def get_context(self) -> dict:
        return super().get_context() | {
            'AUTOPROC_EXEC': self.program,
            'AUTOPROC_ARGS': self.command_args(self.macro_file, self.output_directory),
        }


class AutoPROCBatchJobConfig(AutoPROCInput, AutoPROCBatchJobConfigBase):
    """Configuration of :class:`AutoPROCBatchJob`."""

    model_config = ConfigDict(extra='ignore')

    filename: str = Option(default='process', desc='Batch file name (without extension)')


class AutoPROCWorkflowBatchJobConfig(AutoPROCWorkflowInput, AutoPROCBatchJobConfigBase):
    """Configuration of :class:`AutoPROCWorkflowBatchJob`."""

    model_config = ConfigDict(extra='ignore')

    filename: str = Option(default='process_wf', desc='Batch file name (without extension)')

    @property
    def nml_copy(self) -> Path | None:
        """
        The copy of the namelist file with the new paths of the images. ``None`` without ``nml_replace``: the
        program then reads the file itself.

        :raises ValueError: If the job directory has no path yet, as before the start of a job in a run directory.
        """
        if self.nml_replace is None:
            return None
        return absolute_path(self._get_directory()) / self.nml_file.name

    def command_args(self, macro: Path, output: Path) -> list[str | Path]:
        return ['-i', self.nml_copy or self.nml_file, '-M', macro, '-o', output]


class AutoPROCBatchJobBase(BatchJob[AutoPROCBatchJobConfigBase]):
    """
    Runs a program of autoPROC, and copies its main results from its output directory to the job
    directory. The job doesn't fail if autoPROC does: what it wrote tells how far it got (see
    :class:`~xtl.diffraction.jobs.gphl.autoproc.results.AutoPROCResults`).
    """

    _job_prefix = 'xtl_autoproc'
    _directory_mode = DirectoryMode.PERMANENT
    _dependencies = {'autoproc'}

    async def _execute(self) -> Any | None:
        await asyncio.to_thread(self._write_nml)
        await asyncio.to_thread(self._write_macro)
        results = await super()._execute()
        await asyncio.to_thread(self._copy_results)
        return results

    def _check_results(self, results: BatchResults) -> None:
        # Whether the run succeeded is judged by its output files
        if results.return_code != 0:
            self.logger.warning('%s ended with return code %d', self.config.program, results.return_code)

    def _write_nml(self) -> None:
        """
        Write the copy of the namelist file, if the program needs one.

        :raises ValueError: If its images aren't those of the job, *e.g.* because the file was edited since.
        """
        cfg = self.config
        if cfg.nml_copy is None:
            return
        # NB: Needs `f90nml`, which other runs don't
        from xtl.diffraction.jobs.gphl.nml import read_workflow_sweeps, write_replaced_nml

        write_replaced_nml(cfg.nml_file, cfg.nml_copy, cfg.nml_replace)
        written = [sweep.images for sweep in read_workflow_sweeps(cfg.nml_copy)]

        def images(sweeps: list[ImageSweep]) -> list[tuple]:
            return [(sweep.directory, sweep.template, sweep.first_image, sweep.last_image) for sweep in sweeps]

        if images(written) != images(cfg.sweeps):
            raise ValueError(f'The sweeps in {cfg.nml_file} are not those of this run. Was the file changed?')

    def _write_macro(self) -> None:
        # Fails if the file exists, as for the batch file
        with self.config.macro_file.open('x', encoding='utf-8', newline='\n') as f:
            f.write(self.config.to_macro())

    def _copy_results(self) -> None:
        """
        Copy the main results next to the output directory, as far as they exist. One that can't
        be copied is reported, and is still in the output directory.
        """
        output = self.config.output_directory
        for role, target in self.config.copies.items():
            source = output / FILES.get(role, target.name)
            try:
                if not source.exists():
                    self.logger.debug('autoPROC did not write %s', source)
                elif role == 'summary':
                    # Bytes that aren't UTF-8 stay as they are
                    html = source.read_bytes().decode('utf-8', errors='surrogateescape')
                    target.write_bytes(move_links(html, output).encode('utf-8', errors='surrogateescape'))
                else:
                    shutil.copy(source, target)
            except OSError as e:
                self.logger.warning('Failed to copy %s to %s: %s', source, target, e)

    def _provenance_inputs(self) -> list[ArtifactRef]:
        return input_artifacts(self.config)

    def _provenance_outputs(self, result: Any) -> list[ArtifactRef]:
        cfg = self.config
        return [
            *super()._provenance_outputs(result),
            artifact(cfg.macro_file, 'macro'),
            *([artifact(cfg.nml_copy, 'nml')] if cfg.nml_copy is not None else []),
            *(artifact(path, role) for role, path in cfg.copies.items()),
        ]


class AutoPROCBatchJob(AutoPROCBatchJobBase, BatchJob[AutoPROCBatchJobConfig]):
    """Runs ``process`` of autoPROC, see :class:`AutoPROCBatchJobBase`."""

    _programs = {AutoPROCInput.program}


class AutoPROCWorkflowBatchJob(AutoPROCBatchJobBase, BatchJob[AutoPROCWorkflowBatchJobConfig]):
    """Runs ``aP_wf_process`` of autoPROC, see :class:`AutoPROCBatchJobBase`."""

    _job_prefix = 'xtl_autoproc_wf'
    _programs = {AutoPROCWorkflowInput.program}


class AutoPROCSummaryJobConfig(JobConfig):
    """Configuration of :class:`AutoPROCSummaryJob`: where a run of autoPROC left its output."""

    output_directory: Path = Option(desc='The directory that autoPROC wrote its output to')
    sweep_ids: list[str] = Option(min_length=1, desc='IDs of the sweeps in autoPROC, in the order they were given')
    stdout: Path | None = Option(
        default=None, desc="File with autoPROC's standard output, for its version if the log files don't tell it"
    )


class AutoPROCSummaryJob(Job[AutoPROCSummaryJobConfig]):
    """
    Reads the log files of a run of autoPROC, and saves its results in the job directory, as
    :data:`~xtl.diffraction.jobs.gphl.autoproc.results.RESULTS_NAME`. The job doesn't fail if
    autoPROC did: the ``outcome`` of the results tells how far it got.
    """

    _job_prefix = 'xtl_autoproc_summary'
    _directory_mode = DirectoryMode.PERMANENT

    async def _execute(self) -> AutoPROCResults:
        # In a thread, since the files can be on a slow disk
        results = await asyncio.to_thread(self._summarize, self.config, self.directory / RESULTS_NAME)
        if results.outcome == 'failed':
            self.logger.warning('autoPROC wrote no merged reflections')
            return results  # most files are missing then
        if results.outcome == 'isotropic_only':
            self.logger.warning('autoPROC wrote only the isotropic reflections')
        if results.problems:
            self.logger.warning(
                'Some results could not be read: %s',
                '; '.join(f'{problem.file}: {problem.message}' for problem in results.problems[:5])
                + (f'; and {len(results.problems) - 5} more' if len(results.problems) > 5 else ''),
            )
        return results

    @staticmethod
    def _summarize(cfg: AutoPROCSummaryJobConfig, file: Path) -> AutoPROCResults:
        results = AutoPROCResults.from_directory(cfg.output_directory, cfg.sweep_ids, cfg.stdout)
        results.to_json(file)
        return results

    def _provenance_outputs(self, result: AutoPROCResults | None) -> list[ArtifactRef]:
        return [artifact(self.directory / RESULTS_NAME, 'results')]

    def _provenance_metrics(self, result: AutoPROCResults | None) -> dict[str, Any]:
        return result.metrics() if result is not None else {}

    def _provenance_versions(self, result: AutoPROCResults | None) -> dict[str, str | None]:
        return result.versions if result is not None else {}


class AutoPROCProcessJobConfigBase(AutoPROCInputBase, SteppedJobConfig):
    """What the configurations of the stepped jobs have in common."""


class AutoPROCProcessJobConfig(AutoPROCInput, AutoPROCProcessJobConfigBase):
    """Configuration of :class:`AutoPROCProcessJob`."""


class AutoPROCProcessWFJobConfig(AutoPROCWorkflowInput, AutoPROCProcessJobConfigBase):
    """Configuration of :class:`AutoPROCProcessWFJob`."""


def process_steps(name: str, job_cls: type[AutoPROCBatchJobBase]) -> tuple[StepSpec, ...]:
    """
    The steps of a run: the program, then the summary of its output.

    :param name: Name of the step that runs the program.
    :param job_cls: The job that runs the program.
    """
    return (
        StepSpec(
            name=name,
            desc='Run autoPROC, and copy its main results',
            job_cls=job_cls,
            config_cls=job_cls._config_class,
            # As dicts, so that `steps` can override single options
            dynamic_defaults=lambda ctx: {
                name: value
                for name, value in ctx.parent.config.to_dict().items()
                if name not in SteppedJobConfig.model_fields
            },
            # From the configuration that the step ran with
            post_processor=lambda results, ctx: {
                'output_directory': ctx.step.config.output_directory,
                'sweep_ids': ctx.step.config.sweep_ids,
                'copies': ctx.step.config.copies,
                'stdout': ctx.step.config.stdout,
                'stderr': ctx.step.config.stderr,
                **({'nml': ctx.step.config.nml_copy} if ctx.step.config.nml_copy is not None else {}),
            },
        ),
        StepSpec(
            name='summary',
            desc='Read the log files, and save the results',
            job_cls=AutoPROCSummaryJob,
            config_cls=AutoPROCSummaryJobConfig,
            dynamic_defaults=lambda ctx: {name: ctx.data[name] for name in ('output_directory', 'sweep_ids', 'stdout')},
            post_processor=lambda results, ctx: {'results': results.data},
        ),
    )


class AutoPROCProcessJobBase(SteppedJob[AutoPROCProcessJobConfigBase]):
    """
    Runs a program of autoPROC in its first step, and saves a summary of its results in
    ``2_summary``. The job succeeds if autoPROC wrote merged reflections, whether anisotropic or
    only isotropic: ``data['results']`` has its :class:`AutoPROCResults
    <xtl.diffraction.jobs.gphl.autoproc.results.AutoPROCResults>`, also after it failed.
    """

    _job_prefix = 'xtl_process'
    _provenance = True

    async def _execute(self) -> tuple[dict[str, JobResults | None], dict[str, Any]]:
        steps, data = await super()._execute()
        results: AutoPROCResults | None = data.get('results')  # None if a step failed
        if results is not None and results.outcome == 'failed':
            see = results.path('summary') if 'summary' in results.files else data['stdout']
            raise RuntimeError(f'autoPROC wrote no merged reflections, see {see}')
        return steps, data

    @property
    def _results(self) -> AutoPROCResults | None:
        # NB: The hooks get no result after a failure, but the data of the steps are still here
        return self._progress[1].get('results')

    def _provenance_inputs(self) -> list[ArtifactRef]:
        return input_artifacts(self.config)

    def _provenance_outputs(self, result: Any) -> list[ArtifactRef]:
        """The logs, the namelist file if it was changed, and the results; of a result that was copied, the copy."""
        data = self._progress[1]
        outputs = [artifact(data[name], name) for name in ('stdout', 'stderr', 'nml') if name in data]
        if (results := self._results) is None:
            return outputs
        steps = self._progress[0]
        outputs.append(artifact(steps['summary'].job_directory / RESULTS_NAME, 'results'))
        for role in results.files:
            copy = data['copies'].get(role)
            outputs.append(artifact(copy if copy is not None and copy.exists() else results.path(role), role))
        return outputs

    def _provenance_metrics(self, result: Any) -> dict[str, Any]:
        return self._results.metrics() if self._results is not None else {}

    def _provenance_versions(self, result: Any) -> dict[str, str | None]:
        return self._results.versions if self._results is not None else {}


class AutoPROCProcessJob(AutoPROCProcessJobBase, SteppedJob[AutoPROCProcessJobConfig]):
    """
    Processes sweeps with ``process`` of autoPROC, in ``1_process``, see
    :class:`AutoPROCProcessJobBase`.
    """

    _steps = process_steps('process', AutoPROCBatchJob)


class AutoPROCProcessWFJob(AutoPROCProcessJobBase, SteppedJob[AutoPROCProcessWFJobConfig]):
    """
    Processes the sweeps of a workflow with ``aP_wf_process`` of autoPROC, in
    ``1_process_wf``, see :class:`AutoPROCProcessJobBase`.
    """

    _job_prefix = 'xtl_process_wf'
    _steps = process_steps('process_wf', AutoPROCWorkflowBatchJob)


def input_artifacts(cfg: AutoPROCInputBase) -> list[ArtifactRef]:
    """
    The files that autoPROC is given, for the record of a run. The images of a sweep are a single
    item: their directory, or the HDF5 master file.
    """
    inputs = []
    for id_, sweep in zip(cfg.sweep_ids, cfg.sweeps):
        meta = {'sweep_id': id_, 'template': sweep.template}
        meta |= {'first_image': sweep.first_image, 'last_image': sweep.last_image, 'missing': sweep.missing_ranges}
        path = sweep.directory / sweep.template if sweep.is_hdf5 else sweep.directory
        inputs.append(artifact(path, 'images', meta={k: v for k, v in meta.items() if v not in (None, [])}))
    if isinstance(cfg, AutoPROCWorkflowInput):
        inputs.append(artifact(cfg.nml_file, 'nml'))
    for role, mtz in (('mtz.reference', cfg.options.reference_mtz), ('mtz.rfree', cfg.options.rfree_mtz)):
        if mtz is not None:
            inputs.append(artifact(mtz, role))
    # The others are names of built-in macros
    return inputs + [artifact(macro, 'macro') for macro in cfg.options.macros if Path(macro).is_file()]


_LINK = re.compile(r"""(<(?:a|img)\b[^>]*?\s(?:href|src)\s*=\s*)(["'])(.*?)\2""", re.IGNORECASE | re.DOTALL)
_NOT_A_FILE = re.compile(r'$|[#/?]|[a-z][a-z0-9+.-]*:', re.IGNORECASE)


def move_links(html: str, directory: Path) -> str:
    """
    Change the links and images of an HTML page in a directory, for a copy of the page in the
    parent directory. autoPROC writes them relative to the directory, or at times as absolute paths;
    both become relative to the parent. Links to anywhere else stay as they are.

    :param html: The page.
    :param directory: The directory that the page was written for.
    """
    # autoPROC may have followed symlinks
    directories = {directory.as_posix(), directory.resolve().as_posix()}
    absolute = tuple(f'{scheme}{path}/' for path in directories for scheme in ('', 'file://'))

    def move(match: re.Match) -> str:
        start, quote, link = match.groups()
        for path in absolute:
            if link.startswith(path):
                link = link[len(path) :]
                break
        else:
            if _NOT_A_FILE.match(link):
                return match[0]
        return f'{start}{quote}{directory.name}/{link}{quote}'

    return _LINK.sub(move, html)
