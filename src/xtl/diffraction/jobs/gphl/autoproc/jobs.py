"""
The jobs that run autoPROC.
"""

import asyncio
from pathlib import Path
import re
import shutil
from typing import Any

from pydantic import ConfigDict

from xtl.diffraction.jobs.gphl.autoproc.inputs import AutoPROCInput, AutoPROCInputBase, AutoPROCWorkflowInput
from xtl.diffraction.jobs.gphl.autoproc.results import FILES, RESULTS_NAME, AutoPROCResults
from xtl.jobs.config import BatchJobConfig, JobConfig
from xtl.jobs.directories import JobDirectoryType, cast_as_job_directory
from xtl.jobs.jobs import BatchJob, Job
from xtl.jobs.results import BatchResults
from xtl.jobs.shells import Shell
from xtl_core.options import Option
from xtl_core.utils.paths import absolute_path

MACRO_NAME = 'xtl_autoPROC.dat'
"""File name of the macro that is given to autoPROC."""


class AutoPROCBatchJobConfigBase(AutoPROCInputBase, BatchJobConfig):
    """What the configurations of the batch jobs have in common."""

    # NB: The computed fields of a batch job are in its JSON, and would be errors when it is read back
    model_config = ConfigDict(extra='ignore')

    job_directory: JobDirectoryType = Option(
        default_factory=lambda: cast_as_job_directory(None, prefix='xtl_autoproc_'),
        desc='Directory for job execution and results',
        cast_as=lambda x: cast_as_job_directory(x, prefix='xtl_autoproc_'),
    )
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

        :raises ValueError: If the job directory is a run directory that isn't claimed yet.
        """
        self._check_claimed()
        return absolute_path(self.job_directory) / MACRO_NAME

    @property
    def output_directory(self) -> Path:
        """
        The directory that autoPROC creates for its output.

        :raises ValueError: If the job directory is a run directory that isn't claimed yet.
        """
        self._check_claimed()
        return absolute_path(self.job_directory) / 'autoproc'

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


class AutoPROCBatchJobBase(BatchJob[AutoPROCBatchJobConfigBase]):
    """
    Runs a program of autoPROC, and copies its main results from its output directory to the job
    directory. The job doesn't fail if autoPROC does: what it wrote tells how far it got (see
    :class:`~xtl.diffraction.jobs.gphl.autoproc.results.AutoPROCResults`).
    """

    _dependencies = {'autoproc'}
    _keep_files = True

    async def _execute(self) -> Any | None:
        await asyncio.to_thread(self._write_macro)
        results = await super()._execute()
        await asyncio.to_thread(self._copy_results)
        return results

    def _check_results(self, results: BatchResults) -> None:
        # Whether the run succeeded is judged by its output files
        if results.return_code != 0:
            self.logger.warning('%s ended with return code %d', self.config.program, results.return_code)

    def _write_macro(self) -> None:
        # Fails if the file exists, as for the batch file
        with self.config.macro_file.open('x', encoding='utf-8', newline='\n') as f:
            f.write(self.config.to_macro())

    def _copy_results(self) -> None:
        """
        Copy the main results next to the output directory, as far as they exist. One that can't
        be copied is reported, and is still in the output directory.
        """
        cfg = self.config
        output = cfg.output_directory
        prefix = f'{cfg.options.mtz.dataset_name}_' if cfg.options.mtz.dataset_name else ''
        names = {FILES[role]: prefix + FILES[role] for role in ('mtz.iso', 'mtz.aniso')}
        names |= {FILES[role]: FILES[role] for role in ('report.iso', 'report.aniso', 'summary')}
        names |= {f'{id_}.dat': f'{id_}.dat' for id_ in cfg.sweep_ids}
        for name, new_name in names.items():
            source, target = output / name, output.parent / new_name
            try:
                if not source.exists():
                    self.logger.debug('autoPROC did not write %s', source)
                elif name == FILES['summary']:
                    # Bytes that aren't UTF-8 stay as they are
                    html = source.read_bytes().decode('utf-8', errors='surrogateescape')
                    target.write_bytes(move_links(html, output).encode('utf-8', errors='surrogateescape'))
                else:
                    shutil.copy(source, target)
            except OSError as e:
                self.logger.warning('Failed to copy %s to %s: %s', source, target, e)


class AutoPROCBatchJob(AutoPROCBatchJobBase, BatchJob[AutoPROCBatchJobConfig]):
    """Runs ``process`` of autoPROC, see :class:`AutoPROCBatchJobBase`."""

    _programs = {AutoPROCInput.program}


class AutoPROCWorkflowBatchJob(AutoPROCBatchJobBase, BatchJob[AutoPROCWorkflowBatchJobConfig]):
    """Runs ``aP_wf_process`` of autoPROC, see :class:`AutoPROCBatchJobBase`."""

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

    _creates_directory = True
    _keep_files = True

    async def _execute(self) -> AutoPROCResults:
        if self.config is None or self.directory is None:
            raise ValueError(f'{type(self).__name__} requires a config object with a `job_directory`')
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
