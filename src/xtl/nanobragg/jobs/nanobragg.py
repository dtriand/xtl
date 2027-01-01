from pathlib import Path
from typing import Optional

from xtl_core.options import Option
from xtl.assets import ASSETS
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.jobs import BatchJob, SteppedJob, StepSpec
from xtl.jobs.config import BatchJobConfig, SteppedJobConfig
from xtl.jobs.shells import Shell


class NanoBraggBatchJobConfig(BatchJobConfig):
    """
    Configuration for a nanoBragg batch job.
    """

    filename: str = 'nanobragg'
    name: Optional[str] = 'xtl.NanoBraggBatchJob'
    description: Optional[str] = 'nanoBragg batch job'
    templates: dict[Shell, str] = Option(
        default_factory=lambda: {
            Shell.BASH: '__XTL_COMMENT__ Run nanoBragg__XTL_NL__'
            'easyBragg.python __NANOBRAGG_SCRIPT__ --config=__NANOBRAGG_CONFIG__ --stol-dir=__NANOBRAGG_STOL_DIR__ '
            '--output=__NANOBRAGG_OUTPUT_DIR__ __NANOBRAGG_EXTRA_ARGS____XTL_NL__',
            # TODO: Remove WINDOWS
            Shell.CMD: '__XTL_COMMENT__ Run nanoBragg__XTL_NL__'
            'echo __NANOBRAGG_SCRIPT__ --config=__NANOBRAGG_CONFIG__ --stol-dir=__NANOBRAGG_STOL_DIR__ '
            '--output=__NANOBRAGG_OUTPUT_DIR__ __NANOBRAGG_EXTRA_ARGS____XTL_NL__'
            '@echo off __XTL_NL__'
            'for /L %%i in (1,1,9) do (__XTL_NL__'
            '    call echo.>%~dp0image_000%%i.cbf__XTL_NL__'
            '    call echo.>%~dp0image_000%%i.npy__XTL_NL__'
            ') __XTL_NL__',
        },
        desc='Templates for the content of the batch file for different shells',
    )
    input: Path = Option(
        desc='Path to input options JSON file',
    )
    use_gpu: bool = Option(default=False, desc='Use GPU acceleration for nanoBragg')
    debug: bool = Option(default=False, desc='Enable debug mode for nanoBragg')

    def get_extra_args(self) -> str:
        """
        Get extra command-line arguments for nanoBragg based on the configuration.
        """
        extra = []
        if self.use_gpu:
            extra.append('--gpu')
        if self.debug:
            extra.append('--debug')
        extra.append('--fmt=npy --fmt=png')
        return ' '.join(extra).rstrip(' ')

    def get_context(self):
        context = super().get_context()
        context['NANOBRAGG_SCRIPT'] = Path(__file__).parent / 'scripts' / 'nanobragg.py'
        context['NANOBRAGG_CONFIG'] = self.input
        # The script can't look for it, since it runs without xtl
        context['NANOBRAGG_STOL_DIR'] = ASSETS / 'data' / 'stol'
        context['NANOBRAGG_OUTPUT_DIR'] = self.job_directory
        context['NANOBRAGG_EXTRA_ARGS'] = self.get_extra_args()
        return context


class NanoBraggBatchJob(BatchJob[NanoBraggBatchJobConfig]):
    _job_prefix = 'xtl_nanobragg'
    _directory_mode = DirectoryMode.PERMANENT
    _dependencies = {'easybragg'}


class NanoBraggJobConfig(SteppedJobConfig): ...


class NanoBraggJob(SteppedJob[NanoBraggJobConfig]):
    _job_prefix = 'xtl_nanobragg'
    _steps = (
        StepSpec(
            name='nanobragg_batch',
            desc='Run nanoBragg batch job',
            job_cls=NanoBraggBatchJob,
            config_cls=NanoBraggBatchJobConfig,
            post_processor=lambda results, ctx: {
                'cbf': NanoBraggJob.glob_files(ctx.step.config.job_directory, '*.cbf'),
                'npy': NanoBraggJob.glob_files(ctx.step.config.job_directory, '*.npy'),
                'png': NanoBraggJob.glob_files(ctx.step.config.job_directory, '*.png'),
            },
        ),
    )

    @staticmethod
    def glob_files(path: Path, pattern: str) -> list[Path]:
        return sorted(list(Path(path).glob(pattern)))
