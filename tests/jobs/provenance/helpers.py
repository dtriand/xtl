"""
Jobs that record their runs, shared by the tests of :mod:`xtl.jobs.provenance`.
"""

from pathlib import Path

from xtl.jobs.config import JobConfig, SteppedJobConfig
from xtl.jobs.directories import DirectoryMode
from xtl.jobs.jobs import Job, SteppedJob, StepSpec
from xtl.jobs.provenance import ArtifactRef, artifact
from xtl_core.options import Option


class CopyConfig(JobConfig):
    source: Path = Option(..., desc='File to copy')
    target: Path = Option(..., desc='Where to copy it')
    should_fail: bool = Option(default=False, desc='Raise instead')


class Copies(Job[CopyConfig]):
    """Copies a file; records it as its input and the copy as its output."""

    _provenance = True
    _directory_mode = DirectoryMode.PERMANENT

    async def _execute(self):
        if self.config.should_fail:
            raise ValueError('boom')
        self.config.target.write_bytes(self.config.source.read_bytes())
        return self.config.target.stat().st_size

    def _provenance_inputs(self) -> list[ArtifactRef]:
        return [artifact(self.config.source, 'text')]

    def _provenance_outputs(self, result) -> list[ArtifactRef]:
        return [artifact(self.config.target, 'text.copy')]

    def _provenance_metrics(self, result) -> dict:
        return {'bytes': result} if result is not None else {}


class Plain(Job[CopyConfig]):
    """Neither records its runs nor keeps its files; as a step, it does what its parent does."""

    async def _execute(self):
        self.config.target.write_bytes(self.config.source.read_bytes())

    def _provenance_inputs(self) -> list[ArtifactRef]:
        return [artifact(self.config.source, 'text')]


class TwoCopiesConfig(SteppedJobConfig):
    source: Path = Option(..., desc='File to copy')


class TwoCopies(SteppedJob[TwoCopiesConfig]):
    """Copies a file, then the copy."""

    _provenance = True
    _directory_mode = DirectoryMode.PERMANENT

    _steps = (
        StepSpec(
            name='first',
            job_cls=Plain,
            config_cls=CopyConfig,
            dynamic_defaults=lambda ctx: {
                'source': ctx.parent.config.source,
                'target': ctx.parent.config.job_directory / 'one.txt',
            },
        ),
        StepSpec(
            name='second',
            job_cls=Copies,
            config_cls=CopyConfig,
            dynamic_defaults=lambda ctx: {
                'source': ctx.parent.config.job_directory / 'one.txt',
                'target': ctx.parent.config.job_directory / 'two.txt',
            },
        ),
    )


class TwoCopiesDeclared(TwoCopies):
    """Declares the second copy, which its step wrote, as its output too."""

    def _provenance_outputs(self, result) -> list[ArtifactRef]:
        return [artifact(self.config.job_directory / 'two.txt', 'text.copy')]


def copy_config(tmp_path: Path, source: Path, name: str = 'job', **kwargs) -> CopyConfig:
    return CopyConfig(job_directory=tmp_path / name, source=source, target=tmp_path / f'{name}.txt', **kwargs)
