"""
Jobs with a stand-in for autoPROC. They are defined at module level, so that worker processes
can import them; don't import ``tests.conftest`` here (see ``tests.jobs.helpers``).
"""

import shutil

from xtl.diffraction.jobs.gphl.autoproc.jobs import (
    AutoPROCBatchJobBase,
    AutoPROCBatchJobConfig,
    AutoPROCProcessJobBase,
    AutoPROCProcessJobConfig,
    AutoPROCProcessWFJob,
    AutoPROCProcessWFJobConfig,
    AutoPROCWorkflowBatchJobConfig,
    process_steps,
)
from xtl.jobs.jobs import BatchJob, SteppedJob
from xtl.jobs.results import BatchResults


class CopiesOutput(BatchJob[AutoPROCBatchJobConfig]):
    """Instead of running a program, copies the output that is next to the images, if there is any."""

    async def _execute(self) -> BatchResults:
        cfg = self.config
        source = cfg.sweeps[0].directory / 'autoproc'
        if source.exists():
            shutil.copytree(source, cfg.output_directory)
        cfg.stdout.write_text('\n      Version:  1.2.3\n')
        cfg.stderr.touch()
        results = BatchResults(stdout='', stderr='', return_code=0)
        self._check_results(results)
        return results


class StandInBatchJob(AutoPROCBatchJobBase, CopiesOutput, BatchJob[AutoPROCBatchJobConfig]):
    _dependencies = frozenset()


class StandInWorkflowBatchJob(AutoPROCBatchJobBase, CopiesOutput, BatchJob[AutoPROCWorkflowBatchJobConfig]):
    _dependencies = frozenset()


class StandInProcessJob(AutoPROCProcessJobBase, SteppedJob[AutoPROCProcessJobConfig]):
    _steps = process_steps('process', StandInBatchJob)


class StandInProcessWFJob(AutoPROCProcessJobBase, SteppedJob[AutoPROCProcessWFJobConfig]):
    _job_prefix = AutoPROCProcessWFJob._job_prefix
    _steps = process_steps('process_wf', StandInWorkflowBatchJob)
