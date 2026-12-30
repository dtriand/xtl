"""
For data that were collected with the Global Phasing workflow, which writes a namelist file, ``stratcal_gen.nml``, with
all sweeps of a crystal and how they belong together. Each file is processed in a run of its own. If the images are not
where the file says, *e.g.* because they were copied from the synchrotron, update it with :cli:`xtl.autoproc v1 fixnml`
first.

The files are given as they are, or in a CSV file with the column ``nml_file`` (:cli:`xtl.autoproc options` lists the
others that it can have). All images are looked for first, and nothing starts if there is a problem with any file. The
runs are then shown with their directories, and start after a question, unless ``--yes`` is given. Without a terminal,
*e.g.* in a batch job, ``--yes`` is needed.

Each run gets a new directory, ``xtl_process_wf_run01`` and so on, so earlier results are never replaced. It is in a
directory named after the images of the first sweep, within ``--out-dir``. With ``--raw-dir``, the results are in the same
folders below ``--out-dir`` as the images are below ``--raw-dir``.

``--dry`` only shows the runs, and asks whether to print their macro files too; with ``--yes`` they are printed without
asking. It also works without autoPROC, and on every operating system.
"""

from pathlib import Path

import typer

from xtl.cli.autoproc._helpers.flags import RunFlags, get_run_flags
from xtl.cli.autoproc._helpers.planning import plan_runs, print_macros
from xtl.cli.autoproc._helpers.running import start_runs
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.decorators import attach_hook
from xtl.cli.utilities.examples import CsvFile, Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.utils.strings import count_noun


app = typer.Typer()


@app.command('process_wf', short_help='Process Global Phasing workflows with autoPROC')
@examples(
    Example('stratcal_gen.nml', 'stratcal_gen.nml --dry  # only show what would run', desc='Process a workflow'),
    Example('datasets.csv', desc='Process multiple workflows from a CSV file'),
    CsvFile(
        'datasets.csv',
        '# nml_file',
        '/path/to/xtal1/stratcal_gen.nml',
        '/path/to/xtal2/stratcal_gen.nml',
        desc='The first line of a CSV file should start with a # and contain the column headers. The simplest file is:',
    ),
    Example(
        'datasets.csv -o processed --label highres -n 2 --yes',
        desc='Label the output folder and process two runs at a time',
    ),
    Example(
        'datasets.csv -i raw -o processed --out-subdir results',
        desc='Keep the folder structure of the raw data',
        notes='Images:   raw/[i]visit1[/i]/[i]xtal1[/i]/xtal1_00001.cbf.gz\nResults:  processed/[i]visit1[/i]/[i]xtal1[/i]/results/xtl_process_wf_run01/',
    ),
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'A CSV file was given together with other files',
            'The ``--label`` has characters that it can not have',
        ],
        ExitCode.INPUT: [
            'The CSV file or a namelist file was not found, or is not valid',
            'Images, MTZ files or macro files were not found',
            'autoPROC can not process some of the images, *e.g.* because of a comma in their path',
        ],
        ExitCode.OUTPUT: ['The run list file could not be created (nothing was started)'],
    }
)
@attach_console(yes=True, jobs=True, requires=['autoproc:aP_wf_process'], systems=['linux'], check=False)
@attach_hook(get_run_flags, hook_output='flags')
async def cli_autoproc_process_wf(
    datasets: list[Path] = typer.Argument(
        ..., metavar='DATASET(S)', show_default=False, help='Namelist files of workflows, or a single CSV file'
    ),
    *,
    flags: RunFlags,
    console: ConsoleIO,
):
    """
    Process one or more Global Phasing workflows with {autoproc} {autoproc:aP_wf_process}.
    """
    if not flags.dry:
        console.check_requirements()
    planned = await plan_runs(
        console, datasets, flags.paths, flags.options, workflow=True, label=flags.label, h5_path=flags.h5_path
    )
    if flags.dry:
        print_macros(console, planned)
        return
    console.confirm_or_exit(f'Start {count_noun(len(planned), "run")}?')
    await start_runs(console, planned, max_jobs=flags.max_jobs, csv_dir=flags.csv_dir)
