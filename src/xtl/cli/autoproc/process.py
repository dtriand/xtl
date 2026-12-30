"""
The datasets are given as images, one of each sweep, or as a CSV file with a line for each. All images are looked for
first, and nothing starts if there is a problem with any dataset. The runs are then shown with their directories, and
start after a question, unless ``--yes`` is given. Without a terminal, *e.g.* in a batch job, ``--yes`` is needed.

Each run gets a new directory, ``xtl_process_run01`` and so on, so earlier results are never replaced. It is in a
directory named after the images, within ``--out-dir``. With ``--raw-dir``, the results are in the same folders below
``--out-dir`` as the images are below ``--raw-dir``.

Flags are for all datasets; what the CSV file has for a dataset is used instead. :cli:`xtl.autoproc v1 options` lists
the columns that it can have. The finished runs are listed in another CSV file, whose path is printed at the end.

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
from xtl.shared.cli import CLIGroup, ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.utils.strings import count_noun


app = typer.Typer()


def get_merge_flag(
    merge_all: bool = typer.Option(
        False,
        '--merge',
        rich_help_panel=CLIGroup.OUTPUT,
        help='Process all images in a single run, and merge them. In a CSV file, the column group_id does this',
    ),
) -> bool:
    """A hook of its own, attached after the others, so that the flag comes last in its group."""
    return merge_all


@app.command('process', short_help='Process datasets with autoPROC')
@examples(
    Example('xtal1_00001.cbf.gz', desc='Process one dataset by pointing to any of its images'),
    Example(
        'datasets.csv',
        'datasets.csv --dry  # only show what would run',
        desc='Process multiple datasets from a CSV file',
    ),
    CsvFile(
        'datasets.csv',
        '# first_image',
        '/path/to/xtal1_00001.cbf.gz',
        '/path/to/xtal2_00001.cbf.gz',
        desc='The first line of a CSV file should start with a # and contain the column headers. The simplest file is:',
    ),
    Example(
        'datasets.csv -u "78 78 37 90 90 90" -s "P 43 21 2"',
        'datasets.csv -R reference.mtz',
        desc='Give a unit cell and space group, or take them from a reference',
    ),
    Example('sweep1_00001.cbf.gz sweep2_00001.cbf.gz --merge', desc='Merge several sweeps'),
    Example(
        'datasets.csv -o processed --label highres -n 2 --yes',
        desc='Label the output folder and process two runs at a time',
    ),
    Example(
        'datasets.csv -i raw -o processed --out-subdir results',
        desc='Keep the folder structure of the raw data',
        notes='Images:   raw/[i]visit1[/i]/[i]xtal1[/i]/xtal1_00001.cbf.gz\nResults:  processed/[i]visit1[/i]/[i]xtal1[/i]/results/xtl_process_run01/',
    ),
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'A CSV file was given together with other files, or with ``--merge``',
            'A namelist file was given (use ``process_wf``)',
            'The ``--label`` has characters that it can not have',
        ],
        ExitCode.INPUT: [
            'The CSV file was not found, or is not valid',
            'Images, MTZ files or macro files were not found',
            'autoPROC can not process some of the images, *e.g.* because of a comma in their path',
        ],
        ExitCode.OUTPUT: ['The run list file could not be created (nothing was started)'],
    }
)
@attach_console(yes=True, jobs=True, requires=['autoproc:process'], systems=['linux'], check=False)
@attach_hook(get_merge_flag, hook_output='merge')
@attach_hook(get_run_flags, hook_output='flags')
async def cli_autoproc_process(
    datasets: list[Path] = typer.Argument(
        ..., metavar='DATASET(S)', show_default=False, help='An image of each sweep, or a single CSV file'
    ),
    *,
    merge: bool,
    flags: RunFlags,
    console: ConsoleIO,
):
    """
    Process one or more datasets with {autoproc} {autoproc:process}.
    """
    if not flags.dry:
        console.check_requirements()
    planned = await plan_runs(
        console, datasets, flags.paths, flags.options, merge=merge, label=flags.label, h5_path=flags.h5_path
    )
    if flags.dry:
        print_macros(console, planned)
        return
    console.confirm_or_exit(f'Start {count_noun(len(planned), "run")}?')
    await start_runs(console, planned, max_jobs=flags.max_jobs, csv_dir=flags.csv_dir)
