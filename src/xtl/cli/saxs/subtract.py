from collections import Counter
import os
from pathlib import Path

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.cli.utilities.io import resolve_paths_or_glob
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.utils.strings import count_noun


app = typer.Typer()


@app.command('subtract', short_help='Perform background subtractions')
@examples(
    Example('sample.dat -b background.dat'),
    Example('sample1.dat sample2.dat -b background.dat', desc='Subtract the same background from multiple datasets'),
    Example(
        'sample1.dat -b background1.dat sample2.dat -b background2.dat',
        'sample1.dat sample2.dat --background="background*.dat"  # keep the quotes',
        desc='Subtract a different background from each dataset',
    ),
    notes='Supply either a single background or one for each dataset.',
)
@exit_codes(
    {
        ExitCode.USAGE: [
            'The number of backgrounds does not match the number of datasets (give a single background for all '
            'datasets, or one for each)',
            'Several results would have the same file name, *e.g.* for datasets with the same name in different '
            'directories (subtract them one by one, each with its own ``--output``)',
            'A result would replace one of the given datasets or backgrounds (use another ``--output``)',
        ],
        ExitCode.OUTPUT: [
            'The output directory already has some of the results (use ``--force`` to replace them)',
            'The old results could not be deleted',
        ],
    }
)
@attach_console(jobs=True, requires=['atsas'])
async def cli_saxs_subtract(
    datafiles: list[Path] = typer.Argument(
        ..., metavar='FILE(S)', exists=True, dir_okay=False, show_default=False, help='Data files to subtract from'
    ),
    backgrounds: list[Path] = typer.Option(
        ...,
        '--background',
        '-b',
        show_default=False,
        callback=resolve_paths_or_glob,  # accept paths or glob expressions
        help='Background dataset(s) to subtract from input datasets',
    ),
    output_directory: Path = typer.Option(
        Path.cwd(), '--output', '-o', show_default='cwd', help='Directory for subtracted datasets'
    ),
    force: bool = typer.Option(False, '--force', '-f', help='Replace the results of an earlier subtraction'),
    *,
    console: ConsoleIO,
):
    """
    Subtract a background from one or more SAXS datasets using {atsas} {atsas:datop}.
    """
    from xtl import settings
    from xtl.scattering.jobs.operations import SAXSSubtractJob, SAXSSubtractJobConfig

    if len(backgrounds) == 1:
        backgrounds = [backgrounds[0]] * len(datafiles)
    elif len(backgrounds) != len(datafiles):
        console.print(
            'The number of background files does not match the number of datasets', style='error', stderr=True
        )
        raise typer.Exit(ExitCode.USAGE)

    configs = [
        SAXSSubtractJobConfig(
            input=datafile.absolute(),
            modifier=background.absolute(),
            output=output_directory / f'subtracted_{datafile.stem}_minus_{background.stem}{datafile.suffix}',
        )
        for datafile, background in zip(datafiles, backgrounds)
    ]
    # The jobs run at the same time and would overwrite each other's results. Windows ignores the case of names
    names = Counter(os.path.normcase(config.output.name) for config in configs)
    if clashing := [config for config in configs if names[os.path.normcase(config.output.name)] > 1]:
        console.print_plain('Error: These datasets would have the same output file:', style='error', stderr=True)
        for config in clashing:
            console.print_plain(f'- {config.input} -> {config.output.name}', style='error', stderr=True)
        raise typer.Exit(ExitCode.USAGE)

    given = {path.resolve() for path in (*datafiles, *backgrounds)}
    if replaced := [config.output for config in configs if config.output.resolve() in given]:
        console.print_plain('Error: These input files would be replaced by a result:', style='error', stderr=True)
        for path in replaced:
            console.print_plain(f'- {path.absolute()}', style='error', stderr=True)
        raise typer.Exit(ExitCode.USAGE)

    existing = [config.output for config in configs if config.output.exists()]
    if existing and not force:
        console.print_plain('Error: These results already exist:', style='error', stderr=True)
        for path in existing:
            console.print_plain(f'- {path.absolute()}', style='error', stderr=True)
        console.print_plain('Use --force to replace them.', style='error', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT)
    try:
        # Otherwise, an old result could be taken for that of a failed job
        for path in existing:
            path.unlink()
    except OSError as e:
        console.print_plain(f'Error: Could not delete an old result: {e}', style='error', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e

    # Spawn one batch job per available core
    async with console.get_pool('async', max_jobs=settings.jobs.resources.max_processes) as pool:
        pool.submit(SAXSSubtractJob, configs=configs)
        results = await pool.launch('all')

    failed = [config.input for config, result in zip(configs, results) if not result or not result.success]
    for dataset in failed:
        console.print_plain(f'Subtraction failed for dataset: {dataset}', style='error', stderr=True)
    if len(failed) < len(configs):
        console.print(
            f'Subtracted {count_noun(len(configs) - len(failed), "dataset")} in: {output_directory.absolute()}',
            highlight=False,
        )
