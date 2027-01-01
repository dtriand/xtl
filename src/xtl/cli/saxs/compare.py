from pathlib import Path

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO


app = typer.Typer()


@app.command('compare', short_help='Compare two or more datasets')
@examples(
    Example('sample1.dat sample2.dat'),
    Example('sample*.dat -a 0.05', desc='Relax similarity level'),
    Example('sample*.dat --csv', desc='Print output as CSV'),
)
@exit_codes({ExitCode.USAGE: 'Only one dataset was given (at least two are needed)'})
@attach_console(jobs=True, requires=['atsas'])
async def cli_saxs_compare(
    datafiles: list[Path] = typer.Argument(
        ..., metavar='FILE(S)', exists=True, dir_okay=False, show_default=False, help='Data files to compare'
    ),
    alpha: float = typer.Option(0.01, '--alpha', '-a', min=0, max=1, help='Significance level for clique search'),
    csv_output: bool = typer.Option(False, '--csv', help='Output results as CSV instead of a tree view'),
    *,
    console: ConsoleIO,
):
    """
    Compare two or more SAXS datasets using {atsas} {atsas:datcmp}.
    """
    from xtl.scattering.jobs.compare import SAXSCompareJob, SAXSCompareJobConfig

    if len(datafiles) < 2:
        console.print_plain('Error: At least two datasets are needed for a comparison', style='error', stderr=True)
        raise typer.Exit(ExitCode.USAGE)

    config = SAXSCompareJobConfig(
        files=datafiles,
        steps={
            'datcmp_batch': {
                'options': {
                    'alpha': alpha,
                }
            }
        },
    )
    async with console.get_pool('simple') as pool:
        pool.submit(SAXSCompareJob, configs=config)
        results = await pool.launch('all')

    results = results[0]
    if not results or not results.success:
        message = 'The job completed unsuccessfully.'
        # None if the job failed before it made one
        if results and results.job_directory:
            message += f' Inspect job output: {results.job_directory}'
        console.print_plain(message, style='logging.level.error', stderr=True)
        return

    cliques = results.data['cliques']
    if csv_output:
        from xtl_core.containers.tables import Table

        no_columns = len(cliques[0]) + 1
        table = Table(headers=['Clique', 'Files'] + [''] * (no_columns - 1))
        for i, clique in enumerate(cliques):
            if len(clique) < no_columns:
                clique += [''] * (no_columns - len(clique))
            table.add_row([i + 1] + clique)

        console.print_plain(table.to_csv(header_char='# ').removesuffix('\n'))
    else:
        from rich.tree import Tree

        tree = Tree('[secondary]Datasets[/]')
        for i, lineage in enumerate(cliques):
            branch = tree.add(f'[bold][success]Clique #{i + 1:,}[/][/]')
            for file in lineage:
                branch.add(file.name)
        console.print(tree)

        console.print(f'\nNumber of unique merging cliques: [muted]{len(cliques):,}[/]', highlight=False)
        console.print(f'Longest clique: [muted]#1 ({len(cliques[0])}/{len(datafiles)} datasets)[/]', highlight=False)

    return
