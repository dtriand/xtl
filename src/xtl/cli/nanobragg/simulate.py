import shutil
from pathlib import Path

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import CLIGroup, ExitCode
from xtl.tui.console import ConsoleIO

app = typer.Typer()


@app.command('simulate', short_help='Run a nanoBragg simulation')
@examples(
    Example('options.json'),
    Example('options.json -r reflections.mtz', desc='Override reflections file'),
    Example('options.json --gpu', desc='Toggle GPU acceleration'),
)
@exit_codes(
    {
        ExitCode.INPUT: [
            'The options file is not a ``.json`` or ``.toml`` file',
            'The options file could not be read, or some of its options are invalid',
        ],
        ExitCode.OUTPUT: 'The output directory already exists (``--force`` deletes it, with everything in it)',
    }
)
@attach_console(jobs=True, requires=['easybragg'])
async def cli_nanobragg_simulate(
    options_file: Path = typer.Argument(
        ...,
        exists=True,
        help='Path to the nanoBragg options file',
    ),
    mtz: Path = typer.Option(
        None,
        '-r',
        '--reflections',
        exists=True,
        rich_help_panel='Simulation',
        help='Path to the reflections file (overrides the one from the config file)',
    ),
    use_gpu: bool = typer.Option(
        False, '--gpu', is_flag=True, rich_help_panel='Simulation', help='Use GPU for simulation (if available)'
    ),
    output_dir: Path = typer.Option(
        '.', '-o', '--output', exists=False, rich_help_panel=CLIGroup.OUTPUT, help='Path to the output directory'
    ),
    force: bool = typer.Option(
        False,
        '-f',
        '--force',
        is_flag=True,
        rich_help_panel=CLIGroup.OUTPUT,
        help='Force overwrite of output directory if it already exists',
    ),
    *,
    console: ConsoleIO,
):
    """
    Run a nanoBragg simulation based on the provided [magenta]options.json[/] file.
    """
    from xtl.nanobragg.jobs.nanobragg import NanoBraggJob, NanoBraggJobConfig
    from xtl.nanobragg.config import NanoBraggOptions

    if options_file.suffix not in ['.json', '.toml']:
        console.print('Options file must be JSON or TOML', style='red')
        raise typer.Exit(ExitCode.INPUT)

    try:
        if options_file.suffix == '.json':
            options = NanoBraggOptions.from_json(options_file)
        elif options_file.suffix == '.toml':
            options = NanoBraggOptions.from_toml(options_file)
    except Exception as e:
        console.print_traceback(e, message=f'Error: Failed to read config file {options_file}')
        raise typer.Exit(ExitCode.INPUT)

    if mtz:
        mtz = mtz.resolve()
        console.print(f'Using reflections from: [dim]{mtz}[/dim]')
        options.structure.reflections = mtz

    output_dir = output_dir.resolve()
    if output_dir.exists():
        if force:
            console.print(f'Overwriting existing output directory: [dim]{output_dir}[/dim]', style='yellow')
            shutil.rmtree(output_dir)
        else:
            console.print(f'Output directory already exists: {output_dir}\nUse --force to overwrite.', style='red')
            raise typer.Exit(ExitCode.OUTPUT)

    # TODO: Propagate job_options to NanoBraggJob
    config = NanoBraggJobConfig(
        job_directory=output_dir,
        steps={
            'nanobragg_batch': {
                'input': options.to_json(output_dir / 'nanobragg_options.json'),
                'use_gpu': use_gpu,
                'debug': console.debug,
            }
        },
    )

    async with console.get_pool() as pool:
        pool.submit(NanoBraggJob, configs=[config])
        # TODO: Progress tracking for nanoBragg job
        (result,) = await pool.launch()
    if not result or not result.success:
        console.print_plain(f'Simulation failed, its files are in: {output_dir}', style='red', stderr=True)
        return
    console.print(f'Simulation completed successfully, images saved to: [dim]{output_dir}[/dim]', style='green')
