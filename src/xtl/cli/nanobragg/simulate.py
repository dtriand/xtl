from pathlib import Path
import re

import typer

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import CLIGroup, ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.utils.strings import count_noun

app = typer.Typer()

OPTIONS_FILE = 'nanobragg_options.json'
"""The copy of the options that a simulation writes in the output directory"""

IMAGES_DIRECTORY = '1_nanobragg_batch'
"""Where the images are in the output directory: the directory of the first step of ``NanoBraggJob``"""

_RESULTS = re.compile(r'nanobragg\.(sh|bat|stdout\.log|stderr\.log)|image_\d+\.(npy|png)', re.ASCII)


def find_results(output_dir: Path) -> list[Path]:
    """
    The files that an earlier simulation has written, by their names: its options, batch file, logs and images.

    :param output_dir: Its output directory, which doesn't have to exist.
    """
    images = output_dir / IMAGES_DIRECTORY
    results = [path for path in images.iterdir() if _RESULTS.fullmatch(path.name)] if images.is_dir() else []
    return sorted(path for path in [output_dir / OPTIONS_FILE, *results] if path.is_file())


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
        ExitCode.OUTPUT: [
            'The output directory has the results of an earlier simulation (use ``--force`` to replace them)',
            'The output directory could not be written to',
        ],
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
        '.', '-o', '--output', file_okay=False, rich_help_panel=CLIGroup.OUTPUT, help='Path to the output directory'
    ),
    force: bool = typer.Option(
        False,
        '-f',
        '--force',
        is_flag=True,
        rich_help_panel=CLIGroup.OUTPUT,
        help='Replace the results of an earlier simulation in the output directory. Other files stay',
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
        console.print('Options file must be JSON or TOML', style='error')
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
        console.print(f'Using reflections from: [muted]{mtz}[/muted]')
        options.structure.reflections = mtz

    output_dir = output_dir.resolve()
    # The directory can have anything else in it, by default it's the current one
    results = find_results(output_dir)
    if results and not force:
        message = f'Error: Results of an earlier simulation are in: {output_dir}\nUse --force to replace them.'
        console.print_plain(message, style='error', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT)
    try:
        if results:
            files = count_noun(len(results), 'file')
            console.print_plain(
                f'Warning: Replacing {files} of an earlier simulation in: {output_dir}', style='warning'
            )
            # All of them, since the new simulation can have fewer images
            for path in results:
                path.unlink()
        input_file = options.to_json(output_dir / OPTIONS_FILE)
    except OSError as e:
        console.print_plain(f'Error: Could not write to the output directory: {e}', style='error', stderr=True)
        raise typer.Exit(ExitCode.OUTPUT) from e

    # TODO: Propagate job_options to NanoBraggJob
    config = NanoBraggJobConfig(
        job_directory=output_dir,
        steps={
            'nanobragg_batch': {
                'input': input_file,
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
        console.print_plain(f'Simulation failed, its files are in: {output_dir}', style='error', stderr=True)
        return
    console.print_plain(f'Simulation completed, its images are in: {output_dir / IMAGES_DIRECTORY}', style='success')
