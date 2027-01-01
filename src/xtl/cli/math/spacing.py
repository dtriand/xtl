import numpy as np
import typer

from xtl.cli.utilities.console import attach_console, get_console
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.math.constants import KEV_PER_A
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO
from xtl.units.scattering.radial import RadialUnits, RadialValue
from xtl_core.containers.tables import Table

app = typer.Typer()


def print_radial_ids(ctx: typer.Context, explain_ids: bool):
    if explain_ids:
        table = Table(
            [[unit.pretty, ', '.join(unit.aliases)] for unit in RadialUnits], headers=['Radial units', 'Identifiers']
        )
        get_console(ctx).print_table(table)
        raise typer.Exit()


def _format(value: RadialValue) -> tuple[str, str]:
    """
    The number and the units of a value, or ``-`` if it is infinite or doesn't exist.
    """
    if not np.isfinite(value.value):
        return '-', ''
    space = '' if value.kind is RadialUnits.TWOTHETA_DEG else ' '
    return f'{value.value:,.6f}', f'{space}{value.kind.physical_units.pretty}'


def _align(values: list[RadialValue], given: RadialUnits) -> list[str]:
    """
    Values with their units as markup, with their decimal points below each other.

    :param given: The units of the value that was given, which is in italics.
    """
    # All have six decimals, so the numbers only need the same width
    parts = [_format(value) for value in values]
    width = max(len(number) for number, _ in parts)
    texts = [f'{number:>{width}}{units}' for number, units in parts]
    return [f'[i]{text}[/]' if value.kind is given else text for value, text in zip(values, texts)]


@app.command('spacing', help='Convert between 2\u03b8, d, q and s spacing')
@exit_codes(
    {
        ExitCode.USAGE: [
            'The given units are unknown (use ``--ids`` to list the valid ones)',
            'The conversion needs a wavelength, but neither ``--wavelength`` nor ``--energy`` was given',
            'Both ``--wavelength`` and ``--energy`` were given (only one is allowed)',
        ]
    }
)
@attach_console(highlight=False, striped_tables=False)
def cli_math_spacing(
    value: float = typer.Argument(..., help='Value to convert', min=0.0),
    quantity: str = typer.Argument(..., case_sensitive=False, help='Units for provided value'),
    to_quantity: str = typer.Option(None, '-t', '--to', help='Units to convert to'),
    explain_ids: bool = typer.Option(
        False,
        '--ids',
        help='Print all valid radial units identifiers and exit',
        is_flag=True,
        is_eager=True,
        callback=print_radial_ids,
    ),
    # Radiation parameters
    wavelength: float = typer.Option(
        None, '-w', '--wavelength', help='Wavelength in \u00c5', min=0.001, rich_help_panel='Radiation parameters'
    ),
    energy: float = typer.Option(
        None, '-e', '--energy', help='Energy in keV', min=0.001, rich_help_panel='Radiation parameters'
    ),
    *,
    console: ConsoleIO,
):
    from_type = RadialUnits.by_alias(quantity)
    if from_type is None:
        console.print(
            f'Unknown identifier {quantity!r} for radial units. Use --ids to see all valid identifiers.', style='error'
        )
        raise typer.Exit(ExitCode.USAGE)

    if to_quantity is None:
        to_type = None
    else:
        to_type = RadialUnits.by_alias(to_quantity)
        if to_type is None:
            console.print(
                f'Unknown identifier --to={to_quantity!r} for radial units. Use --ids to see all valid identifiers.',
                style='error',
            )
            raise typer.Exit(ExitCode.USAGE)

    # Convert energy to wavelength
    if wavelength is not None and energy is not None:
        console.print('Please specify either wavelength or energy, not both.', style='error')
        raise typer.Exit(ExitCode.USAGE)
    if energy:
        wavelength = KEV_PER_A / energy
        if console.verbose:
            console.print(f'Converted {energy:,.6f} keV to {wavelength:,.6f} \u00c5', style='primary')

    if to_type is None and wavelength is None:
        console.print('Wavelength required to calculate all units', style='error')
        raise typer.Exit(ExitCode.USAGE)

    from xtl.cli.utils import Catcher

    # With numpy's numbers, 1/0 is infinite instead of an error, and an angle that doesn't exist is NaN
    r = RadialValue(value=np.float64(value), kind=from_type)
    with (
        Catcher(echo_func=console.print, traceback_func=console.print_traceback, silent=False) as catcher,
        np.errstate(divide='ignore', invalid='ignore'),
    ):
        if to_type:
            n = r.convert_to(to_type, wavelength=wavelength)
            console.print(
                f'{r.kind.quantity.pretty}={"".join(_format(r))} is {n.kind.quantity.pretty}={"".join(_format(n))}'
            )
        else:
            tth_deg = r.convert_to(RadialUnits.TWOTHETA_DEG, wavelength=wavelength)
            tth_rad = r.convert_to(RadialUnits.TWOTHETA_RAD, wavelength=wavelength)
            d_A = r.convert_to(RadialUnits.D_A, wavelength=wavelength)
            d_nm = r.convert_to(RadialUnits.D_NM, wavelength=wavelength)
            q_A = r.convert_to(RadialUnits.Q_A, wavelength=wavelength)
            q_nm = r.convert_to(RadialUnits.Q_NM, wavelength=wavelength)
            s_A = r.convert_to(RadialUnits.S_A, wavelength=wavelength)
            s_nm = r.convert_to(RadialUnits.S_NM, wavelength=wavelength)

            table = Table(headers=[unit.kind.quantity.pretty for unit in (tth_deg, d_A, q_nm, s_nm)])
            columns = [
                _align(values, given=r.kind) for values in [[tth_deg, tth_rad], [d_A, d_nm], [q_A, q_nm], [s_A, s_nm]]
            ]
            for row in zip(*columns):
                table.add_row(list(row))

            console.print_table(table, caption=f'Assuming \u03bb={wavelength:,.6f} \u00c5', box=None, markup=True)
    if catcher.raised:
        raise typer.Exit(ExitCode.USAGE)
