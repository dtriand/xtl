from pathlib import Path

import typer

from xtl.cli.diffraction.cli_utils import ZScale
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.exit_codes import exit_codes
from xtl.shared.cli import CLIGroup, ExitCode
from xtl.tui.console import ConsoleIO


app = typer.Typer()


@app.command('fft', help='Calculate the distribution of Fourier components')
@exit_codes(
    {
        ExitCode.USAGE: [
            'Neither ``--2theta`` nor ``--q`` was given, or both were (exactly one is needed)',
            'The value of ``--2theta`` or ``--q`` is outside the radial range of the CCF file',
        ],
        ExitCode.INPUT: 'The CCF file or the azimuthal integration file could not be read, or some of its data are '
        'missing',
    }
)
@attach_console(highlight=False)
def cli_diffraction_correlate_fft(
    ccf_file: Path = typer.Argument(..., metavar='ccf.npx', help='CCF file to analyze'),
    ai2_file: Path = typer.Argument(None, metavar='ai2.npx', help='Azimuthal integration file'),
    # Selection parameters
    selection_2theta: float = typer.Option(
        None, '-t', '--2theta', help='2\u03b8 angle to inspect (in \u00b0)', rich_help_panel='Selection parameters'
    ),
    selection_q: float = typer.Option(
        None, '-q', '--q', help='Q value to inspect (in nm\u207b\u00b9)', rich_help_panel='Selection parameters'
    ),
    # FFT parameters
    no_coeffs: int = typer.Option(
        24, '--no-coeffs', help='Number of Fourier components to display', rich_help_panel='FFT parameters'
    ),
    fill_value: float = typer.Option(
        None, '--fill', help='Fill NaN values in CCF with a given value', rich_help_panel='FFT parameters'
    ),
    # Plotting parameters
    zscale: ZScale = typer.Option(
        ZScale.LINEAR.value, '-z', '--zscale', help='Intensity scale', rich_help_panel=CLIGroup.PLOTTING
    ),
    zmin: float = typer.Option(None, '--zmin', help='Minimum value for intensities', rich_help_panel=CLIGroup.PLOTTING),
    zmax: float = typer.Option(None, '--zmax', help='Maximum value for intensities', rich_help_panel=CLIGroup.PLOTTING),
    normalize: bool = typer.Option(
        False, '-n', '--normalize', help='Normalize the intensities', rich_help_panel=CLIGroup.PLOTTING
    ),
    nstd: float = typer.Option(
        4.0,
        '-N',
        '--nstd',
        help='Number of standard deviations for normalization',
        rich_help_panel=CLIGroup.PLOTTING,
    ),
    # polar_plots: bool = typer.Option(False, '--polar', help='Plot CCF and azimuthal integration in polar coordinates',
    #                                  rich_help_panel=CLIGroup.PLOTTING),
    *,
    console: ConsoleIO,
):
    verbose = console.verbose

    # Check if at least one selection parameter is provided
    if selection_2theta is None and selection_q is None:
        console.print('Select a 2\u03b8 angle or Q value to calculate FFT (--2theta, --q)', style='error')
        raise typer.Exit(ExitCode.USAGE)
    elif selection_2theta is not None and selection_q is not None:
        console.print('Select only one parameter to calculate FFT (--2theta, --q)', style='error')
        raise typer.Exit(ExitCode.USAGE)

    from xtl.units.scattering.radial import RadialUnits, RadialValue

    if selection_2theta is not None:
        selection = RadialValue(value=selection_2theta, kind=RadialUnits.TWOTHETA_DEG)
    else:
        selection = RadialValue(value=selection_q, kind=RadialUnits.Q_NM)

    # Load CCF data
    from xtl.cli.utils import Catcher
    from xtl.files.npx import NpxFile

    with Catcher(echo_func=console.print, traceback_func=console.print_traceback) as catcher:
        acc = NpxFile.load(ccf_file)
        for key in ['radial', 'delta', 'ccf']:
            if key not in acc.data.keys():
                raise ValueError(f'Missing key {key!r} in CCF file {ccf_file}')
    if catcher.raised:
        console.print(f'Error: Failed to load CCF file {ccf_file}', style='error')
        raise typer.Exit(ExitCode.INPUT)

    # Load azimuthal integration data
    has_ai2 = True if ai2_file is not None else False
    if has_ai2:
        with Catcher(echo_func=console.print, traceback_func=console.print_traceback) as catcher:
            ai2 = NpxFile.load(ai2_file)
            for key in ['radial', 'azimuthal', 'intensities']:
                if key not in ai2.data.keys():
                    raise ValueError(f'Missing key {key!r} in 2D azimuthal integration file {ai2_file}')
        if catcher.raised:
            console.print(f'Error: Failed to load azimuthal integration file {ai2_file}', style='error')
            raise typer.Exit(ExitCode.INPUT)

    # Get geometry from CCF file
    from xtl.cli.diffraction.cli_utils import get_geometry_from_header, get_radial_units_from_header

    with Catcher(echo_func=console.print, traceback_func=console.print_traceback) as catcher:
        geometry = get_geometry_from_header(acc.header)
        if verbose > 2:
            from rich.pretty import Pretty

            console.print('Geometry read from CCF file:', style='primary')
            console.print(Pretty(dict(geometry.get_config()), indent_guides=True))
    if catcher.raised:
        console.print(f'Error: Failed to parse geometry information from {ccf_file}', style='error')
        raise typer.Exit(ExitCode.INPUT)

    # Get the radial units of the CCF
    r = get_radial_units_from_header(acc.header)
    if r is None:
        console.print('Error: Failed to get radial units from CCF file header', style='error')
        raise typer.Exit(ExitCode.INPUT)
    console.print(f'Radial units in CCF file: {r.quantity.pretty} ({r.physical_units.pretty})')

    # Convert selection units to the units of CCF if necessary
    wavelength = geometry.wavelength / 1e-10
    if r != selection.kind:
        with Catcher(echo_func=console.print, traceback_func=console.print_traceback) as catcher:
            n0, v0, u0 = selection.kind.quantity.pretty, selection.value, selection.kind.physical_units.pretty
            selection = selection.convert_to(r, wavelength=wavelength)
            n1, v1, u1 = selection.kind.quantity.pretty, selection.value, selection.kind.physical_units.pretty

            u0 = u0 if u0 == '\u00b0' else f' {u0}'
            u1 = u1 if u1 == '\u00b0' else f' {u1}'
            console.print(
                f'Converted selection from {n0}={v0:.4f}{u0} to {n1}={v1:.4f}{u1} using \u03bb={wavelength:.4f} \u212b'
            )

    # Check if selection is within the radial range of the CCF
    radial_min, radial_max = acc.data['radial'].min(), acc.data['radial'].max()
    if selection.value < radial_min or selection.value > radial_max:
        console.print(
            f'Error: Selection is outside the radial range of the CCF: {[radial_min, radial_max]}', style='error'
        )
        raise typer.Exit(ExitCode.USAGE)

    # Get the radial index of the selection
    import numpy as np
    from xtl.cli.utils import Timer

    ccf_i = np.argmin(np.abs(acc.data['radial'] - selection.value))

    # Calculate the FFT of the CCF
    if verbose:
        console.print('Calculating FFT... ')
    with Timer(silent=verbose < 1, echo_func=console.print):
        ccf = acc.data['ccf']
        ccf_delta = ccf[:, ccf_i]
        if np.any(np.isnan(ccf_delta)):
            if fill_value is not None:
                console.print(f'Replacing missing values in CCF with {fill_value}', style='warning')
                ccf_delta = np.nan_to_num(ccf_delta, nan=fill_value)
            else:
                console.print(
                    'Warning: NaN values found in CCF data. FFT will be empty. Use --fill to replace the NaNs.',
                    style='warning',
                )
        fc = np.fft.fft(ccf_delta) / len(ccf_delta)
        fc = np.abs(fc)

    # Calculate selection in 2theta, q and d
    tth = selection.convert_to(RadialUnits.TWOTHETA_DEG, wavelength=wavelength)
    q = selection.convert_to(RadialUnits.Q_NM, wavelength=wavelength)
    d = selection.convert_to(RadialUnits.D_A, wavelength=wavelength)
    subtitle = (
        f'{tth.kind.quantity.pretty}={tth.value:.4f}{tth.kind.physical_units.pretty} | '
        f'{q.kind.quantity.pretty}={q.value:.4f} {q.kind.physical_units.pretty} | '
        f'{d.kind.quantity.pretty}={d.value:.2f} {d.kind.physical_units.pretty}'
    )

    # Prepare plots
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, SymLogNorm

    fig = plt.figure('XCCA overview', figsize=(16 / 1.2, 9 / 1.2))
    fig.suptitle(f'{ccf_file.name}\n{subtitle}')
    gs = fig.add_gridspec(
        2,
        3,
        wspace=0.2,
    )
    ax0 = fig.add_subplot(gs[0, 0])  # CCF 2D
    ax1 = fig.add_subplot(gs[1, 0])  # Azimuthal integration 2D
    ax2 = fig.add_subplot(gs[0, 1])  # CCF 1D
    # ax2 = fig.add_subplot(gs[0, 1], projection='polar')  # CCF 1D
    ax3 = fig.add_subplot(gs[1, 1])  # Azimuthal integration 1D
    # ax3 = fig.add_subplot(gs[1, 1], projection='polar')  # Azimuthal integration 1D
    ax4 = fig.add_subplot(gs[:, 2])  # FFT

    for ax in [ax0, ax1]:
        ax.tick_params(direction='in', color='white', bottom=True, top=True, left=True, right=True)
    for ax in [ax2, ax3, ax4]:
        ax.tick_params(direction='in', bottom=True, left=True)

    ccf, radial, delta = acc.data['ccf'], acc.data['radial'], acc.data['delta']

    # CCF
    vmin, vmax = np.nanmin(ccf), np.nanmax(ccf)
    if normalize:
        mean = np.nanmean(ccf)
        std = np.nanstd(ccf)
        if zmin is not None and verbose:
            console.print('Skipping zmin normalization: already set', style='warning')
        else:
            vmin = np.max([mean - nstd * std, vmin])
        if zmax is not None and verbose:
            console.print('Skipping zmax normalization: already set', style='warning')
        else:
            vmax = np.min([mean + nstd * std, vmax])
        if verbose:
            console.print(
                f'Normalization: mean={mean:.4e}, std={std:.4e}, zmin={vmin:.4e}, zmax={vmax:.4e}', style='primary'
            )
    else:
        if zmin is not None:
            vmin = zmin
        if zmax is not None:
            vmax = zmax

    from functools import partial

    if zscale == ZScale.LINEAR:
        norm = partial(Normalize, clip=False)
    elif zscale == ZScale.LOG:
        norm = partial(SymLogNorm, clip=False, linthresh=0.05)

    ax0.imshow(
        ccf,
        origin='lower',
        aspect='auto',
        interpolation='nearest',
        cmap='Spectral',
        norm=norm(vmin=vmin, vmax=vmax),
        extent=(radial.min(), radial.max(), delta.min(), delta.max()),
    )
    ax0.vlines(selection.value, delta.min(), delta.max(), 'r', '--')
    ax0.set_title('2D Cross-correlation function')
    ax0.set_ylabel('\u0394 (\u00b0)')
    ax0.set_xlabel(selection.kind.latex)

    ax2.plot(delta, ccf[:, ccf_i], color='xkcd:light brown')
    # ax2.plot(delta * np.pi / 180., ccf[:, ccf_i], color='xkcd:light brown')
    ax2.set_title('1D Cross-correlation function')
    ax2.set_ylabel('Cross-correlation function')
    ax2.set_xlabel('\u03c7 (\u00b0)')

    if has_ai2:
        intensities, radial, azimuthal = ai2.data['intensities'], ai2.data['radial'], ai2.data['azimuthal']

        # AI2
        vmin, vmax = np.nanmin(intensities), np.nanmax(intensities)
        if normalize:
            mean = np.nanmean(intensities)
            std = np.nanstd(intensities)
            if zmin is not None and verbose:
                console.print('Skipping zmin normalization: already set', style='warning')
            else:
                vmin = np.max([mean - nstd * std, vmin])
            if zmax is not None and verbose:
                console.print('Skipping zmax normalization: already set', style='warning')
            else:
                vmax = np.min([mean + nstd * std, vmax])
            if verbose:
                console.print(
                    f'Normalization: mean={mean:.4e}, std={std:.4e}, zmin={vmin:.4e}, zmax={vmax:.4e}', style='primary'
                )
        else:
            if zmin is not None:
                vmin = zmin
            if zmax is not None:
                vmax = zmax

        if zscale == ZScale.LINEAR:
            norm = partial(Normalize, clip=False)
        elif zscale == ZScale.LOG:
            norm = partial(SymLogNorm, clip=False, linthresh=0.05)

        ax1.imshow(
            intensities,
            origin='lower',
            aspect='auto',
            interpolation='nearest',
            cmap='magma',
            norm=norm(vmin=vmin, vmax=vmax),
            extent=(radial.min(), radial.max(), azimuthal.min(), azimuthal.max()),
        )
        ax1.vlines(selection.value, azimuthal.min(), azimuthal.max(), 'r', '--')
        ax1.set_title('2D Azimuthal integration')
        ax1.set_ylabel('\u03c7 (\u00b0)')
        ax1.set_xlabel(selection.kind.latex)

        ax3.plot(azimuthal, intensities[:, ccf_i], color='xkcd:crimson')
        # ax3.plot(azimuthal * np.pi / 180., intensities[:, ccf_i], color='xkcd:crimson')
        # ax3.set_ylim(intensities[:, ccf_i].min(), intensities[:, ccf_i].max())
        ax3.set_title('1D Azimuthal integration')
        ax3.set_ylabel('Intensity')
        ax3.set_xlabel('\u03c7 (\u00b0)')

    ax4.bar(range(1, no_coeffs + 1), fc[1 : no_coeffs + 1])
    ax4.set_title('$\u2131\\{\\mathrm{CCF}(\u0394)\\}$')
    ax4.set_ylabel('Distribution')
    ax4.set_xlabel('Fourier coefficient')

    plt.show()
