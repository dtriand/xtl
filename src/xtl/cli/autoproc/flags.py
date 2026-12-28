"""
The flags for the options of autoPROC, which ``process`` and ``process_wf`` share.
"""

import re
from typing import Any

import typer

from xtl.cli.utilities.decorators import attach_hook
from xtl.cli.utilities.flags import flag_order, flags_from_options
from xtl.diffraction.jobs.gphl.autoproc.datasets import DEFAULTS, read_extra_params
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions
from xtl.shared.cli import CLIGroup


def parse_resolution_range(text: str) -> tuple[float | None, float | None]:
    """
    The low and the high resolution limit from text: ``80-1.2`` in either order, ``80-`` for the low one only, and
    ``1.2`` or ``-1.2`` for the high one only.

    :raises ValueError: If the text is none of these, or a limit is zero.
    """
    number = r'\d+(?:\.\d*)?|\.\d+'
    match = re.fullmatch(rf'(?:(?P<low>{number})?-)?(?P<high>{number})?', text.replace(' ', ''))
    if not match or not any(match.groups()):
        raise ValueError(f'Expected a range such as 80-1.2, 80- or 1.2, not {text!r}')
    low, high = (float(limit) if limit else None for limit in (match['low'], match['high']))
    if 0 in (low, high):
        raise ValueError(f'A resolution limit must be above 0, not {text!r}')
    if low is not None and high is not None and high > low:
        low, high = high, low
    return low, high


@flag_order(
    *('unit_cell', 'space_group', 'resolution', 'resolution_cutoff_criterion', 'anomalous', 'exclude_ice_rings'),
    *('rfree_mtz', 'reference_mtz'),
    'no_residues',
    *('wavelength', 'macros', 'extra'),
)
@attach_hook(flags_from_options(AutoPROCOptions, defaults=DEFAULTS), hook_output='options')
def get_autoproc_options(
    options: dict[str, Any],
    resolution: str = typer.Option(
        None,
        '-r',
        '--resolution',
        metavar='LOW-HIGH',
        rich_help_panel=CLIGroup.MAIN,
        help='Resolution range in Angstroms, or a single limit: 80- for the low and 1.2 for the high one. '
        'A high limit turns the default cutoff off',
    ),
    extra: list[str] = typer.Option(
        None,
        '-x',
        '--extra',
        metavar='PARAMETER=VALUE',
        rich_help_panel=CLIGroup.EXPERT,
        help='Any other parameter of autoPROC; can be given several times',
    ),
) -> dict[str, Any]:
    """
    A hook for :func:`~xtl.cli.utilities.decorators.attach_hook`: the options that were given, by their names without
    nesting, for :func:`~xtl.diffraction.jobs.gphl.autoproc.datasets.group_rows`.
    """
    options = dict(options)
    if resolution is not None:
        try:
            low, high = parse_resolution_range(resolution)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="'-r' / '--resolution'") from e
        limits = {'resolution_low': low, 'resolution_high': high}
        options |= {name: limit for name, limit in limits.items() if limit is not None}
    if extra:
        try:
            options['extra_params'] = read_extra_params(extra)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="'-x' / '--extra'") from e
    return options
