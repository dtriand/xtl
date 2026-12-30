from typing import Any

import pytest
import typer

from tests.cli.helpers import invoke
from xtl.cli.autoproc._helpers.flags import get_autoproc_options, parse_resolution_range
from xtl.cli.utilities.decorators import attach_hook
from xtl.diffraction.jobs.gphl.autoproc.datasets import from_images, group_rows
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions


@pytest.fixture
def run():
    app = typer.Typer()
    got: list[dict[str, Any]] = []

    @app.command()
    @attach_hook(get_autoproc_options, hook_output='options')
    def command(options: dict[str, Any]):
        got.append(options)

    def run(*args: str):
        got.clear()
        return invoke(app, *args), got[0] if got else None

    return run


@pytest.mark.parametrize('cell', ['78 78 37 90 90 90', '78,78,37,90,90,90', '78, 78, 37, 90, 90, 90'])
def test_all_flags(run, tmp_path, cell):
    mtz = tmp_path / 'ref.mtz'
    mtz.touch()
    result, options = run(
        *('-u', cell, '-s', 'P 43 21 2', '-f', str(mtz), '-R', str(mtz), '-r', '80-1.2', '-c', 'cc1/2'),
        *('-M', 'SlsPXIII', '--macro', 'Other', '-e', '-N', '129', '--no-anomalous', '--wavelength', '0.98'),
        *('-j', '4', '-p', '8', '-x', 'a=b=c', '--extra', 'mosaic=0.2'),
    )
    assert result.exit_code == 0, result.output
    (got,) = group_rows(from_images(['/raw/a/a_1.cbf']), options)
    assert got.options == AutoPROCOptions(
        unit_cell=[78, 78, 37, 90, 90, 90],
        space_group='P 43 21 2',
        rfree_mtz=mtz,
        reference_mtz=mtz,
        resolution_low=80,
        resolution_high=1.2,
        resolution_cutoff_criterion='CC1/2',
        macros=['SlsPXIII', 'Other'],
        exclude_ice_rings=True,
        no_residues=129,
        anomalous=False,
        wavelength=0.98,
        mosaicity=0.2,
        xds={'njobs': 4, 'nproc': 8},
        extra_params={'a': 'b=c'},
    )


def test_space_group_in_the_help(run):
    assert 'e.g. P212121' in run('--help')[0].output
    assert AutoPROCOptions(**run('-s', 'P212121')[1]).space_group.hm == 'P 21 21 21'


def test_no_flags(run):
    assert run()[1] == {}


@pytest.mark.parametrize(
    'text, limits',
    [
        ('80-1.2', (80, 1.2)),
        ('1.2 - 80', (80, 1.2)),
        ('80-', (80, None)),
        ('1.2', (None, 1.2)),
        ('-1.2', (None, 1.2)),
        ('.9', (None, 0.9)),
    ],
)
def test_resolution_range(run, text, limits):
    assert parse_resolution_range(text) == limits
    options = run(f'--resolution={text}')[1]
    assert (options.get('resolution_low'), options.get('resolution_high')) == limits


@pytest.mark.parametrize('text', ['', '-', 'high', '80-1.2-3', '1.2.3', 'nan', '80-0'])
def test_not_a_resolution_range(text):
    with pytest.raises(ValueError):
        parse_resolution_range(text)


@pytest.mark.parametrize(
    'args, flag',
    [
        (['--resolution=high'], "'-r' / '--resolution'"),
        (['-x', 'wave'], "'-x' / '--extra'"),
        (['-u', '78 78 37'], "'-u' / '--unit-cell'"),
        (['-s', 'P 99'], "'-s' / '--space-group'"),
        (['-j', '0'], "'-j' / '--xds-jobs'"),
        (['-M', '-x'], "'-M' / '--macro'"),
    ],
)
def test_not_valid(run, args, flag):
    result, options = run(*args)
    assert (result.exit_code, options) == (2, None)
    assert f'Invalid value for {flag}' in result.output


def test_help(run):
    output = run('--help')[0].output
    # The groups and their flags, in order
    expected = [
        *('Main parameters', '--unit-cell', '--space-group', '--resolution', '--cutoff', '--anomalous'),
        *('--exclude-ice', 'Reference files', '--mtz-rfree', '--mtz-ref', 'Scaling', '--no-residues'),
        *('Expert parameters', '--wavelength', '--macro', '--extra', 'Parallelization', '--xds-jobs', '--xds-proc'),
    ]
    positions = [output.find(f' {text} ') for text in expected]
    assert -1 not in positions and positions == sorted(positions)
    assert '[default: CC1/2]' in output and '[default: anomalous]' in output
