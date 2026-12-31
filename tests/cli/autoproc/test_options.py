"""
Tests for ``xtl.autoproc options``.
"""

import inspect

import pytest

from tests.cli.helpers import invoke
from xtl.cli.autoproc import app
from xtl.cli.autoproc import options as module
from xtl.cli.autoproc._helpers.flags import get_workflow_flags
from xtl.diffraction.jobs.gphl.autoproc.datasets import dataset_columns
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions


@pytest.fixture
def cli(monkeypatch):
    """Runs the command in a wide terminal, and gives the lines of its output."""
    monkeypatch.setenv('COLUMNS', '250')

    def run(*args) -> list[str]:
        result = invoke(app, 'options', *args)
        assert result.exit_code == 0, result.output
        return result.output.splitlines()

    return run


def find(lines: list[str], column: str) -> list[str]:
    """The words of the line about a column."""
    (words,) = [line.split() for line in lines if line.split()[:1] == [column]]
    return words


def test_all_columns(cli):
    lines = cli()
    for name in {**dataset_columns(), **dataset_columns(workflow=True), **AutoPROCOptions.flat_fields()}:
        assert find(lines, name)


def test_marks(cli):
    lines = cli()
    assert find(lines, 'first_image')[1] == find(lines, 'group_id')[1] == '*'
    assert find(lines, 'nml_file')[1] == '**'
    assert '*' not in find(lines, 'label')
    assert '* only for process, ** only for process_wf' in [line.strip() for line in lines]


@pytest.mark.parametrize(
    'column, words',
    [
        ('raw_data_dir', '-i/--raw-dir path'),
        ('dataset_name', '* text'),
        ('nml_from', '** --from path'),
        ('nml_to', '** --to path'),
        ('unit_cell', '-u/--unit-cell a;b;c;α;β;γ'),
        ('resolution_low', '-r/--resolution number'),
        ('anomalous', '--anomalous yes or no Keep anomalous signal [default: yes]'),
        ('resolution_cutoff_criterion', '-c/--cutoff CC1/2 or None Resolution cutoff criterion [default: CC1/2]'),
        ('xds_njobs', '-j/--xds-jobs integer'),
        ('xds_lib', 'path'),
        ('xds_integrate_refine_params', 'text;text;… Parameters to refine in INTEGRATE: POSITION, BEAM, AXIS'),
        ('macros', '-M/--macro text;text;…'),
        ('extra_params', '-x/--extra name=value;…'),
    ],
)
def test_flags_and_values(cli, column, words):
    assert ' '.join(find(cli(), column)[1:]).startswith(words)


def test_all_flags_with_a_column():
    """A flag without a column of the same name must be in the list of the others, or not be about a dataset."""
    columns = {**dataset_columns(workflow=True), **AutoPROCOptions.flat_fields()}
    params = inspect.signature(get_workflow_flags).parameters.keys()
    flags = {module._FLAGS.get(name, name) for name in columns} & params
    assert set(module._FLAGS.values()) <= flags
    assert params - flags == {'dry', 'csv_dir', 'max_jobs'}


def test_names_of_autoproc(cli):
    name = 'autoPROC_XdsKeyword_MAXIMUM_NUMBER_OF_JOBS'
    lines = cli()
    assert not any(name in line for line in lines)
    assert any('Use -v' in line for line in lines)

    lines = cli('-v')
    # Folded, to leave room for the descriptions
    assert name.startswith(find(lines, 'xds_njobs')[3])
    assert not any('Use -v' in line for line in lines)
