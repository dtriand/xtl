"""
Tests for ``xtl.autoproc fixnml``.
"""

from pathlib import Path

import pytest

from tests.cli.helpers import invoke
from tests.diffraction.jobs.gphl.test_autoproc_reference import NML
from xtl.cli.autoproc import app
from xtl.diffraction.jobs.gphl.autoproc.datasets import read_csv
from xtl.diffraction.jobs.gphl.nml import read_workflow_sweeps
from xtl.shared.cli import ExitCode


@pytest.fixture
def fixnml(raw):
    """Runs the command in the directory above the images."""
    return lambda *args: invoke(app, 'fixnml', *args)


@pytest.fixture
def nml(raw, tmp_path):
    """A namelist file from before its images were copied to `raw`."""
    file = tmp_path / 'nml/stratcal_gen.nml'
    file.parent.mkdir()
    file.write_text(NML.replace('{raw}', '/sync/raw/a'))
    return file


def directories(file: Path) -> set[Path]:
    return {sweep.images.directory for sweep in read_workflow_sweeps(file)}


def test_fixnml(fixnml, nml, tmp_path):
    before = nml.read_text()
    run = fixnml(nml, '--from', '/sync/raw', '--to', 'raw', '-v')
    assert run.exit_code == 0, run.output
    output = nml.with_name('stratcal_gen_updated.nml')
    assert f'Updated 2 sweeps: {output}' in run.output
    assert (tmp_path / 'raw/a/xtal_1_#####.cbf.gz').as_posix() in run.output
    assert directories(output) == {tmp_path / 'raw/a'}
    assert nml.read_text() == before
    # No list of the files, as the old command had
    assert not list(tmp_path.rglob('*.csv'))


def test_one_sweep(fixnml, nml, tmp_path):
    text = nml.read_text()
    nml.write_text(text[: text.rindex('&GONIOSTAT_SETTING_LIST')])
    run = fixnml(nml, '--from', '/sync/raw', '--to', 'raw', '-o', 'new/out')
    assert run.exit_code == 0 and 'Updated 1 sweep: ' in run.output, run.output
    assert directories(tmp_path / 'new/out/stratcal_gen_updated.nml') == {tmp_path / 'raw/a'}


@pytest.mark.parametrize('exists', [True, False])
def test_directory_without_images(fixnml, nml, tmp_path, exists):
    """The check fails also if the directory of the images exists."""
    if exists:
        (tmp_path / 'processed/a').mkdir(parents=True)
    args = (nml, '--from', '/sync/raw', '--to', 'processed')
    run = fixnml(*args)
    assert run.exit_code == ExitCode.INPUT
    assert run.output.count('Image not found') == 2
    assert [file.name for file in nml.parent.iterdir()] == ['stratcal_gen.nml']

    run = fixnml(*args, '--no-check')
    assert run.exit_code == 0, run.output
    assert directories(nml.with_name('stratcal_gen_updated.nml')) == {tmp_path / 'processed/a'}


def test_existing_files(fixnml, nml, tmp_path):
    output = nml.with_name('stratcal_gen_updated.nml')
    output.write_text('mine')
    args = (nml, '--from', '/sync/raw', '--to', 'raw')
    run = fixnml(*args)
    assert run.exit_code == ExitCode.OUTPUT and 'use --force' in run.output
    # Also with `--force`, only once all is fine
    run = fixnml(nml, '--from', '/sync/raw', '--to', 'none', '--force')
    assert run.exit_code == ExitCode.INPUT
    assert output.read_text() == 'mine'

    assert fixnml(*args, '--force').exit_code == 0
    assert directories(output) == {tmp_path / 'raw/a'}


@pytest.mark.parametrize('check', ['--check', '--no-check'])
def test_nothing_is_written_if_one_file_is_wrong(fixnml, nml, tmp_path, check):
    other, missing = tmp_path / 'other.nml', tmp_path / 'missing.nml'
    other.write_text(NML.replace('{raw}', '/sync/raw2/a'))
    run = fixnml(nml, other, missing, '--from', '/sync/raw', '--to', 'raw', check)
    assert run.exit_code == ExitCode.INPUT
    assert 'are not in /sync/raw: /sync/raw2/a/xtal_1' in run.output
    assert 'missing.nml' in run.output
    assert not list(tmp_path.rglob('*_updated.nml'))


def test_same_names(fixnml, nml, tmp_path):
    other = tmp_path / 'stratcal_gen.nml'
    other.write_text(nml.read_text())
    args = (nml, other, '--from', '/sync/raw', '--to', 'raw')
    run = fixnml(*args, '-o', 'out')
    assert run.exit_code == ExitCode.USAGE and 'would have the same path' in run.output
    assert not (tmp_path / 'out').exists()
    # Next to their originals they don't
    assert fixnml(*args).exit_code == 0
    assert len(list(tmp_path.rglob('*_updated.nml'))) == 2


def test_does_not_replace_a_given_file(fixnml, nml):
    updated = nml.with_name('stratcal_gen_updated.nml')
    updated.write_text(before := nml.read_text())
    run = fixnml(nml, updated, '--from', '/sync/raw', '--to', 'raw', '--force')
    assert run.exit_code == ExitCode.USAGE and 'would be replaced' in run.output
    assert updated.read_text() == before


@pytest.fixture
def other(tmp_path):
    """A namelist file whose images were in another directory than those of `nml`."""
    file = tmp_path / 'other.nml'
    file.write_text(NML.replace('{raw}', '/home/visit/a'))
    return file


def replaced(file: Path) -> list[tuple[str | None, str | None]]:
    return [(row.nml_from, row.nml_to) for row in read_csv(file, workflow=True).rows]


def test_csv_file(fixnml, nml, other, tmp_path):
    """One directory after the other. The rest of the table stays as it is."""
    csv = tmp_path / 'datasets.csv'
    before = f'# nml_file, unit_cell,mine\n{nml},"10;20;30;90;90;90","a, b"\n# comment\n\n{other},,\n'
    csv.write_text(before)
    to = (tmp_path / 'raw').as_posix()

    run = fixnml(csv, '--from', '/sync/raw', '--to', 'raw', '-v')
    assert run.exit_code == 0, run.output
    first = tmp_path / 'datasets_updated.csv'
    assert f'Updated 1 dataset: {first}' in run.output and f'{to}/a/xtal_1_#####.cbf.gz' in run.output
    assert 'Warning: Datasets left as they are' in run.output and '  line 5: The images of sweep 1' in run.output
    assert first.read_text().splitlines() == [
        '# nml_file,unit_cell,mine,nml_from,nml_to',
        f'{nml},10;20;30;90;90;90,"a, b",/sync/raw,{to}',
        f'{other},,,,',
    ]
    assert csv.read_text() == before
    assert not list(tmp_path.rglob('*_updated.nml'))

    run = fixnml(first, '--from', '/home/visit', '--to', 'raw', '-o', 'out')
    assert run.exit_code == 0 and 'Warning' not in run.output, run.output
    second = tmp_path / 'out/datasets_updated_updated.csv'
    assert replaced(second) == [('/sync/raw', to), ('/home/visit', to)]

    run = invoke(app, 'process_wf', second, '--dry')
    assert run.exit_code == 0 and 'Found 2 runs' in run.output, run.output

    run = fixnml(second, '--from', '/sync/raw', '--to', 'raw')
    assert run.exit_code == ExitCode.INPUT and 'have `nml_from` and `nml_to` already' in run.output


def test_csv_file_with_one_of_the_directories(fixnml, nml, other, tmp_path):
    csv = tmp_path / 'datasets.csv'
    csv.write_text(f'# nml_from,nml_file,nml_to\n/sync/raw,{nml},\n,{other},raw\n')
    run = fixnml(csv, '--from', '/home/visit', '--to', 'raw')
    assert run.exit_code == 0 and 'Updated 2 datasets' in run.output, run.output
    to = (tmp_path / 'raw').as_posix()
    assert replaced(tmp_path / 'datasets_updated.csv') == [('/sync/raw', to), ('/home/visit', to)]


@pytest.mark.parametrize(
    'rows, args, code, message',
    [
        (['{nml}'], ['--from', '/none', '--to', 'raw'], ExitCode.INPUT, 'No dataset of'),
        (['{nml}'], ['--from', '/sync/raw', '--to', 'none'], ExitCode.INPUT, 'line 2: Image not found'),
        (['{nml}', 'none.nml'], ['--from', '/sync/raw', '--to', 'raw'], ExitCode.INPUT, 'line 3: '),
        (['{nml}', 'none.nml'], ['--from', '/sync/raw', '--to', 'raw', '--no-check'], ExitCode.INPUT, 'line 3: '),
        ([], ['--from', '/sync/raw', '--to', 'raw'], ExitCode.INPUT, 'has no datasets'),
        (['{nml}'], ['x.nml', '--from', '/sync/raw', '--to', 'raw'], ExitCode.USAGE, 'must be the only input'),
    ],
)
def test_problems_with_a_csv_file(fixnml, nml, tmp_path, rows, args, code, message):
    csv = tmp_path / 'datasets.csv'
    csv.write_text('\n'.join(['# nml_file', *rows, '']).replace('{nml}', str(nml)))
    run = fixnml(csv, *args)
    assert run.exit_code == code and message in run.output, run.output
    assert not list(tmp_path.rglob('*_updated.*'))


def test_existing_csv_file(fixnml, nml, tmp_path):
    csv, output = tmp_path / 'datasets.csv', tmp_path / 'datasets_updated.csv'
    csv.write_text(f'# nml_file\n{nml}\n')
    output.write_text('mine')
    args = (csv, '--from', '/sync/raw', '--to', 'raw')
    assert fixnml(*args).exit_code == ExitCode.OUTPUT
    assert output.read_text() == 'mine'
    assert fixnml(*args, '--force').exit_code == 0
    assert len(replaced(output)) == 1


def test_unwritable_directory(fixnml, nml, tmp_path):
    (tmp_path / 'file').touch()
    run = fixnml(nml, '--from', '/sync/raw', '--to', 'raw', '-o', 'file/out')
    assert run.exit_code == ExitCode.OUTPUT and 'Error: Failed to write' in run.output, run.output
