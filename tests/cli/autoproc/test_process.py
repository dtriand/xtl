"""
Tests for ``xtl.autoproc process`` and ``process_wf`` with a stand-in for autoPROC.
"""

from pathlib import Path

import pytest

from tests.cli.helpers import invoke
from tests.diffraction.jobs.gphl.autoproc.helpers import StandInProcessJob, StandInProcessWFJob
from tests.diffraction.jobs.gphl.test_autoproc_reference import NML
from xtl import settings
from xtl.cli.autoproc import app
from xtl.cli.autoproc._helpers import planning
from xtl.cli.autoproc.process import cli_autoproc_process
from xtl.cli.autoproc.process_wf import cli_autoproc_process_wf
from xtl.cli.utilities.examples import get_examples
from xtl.config.settings import XTLSettings
from xtl.diffraction.jobs.gphl.autoproc.datasets import read_csv
from xtl.shared.cli import ExitCode
from xtl.tui import console as console_module
from xtl.tui.console import ConsoleIO


@pytest.fixture
def system(monkeypatch):
    """Sets the operating system that the commands see. Linux at first."""

    def set_system(current: str):
        systems = {name: system._replace(is_current=name == current) for name, system in console_module.SYSTEMS.items()}
        monkeypatch.setattr(console_module, 'SYSTEMS', systems)

    set_system('linux')
    return set_system


@pytest.fixture
def checked(monkeypatch) -> list[tuple[str, ...]]:
    """The programs that were checked; none is really looked for."""
    checked = []
    monkeypatch.setattr(ConsoleIO, 'check_dependencies', lambda console: checked.append(console.requires))
    return checked


@pytest.fixture
def cli(raw, system, checked, monkeypatch, tmp_path):
    """Runs a command in the directory above the images. Only `a` has the results that the stand-in copies."""
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path / 'state'))
    monkeypatch.setattr(planning, 'AutoPROCProcessJob', StandInProcessJob)
    monkeypatch.setattr(planning, 'AutoPROCProcessWFJob', StandInProcessWFJob)
    (raw / 'a/autoproc').mkdir()
    for name in ('truncate-unique.mtz', 'staraniso_alldata-unique.mtz'):
        (raw / 'a/autoproc' / name).write_bytes(bytes(1024))
    before = settings.to_dict()
    yield lambda *args: invoke(app, *args)
    # Put back what the flags for jobs changed
    settings.update_from(XTLSettings.from_dict(before))


@pytest.fixture
def nml(raw, tmp_path):
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', (tmp_path / 'raw/a').as_posix()))
    return file


def written(directory: Path) -> set[str]:
    """What the commands have written: the run directories and the lists of runs."""
    runs = {path.relative_to(directory).as_posix() for path in directory.rglob('xtl_process*_run*')}
    return runs | {path.name for path in directory.rglob('*_runs*.csv')}


def test_process(cli, checked, tmp_path):
    run = cli(
        *('process', 'raw/a/xtal_1_00001.cbf.gz', 'raw/a/xtal_2_00001.cbf.gz', '--yes'),
        *('-o', 'out', '--label', 'p21', '--csv-dir', 'lists', '-n', 2),
    )
    assert run.exit_code == 0, run.output
    assert checked == [('autoproc:process',)]
    assert '2 runs with 2 sweeps' in run.output and ': 2 completed\n' in run.output
    runs = {'out/a/xtal_1/xtl_process_run01_p21', 'out/a/xtal_2/xtl_process_run01_p21'}
    (file,) = (tmp_path / 'lists').iterdir()
    assert written(tmp_path) == runs | {file.name}
    assert file.name.startswith('xtl.autoproc_process_')


def test_workflow(cli, checked, nml, tmp_path):
    run = cli('process_wf', nml, '--yes')
    assert run.exit_code == 0, run.output
    assert checked == [('autoproc:aP_wf_process',)]
    assert '1 run with 2 sweeps' in run.output and ': 1 completed\n' in run.output
    (file,) = (tmp_path / 'state/xtl.autoproc').glob('*.csv')
    assert written(tmp_path) == {'a/xtal_1/xtl_process_wf_run01', file.name}


@pytest.fixture
def moved_nml(tmp_path):
    """A namelist file from before its images were copied to `raw`."""
    file = tmp_path / 'moved.nml'
    file.write_text(NML.replace('{raw}', '/sync/raw/a'))
    return file


def test_moved_images(cli, moved_nml, tmp_path):
    before = moved_nml.read_text()
    args = ('process_wf', moved_nml, '--from', '/sync/raw', '--to', 'raw')
    run = cli(*args, '--dry', '--yes')
    assert run.exit_code == 0, run.output
    assert (tmp_path / 'raw/a/xtal_1_#####.cbf.gz').as_posix() in run.output  # in the macro file
    assert not written(tmp_path)

    run = cli(*args, '--yes')
    assert run.exit_code == 0, run.output
    copy = tmp_path / 'a/xtal_1/xtl_process_wf_run01/1_process_wf/moved.nml'
    assert (tmp_path / 'raw/a/xtal_1_?????.cbf.gz').as_posix() in copy.read_text()
    assert moved_nml.read_text() == before


def test_moved_images_from_a_csv_file(cli, moved_nml, tmp_path):
    (tmp_path / 'datasets.csv').write_text(f'# nml_file\n{moved_nml}\n')
    run = cli('process_wf', 'datasets.csv', '--from', '/sync/raw', '--to', 'raw', '--dry')
    assert run.exit_code == 0 and 'Found 1 run' in run.output, run.output


def test_moved_images_of_each_dataset(cli, moved_nml, nml, tmp_path):
    """The columns win over the flags, which fill the empty ones, each on its own."""
    other = tmp_path / 'other.nml'
    other.write_text(NML.replace('{raw}', '/home/visit/a'))
    csv = tmp_path / 'datasets.csv'
    csv.write_text(f'# nml_file,nml_from,nml_to\n{moved_nml},,\n{other},/home/visit,raw\n{other},/home/visit,\n')
    run = cli('process_wf', csv, '--from', '/sync/raw', '--to', 'raw', '--yes')
    assert run.exit_code == 0, run.output
    copies = sorted(tmp_path.glob('a/xtal_1/*/1_process_wf/*.nml'))
    assert [file.name for file in copies] == ['moved.nml', 'other.nml', 'other.nml']
    assert all((tmp_path / 'raw/a/xtal_1_?????.cbf.gz').as_posix() in file.read_text() for file in copies)

    # Without flags, a dataset without the columns is where its file says
    csv.write_text(f'# nml_file,nml_from,nml_to\n{nml},,\n{other},/home/visit,raw\n')
    run = cli('process_wf', csv, '--dry')
    assert run.exit_code == 0 and 'Found 2 runs' in run.output, run.output


def test_moved_images_with_only_one_directory(cli, moved_nml, tmp_path):
    csv = tmp_path / 'datasets.csv'
    csv.write_text(f'# nml_file,nml_from,nml_to\n{moved_nml},/sync/raw,raw\n{moved_nml},/sync/raw,\n{moved_nml},,raw\n')
    run = cli('process_wf', csv, '--yes')
    assert run.exit_code == ExitCode.INPUT
    assert 'line 3: `nml_from` is given without `nml_to`' in run.output
    assert 'line 4: `nml_to` is given without `nml_from`' in run.output
    assert not written(tmp_path)


@pytest.mark.parametrize(
    'flags, code, message',
    [
        (['--from', '/sync/raw', '--to', 'empty'], ExitCode.INPUT, 'Image not found'),
        (['--from', '/sync/ra', '--to', 'raw'], ExitCode.INPUT, 'are not in /sync/ra: /sync/raw/a/xtal_1'),
        (['--from', '/sync/raw'], ExitCode.USAGE, '--from and --to must be given together'),
        (['--to', 'raw'], ExitCode.USAGE, '--from and --to must be given together'),
        (['--from', '/sync/raw', '--to', 'none'], ExitCode.USAGE, 'does not exist'),
    ],
)
def test_problems_with_moved_images(cli, moved_nml, tmp_path, flags, code, message):
    # A directory that exists, but without images
    (tmp_path / 'empty/a').mkdir(parents=True)
    run = cli('process_wf', moved_nml, *flags, '--yes')
    assert run.exit_code == code, run.output
    assert message in run.output
    assert not written(tmp_path)


def test_same_folders_as_the_images(cli, tmp_path):
    # Relative to the raw data
    run = cli('process', 'a/xtal_1_00001.cbf.gz', '-i', 'raw', '-o', 'out', '--out-subdir', 'first', '-y')
    assert run.exit_code == 0, run.output
    assert 'out/a/first/xtl_process_run01' in written(tmp_path)


def test_workflow_again(cli, nml, tmp_path):
    """Each run gets the next number, also if the output directory comes from flags or a CSV file."""
    csv = tmp_path / 'datasets.csv'
    csv.write_text(f'# nml_file,output_dir,output_subdir\n{nml},xtal,results\n')
    for args in ([nml, '-o', 'out', '--out-subdir', 'results'], [csv, '-o', 'out']):
        for _ in range(2):
            run = cli('process_wf', *args, '--yes', '--csv-dir', 'lists')
            assert run.exit_code == 0, run.output
    runs = {path.relative_to(tmp_path / 'out').as_posix() for path in tmp_path.rglob('xtl_process_wf_run*')}
    assert runs == {
        f'{directory}/results/xtl_process_wf_run{number}'
        for directory in ('a/xtal_1', 'xtal')
        for number in ('01', '02')
    }


def test_merge(cli, tmp_path):
    images = ['raw/a/xtal_1_00001.cbf.gz', 'raw/b/xtal_1_00001.cbf.gz']
    run = cli('process', *images, '--merge', '--dry')
    assert run.exit_code == 0 and '1 run with 2 sweeps' in run.output

    (tmp_path / 'datasets.csv').write_text('# first_image\n')
    run = cli('process', 'datasets.csv', '--merge', '--dry')
    assert run.exit_code == ExitCode.USAGE and run.output.startswith('Error: --merge is only for images')


@pytest.mark.parametrize('command', ['process', 'process_wf'])
def test_dry(cli, system, checked, nml, tmp_path, command):
    """It needs neither Linux nor autoPROC nor a terminal, and writes nothing."""
    system('windows')
    before = set(tmp_path.rglob('*'))
    files = {'process': 'raw/a/xtal_1_00001.cbf.gz', 'process_wf': nml}
    args = (command, files[command], '--dry', '-s', 'P212121', '-M', 'SlsPXIII')
    run = cli(*args)
    assert run.exit_code == 0, run.output
    assert not checked
    assert 'Found 1 run' in run.output and 'Use --yes to also print the macro files' in run.output
    assert 'symm=' not in run.output

    run = cli(*args, '--yes')
    assert run.exit_code == 0, run.output
    assert ' Run 1: xtal_1 ' in run.output
    assert 'symm=P212121\n' in run.output and '-M SlsPXIII' in run.output
    assert set(tmp_path.rglob('*')) == before


def test_on_another_system(cli, system, tmp_path):
    """Before it looks for images."""
    system('windows')
    run = cli('process', 'raw/none.cbf', '--yes')
    assert run.exit_code == ExitCode.REQUIREMENTS
    assert run.output.startswith('This only runs on Linux')
    assert not written(tmp_path)


def test_asks_first(cli, monkeypatch, tmp_path):
    image = 'raw/a/xtal_1_00001.cbf.gz'
    run = cli('process', image)
    assert run.exit_code == ExitCode.USAGE and 'use --yes' in run.output  # not a terminal

    questions = []
    monkeypatch.setattr(ConsoleIO, 'confirm', lambda self, question, **kwargs: questions.append(question))
    confirm_or_exit = ConsoleIO.confirm_or_exit

    def in_a_terminal(self, *args):
        # The runner replaces stdin
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr('sys.stdin.isatty', lambda: True)
            confirm_or_exit(self, *args)

    monkeypatch.setattr(ConsoleIO, 'confirm_or_exit', in_a_terminal)
    assert cli('process', image).exit_code == ExitCode.STOPPED
    assert questions == ['Start 1 run?']
    assert not written(tmp_path)


@pytest.mark.parametrize('job_failure_code, exit_code', [(False, 0), (True, ExitCode.JOB_FAILED)])
def test_failed_run(cli, monkeypatch, job_failure_code, exit_code):
    monkeypatch.setattr(settings.cli, 'job_failure_code', job_failure_code)
    run = cli('process', 'raw/b/xtal_1_00001.cbf.gz', '--yes')
    assert run.exit_code == exit_code, run.output
    assert ': 0 completed, 1 failed\n' in run.output


@pytest.mark.parametrize(
    'args, code, message',
    [
        (['process', 'raw/none_1.cbf'], ExitCode.INPUT, 'Image not found'),
        (['process', 'none.csv'], ExitCode.INPUT, 'No such file or directory'),
        (['process', 'raw/a/xtal_1_00001.cbf.gz', '-R', 'none.mtz'], ExitCode.INPUT, 'Reference MTZ file not found'),
        (['process', 'raw/a/xtal_1_00001.cbf.gz', '--label', 'a b'], ExitCode.USAGE, 'A label can only have'),
        (['process', 'raw/a/xtal_1_00001.cbf.gz', '-i', 'none'], ExitCode.USAGE, 'does not exist'),
        (['process', 'raw/a/xtal_1_00001.cbf.gz', '-n', '0'], ExitCode.USAGE, "Invalid value for '-n'"),
        (['process_wf', 'none.nml'], ExitCode.INPUT, 'No such file or directory'),
    ],
)
def test_problems(cli, tmp_path, args, code, message):
    run = cli(*args, '--yes')
    assert run.exit_code == code, run.output
    assert message in run.output
    assert not written(tmp_path)


@pytest.mark.parametrize('command', [cli_autoproc_process, cli_autoproc_process_wf])
def test_csv_files_in_the_help(tmp_path, command):
    """The commands can read them."""
    (file,) = get_examples(command).files
    (tmp_path / file.name).write_text(file.text)
    datasets = read_csv(tmp_path / file.name, workflow=command is cli_autoproc_process_wf)
    assert len(datasets.rows) == 2 and not datasets.unknown_columns


@pytest.mark.parametrize(
    'command, merge, image_paths',
    [('process', ['--merge'], []), ('process_wf', [], ['Update image paths', '--from', '--to'])],
)
def test_help(cli, command, merge, image_paths):
    output = cli(command, '--help').output
    # The groups and their flags, in order
    expected = [
        *('Options', '--dry', '--yes', 'Main parameters', '--unit-cell', 'Reference files', 'Scaling'),
        *('Output parameters', '--out-dir', '--label', '--csv-dir', *merge),
        *('Folder structure', '--raw-dir', '--out-subdir', *image_paths),
        *('Expert parameters', '--wavelength', '--macro', '--extra', '--h5-path'),
        *('Parallelization', '--no-jobs', '--xds-jobs', '--xds-proc', 'Job execution', 'Debugging'),
    ]
    page = output[output.index(' Options ') :]
    positions = [page.find(f' {text} ') for text in expected]
    assert -1 not in positions and positions == sorted(positions), dict(zip(expected, positions))
    for flag, others in (('--merge', merge), ('--from', image_paths)):
        assert (f' {flag} ' in page) == (flag in others)
