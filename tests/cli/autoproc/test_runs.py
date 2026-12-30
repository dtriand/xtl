import asyncio
import io
from pathlib import Path
import re

import pytest
import typer

from tests.diffraction.jobs.gphl.autoproc.helpers import StandInBatchJob, StandInProcessJob, StandInProcessWFJob
from tests.diffraction.jobs.gphl.test_autoproc_reference import NML
from xtl.cli.autoproc import runs
from xtl.cli.autoproc.runs import (
    CSV_COLUMNS,
    create_run_list,
    plan_runs,
    print_macros,
    start_runs,
)
from xtl.diffraction.jobs.gphl.autoproc.datasets import DatasetPaths
from xtl.shared.cli import Caller, ExitCode
from xtl.tui.console import ConsoleIO
from xtl_core.containers import Table


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """Three sweeps, one with missing images. The current directory is the one above them."""
    images = {'a/xtal_1': range(1, 6), 'a/xtal_2': (1, 2, 5, 7, 9, 11), 'b/xtal_1': range(1, 4)}
    for name, numbers in images.items():
        for number in numbers:
            file = tmp_path / 'raw' / f'{name}_{number:05d}.cbf.gz'
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
    monkeypatch.chdir(tmp_path)
    return Path('raw')


@pytest.fixture
def make_console(monkeypatch, tmp_path):
    """Makes the console of a command, whose files don't go to the real state directory."""
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path / 'state'))
    return lambda: ConsoleIO(file=io.StringIO(), width=300, caller=Caller('xtl.autoproc', ('process',)))


@pytest.fixture
def plan(make_console, capsys):
    """
    Plan runs, and return them with what was printed, errors and warnings last. If it stopped, the exit code instead of
    the runs.
    """

    async def plan(*files, options=None, paths=None, **kwargs):
        console = make_console()
        try:
            planned = await plan_runs(console, files, DatasetPaths(**paths or {}), options or {}, **kwargs)
        except typer.Exit as e:
            planned = e.exit_code
        return planned, console.file.getvalue() + capsys.readouterr().err

    return plan


def table(output: str) -> list[list[str]]:
    """The cells of each line of the table, without the empty ones."""
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('Run'))
    stop = next(i for i, line in enumerate(lines) if ' sweep' in line and i > start)
    return [[cell.strip() for cell in line.split('  ') if cell.strip()] for line in lines[start + 1 : stop]]


def files_in(directory: Path) -> set[Path]:
    return set(directory.rglob('*'))


@pytest.mark.asyncio
async def test_images(raw, plan, tmp_path):
    before = files_in(tmp_path)
    planned, output = await plan(raw / 'a/xtal_1_00003.cbf.gz', raw / 'a/xtal_2_00001.cbf.gz', label='p21')
    run = 'xtl_process_run<NN>_p21'
    assert table(output) == [
        ['1', str(raw / 'a/xtal_1_#####.cbf.gz'), '5', '-', str(Path('a/xtal_1', run))],
        ['2', str(raw / 'a/xtal_2_#####.cbf.gz'), '6', '3-4, 6, 8 and 1 more (5 images)', str(Path('a/xtal_2', run))],
    ]
    assert '2 runs with 2 sweeps' in output
    assert [plan.config.job_directory.parent for plan in planned] == [tmp_path / 'a/xtal_1', tmp_path / 'a/xtal_2']
    assert files_in(tmp_path) == before


@pytest.mark.asyncio
async def test_merged(raw, plan):
    planned, output = await plan(raw / 'a/xtal_1_00001.cbf.gz', raw / 'b/xtal_1_00001.cbf.gz', merge=True)
    assert [len(row) for row in table(output)] == [5, 3]  # the number and the folder are only on the first line
    assert '1 run with 2 sweeps' in output
    assert len(planned[0].config.sweeps) == 2


@pytest.mark.asyncio
async def test_csv(raw, plan, tmp_path):
    csv = tmp_path / 'datasets.csv'
    csv.write_text(
        '# first_image,group_id,space_group,label,notes\n'
        'a/xtal_1_00001.cbf.gz,1,P21,,x\n'
        'b/xtal_1_00001.cbf.gz,2,,mine,y\n'
        'a/xtal_2_00001.cbf.gz,1,,,z\n'
    )
    planned, output = await plan(
        csv, paths={'raw_data_dir': 'raw', 'processed_data_dir': 'out'}, options={'space_group': 'C2'}, label='all'
    )
    assert 'Warning: ' in output and 'unknown columns, which are ignored: `notes`' in output
    assert [plan.directory for plan in planned] == [
        str(Path('out/a/xtl_process_run<NN>_all')),
        str(Path('out/b/xtl_process_run<NN>_mine')),
    ]
    assert [plan.config.options.space_group.hm for plan in planned] == ['P 1 21 1', 'C 1 2 1']


@pytest.mark.asyncio
async def test_all_problems_of_the_images(raw, plan, tmp_path):
    before = files_in(tmp_path)
    planned, output = await plan(raw / 'a/no_1.cbf', raw / 'a/xtal_1_00001.cbf.gz', raw / 'c/xtal_1.cbf')
    assert planned == ExitCode.INPUT
    title, *problems = output.splitlines()
    assert title == 'Error: Some datasets cannot be processed:'
    assert [problem.split(': ')[0].strip() for problem in problems] == [
        str(raw / 'a/no_1.cbf'),
        str(raw / 'c/xtal_1.cbf'),
    ]
    assert all('Image not found' in problem for problem in problems)
    assert files_in(tmp_path) == before


@pytest.mark.asyncio
async def test_images_that_autoproc_cannot_read(tmp_path, plan):
    (tmp_path / 'a,b').mkdir()
    image = tmp_path / 'a,b/xtal_1_0001.cbf'
    image.touch()
    planned, output = await plan(image)
    assert planned == ExitCode.INPUT
    assert "autoPROC cannot be given images with ',' in their path" in output


@pytest.mark.asyncio
async def test_missing_package(raw, plan, monkeypatch):
    """It isn't a problem of the datasets: the command tells how to install it."""

    def find_sweep(*args):
        raise ModuleNotFoundError("No module named 'h5py'", name='h5py')

    monkeypatch.setattr('xtl.diffraction.jobs.sweeps.find_sweep', find_sweep)
    with pytest.raises(ModuleNotFoundError):
        await plan(raw / 'a/xtal_1_00001.cbf.gz')


@pytest.mark.parametrize(
    'files, kwargs, message',
    [
        (['a.csv', 'b_1.cbf'], {}, 'A CSV file must be the only input'),
        (['a.csv', 'b.csv'], {}, 'A CSV file must be the only input'),
        (['b_1.cbf', 'a.nml'], {}, 'Namelist files are for process_wf, not for process: a.nml'),
        (['b_1.cbf'], {'label': 'a b'}, "A label can only have letters, .* not 'a b'"),
    ],
)
@pytest.mark.asyncio
async def test_not_valid_arguments(plan, files, kwargs, message):
    code, output = await plan(*files, **kwargs)
    assert code == ExitCode.USAGE
    assert re.match(f'Error: {message}', output)


@pytest.mark.asyncio
async def test_no_csv_file(plan, tmp_path):
    planned, output = await plan(tmp_path / 'datasets.csv')
    assert planned == ExitCode.INPUT
    assert output == f'Error: No such file or directory: {tmp_path / "datasets.csv"}\n'


@pytest.mark.asyncio
async def test_workflow(raw, plan, tmp_path):
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', (tmp_path / 'raw/a').as_posix()))
    planned, output = await plan(file, workflow=True)
    assert '1 run with 2 sweeps' in output
    # The file has only the images 1-5 of the second sweep
    assert [row[-2:] for row in table(output)] == [['-', str(Path('a/xtal_1/xtl_process_wf_run<NN>'))], ['3', '3-4']]
    assert planned[0].config.nml_file == file


@pytest.mark.asyncio
async def test_workflow_with_fewer_images_than_in_the_file(raw, plan, tmp_path):
    for image in (4, 5):
        (raw / f'a/xtal_1_{image:05d}.cbf.gz').unlink()
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', (tmp_path / 'raw/a').as_posix()))
    planned, output = await plan(file, workflow=True)
    assert 'Warning: ' in output and 'has the images 1-5, but there are only 1-3' in output
    assert table(output)[0][2:4] == ['3', '4-5']


@pytest.mark.asyncio
async def test_hdf5_images_that_are_not_counted(plan, tmp_path):
    (tmp_path / 'xtal_1_master.h5').touch()
    _, output = await plan(tmp_path / 'xtal_1_master.h5')
    assert table(output)[0][2:4] == ['?', '?']
    assert 'only counted and checked with --h5-path' in output


@pytest.mark.asyncio
async def test_workflow_with_problems(plan, tmp_path):
    (tmp_path / 'empty.nml').touch()
    planned, output = await plan(tmp_path / 'empty.nml', tmp_path / 'missing.nml', workflow=True)
    assert planned == ExitCode.INPUT
    assert [line.split(': ')[0].strip() for line in output.splitlines()[1:]] == [
        str(tmp_path / 'empty.nml'),
        str(tmp_path / 'missing.nml'),
    ]


@pytest.fixture
def start(make_console, monkeypatch, tmp_path):
    """
    Start runs of a stand-in for autoPROC, which copies the directory ``autoproc`` that is next to the images. Returns
    what was printed, the number of failed runs that the console counted, and the lines of the CSV file.
    """
    monkeypatch.setattr(runs, 'AutoPROCProcessJob', StandInProcessJob)
    monkeypatch.setattr(runs, 'AutoPROCProcessWFJob', StandInProcessWFJob)

    async def start(planned, **kwargs):
        console = make_console()
        await start_runs(console, planned, **kwargs)
        lines = []
        for file in (tmp_path / 'state' / 'xtl.autoproc').glob('xtl.autoproc_process_*_datasets_output.csv'):
            table = Table.from_csv(file, header_line=0, header_char='#')
            lines += [dict(zip(table.headers, row)) for row in table]
        return console.file.getvalue(), console.failed_jobs, lines

    return start


def write_output(directory: Path, *names: str) -> None:
    """What the stand-in for autoPROC writes for the images in a directory."""
    (directory / 'autoproc').mkdir()
    for name in names:
        (directory / 'autoproc' / name).write_bytes(bytes(1024))


ISO, ANISO = 'truncate-unique.mtz', 'staraniso_alldata-unique.mtz'


@pytest.mark.asyncio
async def test_start(raw, plan, start, tmp_path):
    write_output(raw / 'a', ISO, ANISO)
    write_output(raw / 'b', ISO)
    csv = tmp_path / 'datasets.csv'
    csv.write_text(
        '# first_image,group_id,label,output_subdir,mtz_dataset_name\n'
        'a/xtal_1_00001.cbf.gz,x,mine,p21,peak\n'
        'a/xtal_2_00001.cbf.gz,x,,p21,\n'
        'b/xtal_1_00001.cbf.gz,,,,\n'
    )
    planned, _ = await plan(csv, paths={'raw_data_dir': 'raw', 'processed_data_dir': 'out'})
    output, failed, lines = await start(planned, max_jobs=2)
    assert failed == 0, output
    first, last = tmp_path / 'out/a/p21/xtl_process_run01_mine', tmp_path / 'out/b/xtl_process_run01'
    assert f'Run 1: completed, {first.relative_to(tmp_path)} (2.0 KB)\n' in output
    assert f'Run 2: completed (isotropic only), {last.relative_to(tmp_path)} (1.0 KB)\n' in output
    assert ': 2 completed (1 of which only with isotropic cutoff), 0 failed\n' in output
    assert 'Disk space used: 3.0 KB\n' in output
    assert 'List of runs: ' in output

    lines.sort(key=lambda line: (line['job_dir'], line['sweep_id']))
    assert [list(line) for line in lines] == [list(CSV_COLUMNS)] * 3
    ids = planned[0].config.sweep_ids
    assert lines[1] == {
        'job_dir': str(first),
        'run_no': '1',
        'success': 'True',
        'outcome': 'complete',
        'disk_space_gb': '0.000',
        'sweep_id': '2',
        'autoproc_id': ids[1],
        'group_id': 'x',
        'label': 'mine',
        'dataset_name': 'xtal_2',
        'dataset_dir': 'a',
        'first_image': str(tmp_path / 'raw/a/xtal_2_00001.cbf.gz'),
        'nml_file': '',
        'raw_data_dir': str(tmp_path / 'raw'),
        'processed_data_dir': str(tmp_path / 'out'),
        'output_dir': 'a',
        'output_subdir': 'p21',
        'mtz_project_name': '',
        'mtz_crystal_name': '',
        'mtz_dataset_name': 'peak',
    }
    assert (lines[2]['outcome'], lines[2]['success'], lines[2]['job_dir']) == ('isotropic_only', 'True', str(last))


@pytest.mark.asyncio
async def test_start_with_a_failed_run(raw, plan, start):
    write_output(raw / 'a', ISO, ANISO)
    planned, _ = await plan(raw / 'b/xtal_1_00001.cbf.gz', raw / 'a/xtal_1_00001.cbf.gz')
    output, failed, lines = await start(planned)
    assert failed == 1  # not an error of the command
    # With its size and the reason, before the next run
    start_, _, end = output.partition('Run 2: completed')
    directory = re.escape(str(Path('b/xtal_1/xtl_process_run01')))
    assert re.search(
        rf'Run 1: failed, {directory} \([\d.]+ \w*B\)\n  Error: autoPROC wrote no merged reflections, see .+\n', start_
    )
    assert 'no merged reflections' not in end and 'An error occurred' not in end
    assert ': 1 completed, 1 failed\n' in end
    assert 'The full log of a run is in xtl.log' in end
    # As they finish, also the one that failed
    assert [(line['outcome'], line['success']) for line in lines] == [('failed', 'False'), ('complete', 'True')]
    assert Path(lines[0]['job_dir']).is_dir()


@pytest.mark.asyncio
async def test_start_with_a_failed_step(raw, plan, monkeypatch, start):
    """There are no results then, but the files are still counted."""

    def fails(self):
        (self.config.job_directory / 'left').write_bytes(bytes(2 * 1024**2))
        raise OSError(28, 'No space left', 'file.dat')

    monkeypatch.setattr(StandInBatchJob, '_write_macro', fails)
    planned, _ = await plan(raw / 'a/xtal_1_00001.cbf.gz')
    output, failed, (line,) = await start(planned)
    assert failed == 1
    assert '\n  Error: No space left: file.dat\n' in output
    assert ' (2.0 MB)\n' in output
    assert (line['outcome'], line['disk_space_gb']) == ('failed', '0.002')


@pytest.mark.asyncio
async def test_runs_are_reported_as_they_finish(raw, plan, monkeypatch, start, make_console, tmp_path):
    """Also if the others are cancelled then."""
    write_output(raw / 'a', ISO, ANISO)
    planned, _ = await plan(*(raw / f'a/xtal_{i}_00001.cbf.gz' for i in (1, 2)))
    console = make_console()
    append = runs.append_to_run_list

    def interrupted(*args, **kwargs):
        append(*args, **kwargs)
        assert 'Run 1: completed, ' in console.file.getvalue()
        raise asyncio.CancelledError

    monkeypatch.setattr(runs, 'append_to_run_list', interrupted)
    with pytest.raises(asyncio.CancelledError):
        await start_runs(console, planned, csv_dir=tmp_path / 'lists')
    output = console.file.getvalue()
    assert 'Run 2' not in output
    assert ': 1 completed, 0 failed, 1 cancelled\n' in output
    (file,) = (tmp_path / 'lists').iterdir()
    assert f'List of runs: {file}\n' in output
    assert len(file.read_text().splitlines()) == 2


@pytest.mark.asyncio
async def test_start_a_workflow(raw, plan, monkeypatch, start, tmp_path):
    write_output(raw / 'a', ISO, ANISO)
    monkeypatch.setattr(runs, '_disk_space', lambda result: 3 * 1024**3 // 2)
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', (tmp_path / 'raw/a').as_posix()))
    planned, _ = await plan(file, workflow=True)
    output, failed, lines = await start(planned)
    assert failed == 0
    assert 'Disk space used: 1.5 GB\n' in output
    assert [line['disk_space_gb'] for line in lines] == ['1.500'] * 2  # of the run, on the line of each sweep
    assert [(line['autoproc_id'], line['nml_file']) for line in lines] == [('001', str(file)), ('002', str(file))]
    assert Path(lines[0]['job_dir']).name == 'xtl_process_wf_run01'


@pytest.mark.asyncio
async def test_images_of_the_same_sweep(raw, plan, start, tmp_path):
    """Each sweep keeps its own dataset."""
    csv = tmp_path / 'datasets.csv'
    csv.write_text(
        '# first_image,group_id\n'
        f'{tmp_path}/raw/a/xtal_1_00001.cbf.gz,1\n'
        f'{tmp_path}/raw/a/xtal_1_00002.cbf.gz,1\n'
        f'{tmp_path}/raw/b/xtal_1_00001.cbf.gz,1\n'
    )
    planned, _ = await plan(csv)
    assert [row.source for row in planned[0].rows] == ['line 2', 'line 4']


@pytest.mark.asyncio
async def test_start_without_a_list(raw, plan, start, tmp_path, capsys):
    """Nothing runs if the CSV file can't be written."""
    planned, _ = await plan(raw / 'a/xtal_1_00001.cbf.gz')
    (tmp_path / 'file').touch()
    with pytest.raises(typer.Exit) as error:
        await start(planned, csv_dir=tmp_path / 'file')
    assert error.value.exit_code == ExitCode.OUTPUT
    assert capsys.readouterr().err.startswith('Error: Failed to create the list of runs: ')
    assert not (tmp_path / 'a').exists()


def test_run_lists_have_their_own_names(tmp_path):
    files = [create_run_list(tmp_path / 'new' / 'runs.csv') for _ in range(3)]
    assert [file.name for file in files] == ['runs.csv', 'runs_2.csv', 'runs_3.csv']
    assert {file.read_text().splitlines()[0] for file in files} == {f'# {",".join(CSV_COLUMNS)}'}


@pytest.mark.asyncio
async def test_print_macros(raw, plan):
    planned, _ = await plan(
        raw / 'a/xtal_1_00001.cbf.gz', raw / 'b/xtal_1_00001.cbf.gz', options={'space_group': 'P21'}
    )
    console = ConsoleIO(file=io.StringIO(), width=40)
    print_macros(console, planned)
    output = console.file.getvalue()
    assert 'Macro file of run 2, for process:' in output
    # As it will be in the file, whatever the width of the terminal
    assert all(plan.config.to_macro() in output for plan in planned)
