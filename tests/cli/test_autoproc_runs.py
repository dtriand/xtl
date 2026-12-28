import io
from pathlib import Path

import pytest
import typer

from tests.diffraction.jobs.gphl.test_autoproc_reference import NML
from xtl.cli.autoproc.runs import plan_runs, print_macros, read_inputs
from xtl.diffraction.jobs.gphl.autoproc.datasets import DatasetPaths
from xtl.tui.console import ConsoleIO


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
def plan():
    """Plan runs, and return them with what was printed; None for the runs if it stopped."""

    async def plan(*files, options=None, paths=None, **kwargs):
        console = ConsoleIO(file=io.StringIO(), width=300)
        try:
            planned = await plan_runs(console, files, DatasetPaths(**paths or {}), options or {}, **kwargs)
        except typer.Exit as e:
            assert e.exit_code == 1
            planned = None
        return planned, console.file.getvalue()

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
    run = 'xtl_autoproc_run<NN>_p21'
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
        str(Path('out/a/xtl_autoproc_run<NN>_all')),
        str(Path('out/b/xtl_autoproc_run<NN>_mine')),
    ]
    assert [plan.config.options.space_group.hm for plan in planned] == ['P 1 21 1', 'C 1 2 1']


@pytest.mark.asyncio
async def test_all_problems_of_the_images(raw, plan, tmp_path):
    before = files_in(tmp_path)
    planned, output = await plan(raw / 'a/no_1.cbf', raw / 'a/xtal_1_00001.cbf.gz', raw / 'c/xtal_1.cbf')
    assert planned is None
    title, *problems = output.splitlines()
    assert title == 'Some datasets cannot be processed:'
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
    assert planned is None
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
def test_not_valid_inputs(files, kwargs, message):
    with pytest.raises(ValueError, match=message):
        read_inputs(files, DatasetPaths(), **kwargs)


@pytest.mark.asyncio
async def test_no_csv_file(plan, tmp_path):
    planned, output = await plan(tmp_path / 'datasets.csv')
    assert planned is None
    assert output == f'No such file or directory: {tmp_path / "datasets.csv"}\n'


@pytest.mark.asyncio
async def test_workflow(raw, plan, tmp_path):
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', (tmp_path / 'raw/a').as_posix()))
    planned, output = await plan(file, workflow=True)
    assert '1 run with 2 sweeps' in output
    # The file has only the images 1-5 of the second sweep
    assert [row[-2:] for row in table(output)] == [['-', str(Path('a/xtal_1/xtl_autoproc_wf_run<NN>'))], ['3', '3-4']]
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
    assert planned is None
    assert [line.split(': ')[0].strip() for line in output.splitlines()[1:]] == [
        str(tmp_path / 'empty.nml'),
        str(tmp_path / 'missing.nml'),
    ]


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
