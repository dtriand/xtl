import io
from pathlib import Path
import re

import pytest

from tests.diffraction.jobs.gphl.test_autoproc_reference import NML
from xtl.cli.autoproc._helpers.planning import plan_runs, print_macros, runs_table
from xtl.diffraction.jobs.gphl.autoproc import inputs
from xtl.diffraction.jobs.gphl.autoproc.datasets import DatasetPaths
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO


def table(output: str) -> list[list[str]]:
    """The cells of each line of the table, without the empty ones."""
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('Run'))
    stop = next(i for i, line in enumerate(lines) if ' sweep' in line and i > start)
    # Without the line below the header
    return [[cell.strip() for cell in line.split('  ') if cell.strip()] for line in lines[start + 2 : stop]]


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
async def test_images_of_the_same_sweep(raw, plan, tmp_path):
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
        (['a.csv'], {'merge': True}, '--merge is only for images: '),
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


def colored(text) -> list[tuple[str, str]]:
    """The parts of a text that have a color, without the slashes around them."""
    return [(text.plain[span.start : span.end].strip('/\\'), span.style) for span in text.spans]


@pytest.mark.parametrize(
    'image, paths, images, output',
    [
        # Named after the images
        ('raw/a/xtal_1_00001.cbf.gz', {}, ['a', 'xtal_1'], [('a', 'cyan'), ('xtal_1', 'green')]),
        # The same folders as the images, below others
        (
            'a/xtal_1_00001.cbf.gz',
            {'raw_data_dir': 'raw', 'processed_data_dir': 'out', 'output_subdir': 'b/c'},
            ['a', 'xtal_1'],
            [('a', 'cyan'), (str(Path('b/c')), 'magenta')],
        ),
        # The output is not below the current directory
        (
            'raw/a/xtal_1_00001.cbf.gz',
            {'processed_data_dir': '../out', 'output_dir': 'x/y'},
            ['a', 'xtal_1'],
            [(str(Path('x/y')), 'cyan')],
        ),
    ],
)
@pytest.mark.asyncio
async def test_colors_of_the_paths(raw, plan, image, paths, images, output):
    (planned,), _ = await plan(image, paths=paths, label='mine')
    cells = [list(column.cells)[0] for column in runs_table([planned], color_paths=True).columns]
    assert colored(cells[1]) == [(images[0], 'cyan'), (images[1], 'green')]
    assert colored(cells[4]) == [*output, ('mine', 'yellow')]
    assert cells[1].plain == str(raw / 'a/xtal_1_#####.cbf.gz')
    assert cells[4].plain == planned.directory


@pytest.mark.asyncio
async def test_key_of_the_colors(raw, plan):
    """Only of those that are there."""
    image = raw / 'a/xtal_1_00001.cbf.gz'
    planned, _ = await plan(image)
    assert runs_table(planned).caption is None
    assert runs_table(planned, color_paths=True).caption.plain == 'Colors: dataset folder, dataset name'
    planned, _ = await plan(image, paths={'output_subdir': 'b'}, label='mine')
    key = runs_table(planned, color_paths=True).caption
    assert key.plain == 'Colors: dataset folder, dataset name, output subfolder, label'
    assert ('label', 'yellow') in colored(key)


@pytest.mark.parametrize(
    'verbose, color_system, has_colors', [(1, 'standard', True), (0, 'standard', False), (1, None, False)]
)
@pytest.mark.asyncio
async def test_colors_are_only_for_verbose(raw, monkeypatch, verbose, color_system, has_colors):
    monkeypatch.delenv('NO_COLOR', raising=False)
    console = ConsoleIO(file=io.StringIO(), width=300, force_terminal=True, color_system=color_system, verbose=verbose)
    await plan_runs(console, [raw / 'a/xtal_1_00001.cbf.gz'], DatasetPaths(), {})
    output = console.file.getvalue()
    assert 'Found 1 run' in output
    assert ('Colors: ' in output) is has_colors
    assert bool(re.search(r'\x1b\[3m +Colors: ', output)) is has_colors  # in italics, and centered
    assert ('\x1b[32m/xtal_1\x1b[0m' in output.replace('\\', '/')) is has_colors


@pytest.mark.asyncio
async def test_print_macros(raw, plan, monkeypatch):
    monkeypatch.setattr(inputs, 'get_docstring', lambda: 'Generated by xtl')  # without the time
    planned, _ = await plan(
        raw / 'a/xtal_1_00001.cbf.gz', raw / 'b/xtal_1_00001.cbf.gz', options={'space_group': 'P21'}
    )
    console = ConsoleIO(file=io.StringIO(), width=40, assume_yes=True)
    print_macros(console, planned)
    output = console.file.getvalue()
    assert re.search('^─+ Run 2: xtal_1 ─+$', output, re.MULTILINE)
    # As it will be in the file, whatever the width of the terminal
    assert all(plan.config.to_macro() in output for plan in planned)


@pytest.mark.parametrize('answer', [True, False])
@pytest.mark.asyncio
async def test_asks_before_printing_macros(raw, plan, monkeypatch, answer):
    planned, _ = await plan(raw / 'a/xtal_1_00001.cbf.gz')
    questions = []

    def confirm(self, question, *, default):
        questions.append((question, default))
        return answer

    monkeypatch.setattr(ConsoleIO, 'confirm', confirm)
    monkeypatch.setattr('sys.stdin', io.StringIO())
    monkeypatch.setattr('sys.stdin.isatty', lambda: True, raising=False)
    console = ConsoleIO(file=io.StringIO(), force_terminal=True)
    print_macros(console, planned)
    assert questions == [('Print the macro file?', False)]
    assert ('# autoPROC macro file' in console.file.getvalue()) is answer

    # The question would be in the file
    console = ConsoleIO(file=io.StringIO(), force_terminal=False)
    print_macros(console, planned)
    assert len(questions) == 1
    assert console.file.getvalue() == 'Use --yes to also print the macro files\n'
