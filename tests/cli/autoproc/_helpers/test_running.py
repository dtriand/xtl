import asyncio
from pathlib import Path
import re

import pytest
import typer

from tests.diffraction.jobs.gphl.autoproc.helpers import StandInBatchJob, StandInProcessJob, StandInProcessWFJob
from tests.diffraction.jobs.gphl.test_autoproc_reference import NML
from xtl.cli.autoproc._helpers import planning, running
from xtl.cli.autoproc._helpers.run_list import CSV_COLUMNS
from xtl.cli.autoproc._helpers.running import start_runs
from xtl.shared.cli import ExitCode
from xtl_core.containers import Table


@pytest.fixture
def start(make_console, monkeypatch, tmp_path):
    """
    Start runs of a stand-in for autoPROC, which copies the directory ``autoproc`` that is next to the images. Returns
    what was printed, the number of failed runs that the console counted, and the lines of the CSV file.
    """
    monkeypatch.setattr(planning, 'AutoPROCProcessJob', StandInProcessJob)
    monkeypatch.setattr(planning, 'AutoPROCProcessWFJob', StandInProcessWFJob)

    async def start(planned, *, verbose=0, **kwargs):
        console = make_console()
        console.verbose = verbose
        await start_runs(console, planned, **kwargs)
        lines = []
        for file in (tmp_path / 'state' / 'xtl.autoproc').glob('xtl.autoproc_process_*_runs.csv'):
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
    output, failed, lines = await start(planned, max_jobs=2, verbose=1)
    assert failed == 0, output
    first, last = tmp_path / 'out/a/p21/xtl_process_run01_mine', tmp_path / 'out/b/xtl_process_run01'
    assert f'Run 1: completed, {first.relative_to(tmp_path)} (2.0 KB)\n' in output
    assert f'Run 2: completed (isotropic only), {last.relative_to(tmp_path)} (1.0 KB)\n' in output
    assert re.search(r'^Ran 2 jobs in 0:00:\d\d: 2 completed \(1 isotropic only\)\n', output, re.MULTILINE)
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
    assert 'Disk space used' not in end  # only with -v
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
async def test_start_without_the_directory_of_a_run(raw, plan, start, tmp_path):
    """The other runs go on. There is no log to look at."""
    write_output(raw / 'a', ISO, ANISO)
    (tmp_path / 'a').mkdir()
    (tmp_path / 'a/xtal_1').touch()  # in the way of the directory
    planned, _ = await plan(*(raw / f'a/xtal_{i}_00001.cbf.gz' for i in (1, 2)))
    output, failed, lines = await start(planned)
    assert failed == 1
    assert re.search(r'^Run 1: failed\n  Error: .*xtal_1', output, re.MULTILINE)
    assert ': 1 completed, 1 failed\n' in output
    assert 'xtl.log' not in output
    assert [(line['outcome'], bool(line['job_dir'])) for line in lines] == [('failed', False), ('complete', True)]


@pytest.mark.asyncio
async def test_runs_are_reported_as_they_finish(raw, plan, monkeypatch, start, make_console, tmp_path):
    """Also if the others are cancelled then."""
    write_output(raw / 'a', ISO, ANISO)
    planned, _ = await plan(*(raw / f'a/xtal_{i}_00001.cbf.gz' for i in (1, 2)))
    console = make_console()
    append = running.append_to_run_list

    def interrupted(*args, **kwargs):
        append(*args, **kwargs)
        assert 'Run 1: completed, ' in console.file.getvalue()
        raise asyncio.CancelledError

    monkeypatch.setattr(running, 'append_to_run_list', interrupted)
    with pytest.raises(asyncio.CancelledError):
        await start_runs(console, planned, csv_dir=tmp_path / 'lists')
    output = console.file.getvalue()
    assert 'Run 2: ' not in output
    assert ': 1 completed, 1 cancelled\n' in output
    (file,) = (tmp_path / 'lists').iterdir()
    assert f'List of runs: {file}\n' in output
    assert len(file.read_text().splitlines()) == 2


@pytest.mark.asyncio
async def test_all_runs_are_cancelled(raw, plan, monkeypatch, start, make_console, tmp_path):
    """There is nothing to list then."""
    started = asyncio.Event()

    async def runs_for_long(self):
        started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(StandInBatchJob, '_execute', runs_for_long)
    planned, _ = await plan(*(raw / f'a/xtal_{i}_00001.cbf.gz' for i in (1, 2)))
    console = make_console()
    task = asyncio.create_task(start_runs(console, planned, csv_dir=tmp_path / 'lists'))
    await asyncio.wait_for(started.wait(), 30)
    assert len(list((tmp_path / 'lists').iterdir())) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    output = console.file.getvalue()
    assert ': 0 completed, 2 cancelled\n' in output
    assert 'List of runs' not in output
    assert not list((tmp_path / 'lists').iterdir())


@pytest.mark.asyncio
async def test_start_a_workflow(raw, plan, monkeypatch, start, tmp_path):
    write_output(raw / 'a', ISO, ANISO)
    monkeypatch.setattr(running, '_disk_space', lambda result: 3 * 1024**3 // 2)
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', (tmp_path / 'raw/a').as_posix()))
    planned, _ = await plan(file, workflow=True)
    output, failed, lines = await start(planned, verbose=1)
    assert failed == 0
    assert ': 1 completed\n' in output
    assert 'Disk space used: 1.5 GB\n' in output
    assert [line['disk_space_gb'] for line in lines] == ['1.500'] * 2  # of the run, on the line of each sweep
    assert [(line['autoproc_id'], line['nml_file']) for line in lines] == [('001', str(file)), ('002', str(file))]
    assert Path(lines[0]['job_dir']).name == 'xtl_process_wf_run01'


@pytest.mark.asyncio
async def test_start_without_a_list(raw, plan, start, tmp_path, capsys):
    """Nothing runs if the CSV file can't be written."""
    planned, _ = await plan(raw / 'a/xtal_1_00001.cbf.gz')
    (tmp_path / 'file').touch()
    with pytest.raises(typer.Exit) as error:
        await start(planned, csv_dir=tmp_path / 'file')
    assert error.value.exit_code == ExitCode.OUTPUT
    assert capsys.readouterr().err.startswith('Error: Failed to create the run list file: ')
    assert not (tmp_path / 'a').exists()
