"""``xtl_autoPROC.json`` has the same contents as before, see ``test_autoproc_results_reference``."""

import json

import pytest
from typer.testing import CliRunner

from xtl.cli.autoproc.v1.summarize import app as summarize
from xtl.diffraction.jobs.gphl.autoproc.legacy import LEGACY_NAME, to_legacy_json
from xtl.diffraction.jobs.gphl.autoproc.logs import AutoPROCLogs

from ..test_autoproc_results_reference import (
    AXES,
    CORRECT_DATA,
    CORRECT_LP,
    IMGINFO_DATA,
    LIMITS,
    REFLECTIONS_DATA,
    Run,
)


def legacy(run: Run) -> dict:
    logs = AutoPROCLogs.from_directory(run.autoproc, run.ids)
    return json.loads(to_legacy_json(logs, run.expected_datasets()))


def layout(data):
    """The keys and lengths of lists, without the values."""
    if isinstance(data, dict):
        return {key: layout(value) for key, value in data.items()}
    return [layout(value) for value in data] if isinstance(data, list) else None


def test_one_sweep(tmp_path):
    run = Run(tmp_path, ['test'])
    assert legacy(run) == {
        'success': True,
        'all_logs_processed': True,
        'datasets': run.expected_datasets(),
        'autoproc.imginfo': run.expected_file('imginfo.xml') | IMGINFO_DATA,
        'autoproc.truncate': run.expected_file('truncate-unique.xml') | REFLECTIONS_DATA,
        'autoproc.staraniso': run.expected_file('staraniso_alldata-unique.xml')
        | REFLECTIONS_DATA
        | {'resolution_ellipsoid_axes': AXES, 'resolution_limits': LIMITS},
        'xds.correct': run.expected_file('CORRECT.LP') | CORRECT_DATA,
    }


def test_two_sweeps(tmp_path):
    ids = ['tests01', 'tests02']
    run = Run(tmp_path, ids)
    data = legacy(run)
    assert data['datasets'] == run.expected_datasets()
    assert data['autoproc.imginfo'] == {id_: run.expected_file(f'{id_}/imginfo.xml') | IMGINFO_DATA for id_ in ids}
    assert data['xds.correct'] == {id_: run.expected_file(f'{id_}/CORRECT.LP') | CORRECT_DATA for id_ in ids}


def test_datasets(tmp_path):
    run = Run(tmp_path, ['test'])
    logs = AutoPROCLogs.from_directory(run.autoproc, run.ids)
    data = json.loads(to_legacy_json(logs, [{'first_image': run.images[0]}]))
    assert data['datasets'] == [{'first_image': run.images[0].as_uri()}]
    with pytest.raises(ValueError, match='Expected 1 datasets'):
        to_legacy_json(logs, [])


def test_partial_and_unreadable_files(tmp_path):
    run = Run(tmp_path, ['test'])
    (run.autoproc / 'truncate-unique.xml').write_text('<AutoProcContainer>')
    (run.autoproc / 'CORRECT.LP').write_text(CORRECT_LP.replace('30.50', '*****'))
    data = legacy(run)
    assert data['success'] and not data['all_logs_processed']
    assert data['autoproc.truncate']['_file_exists'] and not data['autoproc.truncate']['_is_parsed']
    assert data['xds.correct']['_is_parsed'] and not data['xds.correct']['_is_processed']


@pytest.mark.parametrize('ids', [['test'], ['tests01', 'tests02']])
def test_missing_files(tmp_path, ids):
    run = Run(tmp_path, ids)
    complete = legacy(run)
    for name in ('truncate-unique.xml', 'staraniso_alldata-unique.xml', 'imginfo.xml', 'CORRECT.LP'):
        for file in run.autoproc.rglob(name):
            file.unlink()
    blank = legacy(run)
    assert layout(blank) == layout(complete)
    assert blank['success'] and not blank['all_logs_processed']
    assert blank['autoproc.truncate']['_file'] == complete['autoproc.truncate']['_file']
    assert not blank['autoproc.truncate']['_file_exists']

    # Both can be summarized
    for i, data in enumerate((complete, blank)):
        job = tmp_path / f'job{i}'
        job.mkdir()
        (job / LEGACY_NAME).write_text(json.dumps(data))
    csv = tmp_path / 'datasets.csv'
    csv.write_text(
        '# raw_data_dir,dataset_dir,dataset_name,job_dir,sweep_id,autoproc_id\n'
        + ''.join(f'{tmp_path},xtal,xtal_1,{tmp_path / f"job{i}"},1,test\n' for i in (0, 1))
    )
    result = CliRunner().invoke(summarize, [str(csv), '-o', str(tmp_path), '--debug'])
    assert result.exit_code == 0, result.output
    assert 'Found 2 JSON files' in result.output
    assert (tmp_path / 'xtl_autoPROC_summary.xlsx').exists()
