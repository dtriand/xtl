from pathlib import Path
from typing import get_origin

import pytest

from xtl.diffraction.images.sweeps import ImageSweep, find_named_sweep, find_sweep
from xtl.diffraction.jobs.gphl.autoproc.datasets import (
    LIST_COLUMNS,
    AutoPROCRun,
    DatasetPaths,
    from_images,
    from_nml_files,
    group_rows,
    read_csv,
)
from xtl.diffraction.jobs.gphl.autoproc.jobs import AutoPROCProcessJobConfig, AutoPROCProcessWFJobConfig
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions
from xtl_core.utils.paths import absolute_path

from ..test_autoproc_reference import NML

IMAGE = '/raw/datasets/xtal1/xtal1_m1_00001.cbf.gz'


@pytest.fixture
def csv(tmp_path):
    def csv(text: str, encoding: str = 'utf-8') -> Path:
        file = tmp_path / 'datasets.csv'
        file.write_text(text, encoding=encoding)
        return file

    return csv


@pytest.fixture
def raw(tmp_path):
    """Two sweeps in one directory, and one in another."""
    for name in ('a/xtal_1', 'a/xtal_2', 'b/xtal_1'):
        for number in range(1, 6):
            file = tmp_path / 'raw' / f'{name}_{number:05d}.cbf.gz'
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
    return tmp_path / 'raw'


def sweep(image: str | Path = IMAGE) -> ImageSweep:
    """The sweep of an image that need not exist."""
    image = absolute_path(image)
    template = image.name.replace('00001', '#####')
    return ImageSweep(directory=image.parent, template=template, first_image=1, last_image=5)


def find(run: AutoPROCRun) -> list[ImageSweep]:
    """What the jobs that find the sweeps return."""
    return [
        find_sweep(config.image, config.h5_path)
        if config.image is not None
        else find_named_sweep(config.directory, config.name, config.h5_path)
        for config in run.find_configs()
    ]


def with_defaults(**options) -> AutoPROCOptions:
    return AutoPROCOptions(**{'anomalous': True, 'resolution_cutoff_criterion': 'CC1/2', **options})


def configs(runs: list[AutoPROCRun]) -> list:
    return [run.job_config(run.sweeps(find(run))) for run in runs]


#################
# Output folder #
#################
@pytest.mark.parametrize(
    'paths, expected',
    [
        # Without a raw data directory: the directory of the images, and the sweep
        ({}, 'xtal1/xtal1_m1'),
        ({'output_subdir': 'my/output'}, 'xtal1/xtal1_m1/my/output'),
        # The same tree as for the raw data
        ({'raw_data_dir': '/raw'}, 'datasets/xtal1'),
        ({'raw_data_dir': '/raw/datasets/'}, 'xtal1'),
        ({'raw_data_dir': '/raw', 'output_subdir': 'my/output'}, 'datasets/xtal1/my/output'),
        # As given
        ({'output_dir': 'mine'}, 'mine'),
        ({'output_dir': '/mine', 'raw_data_dir': '/raw', 'output_subdir': './p21'}, 'mine/p21'),
        ({'output_dir': '.'}, '.'),
    ],
)
def test_output_directory(paths, expected):
    paths = DatasetPaths(first_image=IMAGE, processed_data_dir='/processed', **paths)
    assert paths.output_directory(sweep()) == absolute_path(Path('/processed') / expected)


def test_output_directory_with_the_name_of_the_sweep():
    image = '/raw/xtal1/xtal1_00001.cbf.gz'
    paths = DatasetPaths(first_image=image, processed_data_dir='/processed')
    assert paths.output_directory(sweep(image)) == absolute_path('/processed/xtal1')


def test_output_directory_starts_at_the_current_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert DatasetPaths().output_directory(sweep()) == tmp_path / 'xtal1/xtal1_m1'
    assert DatasetPaths(processed_data_dir='out').output_directory(sweep()) == tmp_path / 'out/xtal1/xtal1_m1'


##########
# Images #
##########
@pytest.mark.parametrize(
    'paths',
    [
        {'first_image': IMAGE},
        {'first_image': IMAGE, 'raw_data_dir': '/raw'},
        {'first_image': 'datasets/xtal1/xtal1_m1_00001.cbf.gz', 'raw_data_dir': '/raw'},
        {'first_image': 'xtal1_m1_00001.cbf.gz', 'raw_data_dir': '/raw', 'dataset_dir': '/datasets/xtal1'},
    ],
)
def test_find_images_by_path(paths):
    assert DatasetPaths(**paths).find_images() == {'image': absolute_path(IMAGE)}


def test_find_images_by_name():
    paths = DatasetPaths(raw_data_dir='/raw', dataset_dir='/datasets/xtal1', dataset_name='xtal1_m1.cbf.gz')
    assert paths.find_images() == {'directory': absolute_path('/raw/datasets/xtal1'), 'name': 'xtal1_m1.cbf.gz'}


@pytest.mark.parametrize(
    'paths, message',
    [
        ({}, 'missing: `raw_data_dir`, `dataset_dir`, `dataset_name`'),
        ({'raw_data_dir': '/raw', 'dataset_name': 'xtal1_m1'}, 'missing: `dataset_dir`'),
        ({'first_image': 'xtal1_m1_00001.cbf.gz'}, 'needs a `raw_data_dir`'),
        ({'first_image': IMAGE, 'raw_data_dir': '/other'}, 'must be in a directory within'),
        ({'first_image': IMAGE, 'raw_data_dir': '/ra'}, 'must be in a directory within'),
        ({'first_image': IMAGE, 'raw_data_dir': '/raw/datasets/xtal1'}, 'must be in a directory within'),
        ({'raw_data_dir': '/raw', 'dataset_dir': '../other', 'dataset_name': 'x'}, 'must be in a directory within'),
    ],
)
def test_find_images_errors(paths, message):
    with pytest.raises(ValueError, match=message):
        DatasetPaths(**paths).find_images()


############
# CSV file #
############
def test_csv_of_the_docs(csv, tmp_path):
    """The examples of the page of ``xtl.autoproc``."""
    mtz, macro = tmp_path / 'reference.mtz', tmp_path / 'mine.dat'
    mtz.touch()
    macro.touch()
    datasets = read_csv(
        csv(
            '# first_image,unit_cell,space_group,reference_mtz,macros\n'
            '/path/to/dataset1/dataset1_00001.cbf.gz,78;78;37;90;90;90,P 43 21 2,,\n'
            f'/path/to/dataset2/dataset2_00002.cbf.gz,,,{mtz},\n'
            f'/path/to/dataset3/dataset3_00003.cbf.gz,,,,SlsPXIII;{macro}\n'
        )
    )
    assert [row.source for row in datasets.rows] == ['line 2', 'line 3', 'line 4']
    assert datasets.unknown_columns == []
    first, second, third = [run.options for run in group_rows(datasets.rows, {'space_group': 'P 21'})]
    assert first == with_defaults(unit_cell=[78, 78, 37, 90, 90, 90], space_group='P 43 21 2')
    assert second == with_defaults(reference_mtz=mtz, space_group='P 21')
    assert third == with_defaults(macros=['SlsPXIII', macro.as_posix()], space_group='P 21')


def test_csv_groups(csv):
    file = csv('# group_id,first_image\n1,/a/a_1.cbf\n2,/b/b_1.cbf\n2,/c/c_1.cbf\n,/d/d_1.cbf\n,/e/e_1.cbf\n')
    assert [run.source for run in group_rows(read_csv(file).rows)] == ['line 2', 'line 3, line 4', 'line 5', 'line 6']


def test_csv_extra_params(csv):
    file = csv(f'# first_image,extra_params\n{IMAGE},a=b=c;x=1;\n{IMAGE},\n')
    first, second = [run.options for run in group_rows(read_csv(file).rows, {'extra_params': {'x': '2', 'y': '3'}})]
    assert first.extra_params == {'a': 'b=c', 'x': '1', 'y': '3'}
    assert second.extra_params == {'x': '2', 'y': '3'}


def test_csv_all_options(csv):
    """Every option has a column."""
    values = {
        'unit_cell': '78;78;37;90;90;90',
        'space_group': 'P21',
        'wavelength': '0.98',
        'resolution_low': '80',
        'resolution_high': '1.2',
        'anomalous': 'False',
        'mtz_dataset_name': 'mine',
        'xds_njobs': '8',
        'xds_idxref_refine_params': 'CELL;BEAM',
        'resolution_cutoff_criterion': 'None',
        'label': 'p21',
        'h5_path': '/entry/data',
    }
    (row,) = read_csv(csv(f'# first_image,{",".join(values)}\n{IMAGE},{",".join(values.values())}\n')).rows
    assert (row.label, row.h5_path) == ('p21', '/entry/data')
    (run,) = group_rows([row])
    assert run.options == AutoPROCOptions(
        unit_cell=[78, 78, 37, 90, 90, 90],
        space_group='P21',
        wavelength=0.98,
        resolution_low=80,
        resolution_high=1.2,
        anomalous=False,
        mtz={'dataset_name': 'mine'},
        xds={'njobs': 8, 'idxref_refine_params': ['CELL', 'BEAM']},
        resolution_cutoff_criterion='None',
    )


def test_list_columns_are_complete():
    fields = AutoPROCOptions._fields()
    lists = {name.replace('.', '_') for name, field in fields.items() if get_origin(field.annotation) is list}
    assert lists | {'unit_cell'} == set(LIST_COLUMNS)


def test_csv_lines_that_are_skipped(csv):
    file = csv(f'# first_image,space_group\n\n# {IMAGE},P1\n,\n{IMAGE},P21\n# Written by xtl\n')
    (row,) = read_csv(file).rows
    assert (row.source, row.options) == ('line 5', {'space_group': 'P21'})


def test_csv_from_excel(csv):
    """A byte-order mark, quotes, and empty columns at the end."""
    file = csv(f'#first_image, output_dir,,\r\n{IMAGE},"a, b",,\r\n', encoding='utf-8-sig')
    datasets = read_csv(file)
    assert datasets.rows[0].paths.output_dir == 'a, b'
    assert datasets.unknown_columns == []


def test_csv_unknown_columns(csv):
    assert read_csv(csv(f'# notes,first_image\nhello,{IMAGE}\n')).unknown_columns == ['notes']


def test_csv_defaults(csv):
    file = csv('# first_image,raw_data_dir,output_subdir\na/x_1.cbf,,\na/x_1.cbf,/mine,sub\n')
    first, second = read_csv(file, DatasetPaths(raw_data_dir='/raw', output_subdir='all', processed_data_dir='/p')).rows
    assert (first.paths.raw_data_dir, first.paths.output_subdir) == ('/raw', 'all')
    assert (second.paths.raw_data_dir, second.paths.output_subdir) == ('/mine', 'sub')
    assert first.paths.processed_data_dir == second.paths.processed_data_dir == '/p'


@pytest.mark.parametrize(
    'text, message',
    [
        ('', 'must have the names of the columns'),
        (f'first_image\n{IMAGE}\n', 'must have the names of the columns'),
        ('# first_image\n', 'has no datasets'),
        (f'# first_image,beamline\n{IMAGE},SlsPXIII\n', 'is now `macros`'),
        (f'# first_image,label,label\n{IMAGE},a,b\n', 'more than once: `label`'),
        (f'# first_image,label\n{IMAGE}\n\n{IMAGE},a,b\n', 'is not valid: .* columns 2: line 2 has 1, line 4 has 3'),
        (f'# first_image,label\n{IMAGE},"a\n{IMAGE},b\n', 'line 2: a value goes on in the next line'),
    ],
)
def test_csv_errors(csv, text, message):
    with pytest.raises(ValueError, match=message):
        read_csv(csv(text))


def test_csv_reports_all_lines(csv):
    file = csv(
        '# first_image,label,xds_njobs,extra_params\n'
        '# A comment\n'
        f'{IMAGE},,,\n'
        f'{IMAGE},not valid,,\n'
        f'{IMAGE},,many,\n'
        f'{IMAGE},,,wave\n'
        'x_1.cbf,,,\n'
    )
    with pytest.raises(ValueError) as error:
        read_csv(file)
    title, *problems = str(error.value).splitlines()
    assert title == f'{file} is not valid:'
    expected = {
        'line 4': '`label`: can only have letters',
        'line 5': '`xds_njobs`: Input should be a valid integer',
        'line 6': '`extra_params`: Expected `parameter=value`',
        'line 7': 'needs a `raw_data_dir`',
    }
    assert len(problems) == len(expected)
    for problem, (line, message) in zip(problems, expected.items()):
        assert problem.startswith(f'  {line}: ') and message in problem


###########
# Options #
###########
@pytest.mark.parametrize(
    'common, column, expected',
    [
        ({}, {'resolution_high': '1.2'}, (999, 1.2)),
        ({}, {'resolution_low': '80'}, (80, 0.1)),
        ({'resolution_low': 80}, {'resolution_high': '1.2'}, (80, 1.2)),
        ({'resolution_high': 1.5, 'space_group': None}, {}, (999, 1.5)),
        ({}, {}, (None, None)),
    ],
)
def test_resolution_limits(common, column, expected):
    (row,) = from_images([IMAGE])
    (run,) = group_rows([row.model_copy(update={'options': column})], common)
    assert (run.options.resolution_low, run.options.resolution_high) == expected


@pytest.mark.parametrize(
    'common, column, args',
    [
        ({}, {}, ['HighResCutOnCChalf']),
        # Only a high limit turns the default off
        ({'resolution_low': 80}, {}, ['HighResCutOnCChalf']),
        ({'resolution_high': 1.2}, {}, ['NoHighResCut']),
        ({}, {'resolution_high': '1.2'}, ['NoHighResCut']),
        ({}, {'extra_params': {'init_reso': '80 1.2'}}, ['NoHighResCut']),
        # As given
        ({'resolution_cutoff_criterion': 'CC1/2', 'resolution_high': 1.2}, {}, ['HighResCutOnCChalf']),
        ({'resolution_cutoff_criterion': 'CC1/2'}, {'resolution_cutoff_criterion': 'None'}, ['NoHighResCut']),
        ({'macros': ['NoHighResCut']}, {}, ['NoHighResCut']),
        ({'macros': ['SlsPXIII']}, {}, ['SlsPXIII', 'HighResCutOnCChalf']),
    ],
)
def test_cutoff(common, column, args):
    (row,) = from_images([IMAGE])
    (run,) = group_rows([row.model_copy(update={'options': column})], common)
    assert run.options.args()[1::2] == args


def test_anomalous():
    first, second = from_images([IMAGE, IMAGE])
    second = second.model_copy(update={'options': {'anomalous': 'True'}})
    assert [run.options.anomalous for run in group_rows([first, second])] == [True, True]
    assert [run.options.anomalous for run in group_rows([first, second], {'anomalous': False})] == [False, True]


def test_paths_of_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ('ref.mtz', 'free.mtz', 'mine.dat', 'sub'):
        (tmp_path / name).touch()
    macros = ['SlsPXIII', 'mine.dat', './sub', '$autoPROC_home/other.dat']
    options = {'reference_mtz': 'ref.mtz', 'rfree_mtz': Path('free.mtz'), 'macros': macros}
    (run,) = group_rows(from_images([IMAGE]), options)
    assert run.options.reference_mtz == tmp_path / 'ref.mtz'
    assert run.options.rfree_mtz == tmp_path / 'free.mtz'
    assert run.options.macros == [
        'SlsPXIII',
        (tmp_path / 'mine.dat').as_posix(),
        (tmp_path / 'sub').as_posix(),
        '$autoPROC_home/other.dat',
    ]


def test_missing_files(csv):
    rows = read_csv(csv(f'# first_image,reference_mtz\n{IMAGE},\n{IMAGE},no.mtz\n')).rows
    with pytest.raises(ValueError, match='line 3: Reference MTZ file not found: .*no.mtz'):
        group_rows(rows)
    # Those for all runs are reported once
    with pytest.raises(ValueError) as error:
        group_rows(rows, {'rfree_mtz': 'free.mtz', 'macros': ['mine.dat']})
    message = str(error.value)
    assert message.startswith('The options are not valid: MTZ file with R-free flags not found: ')
    assert 'Macro file not found: ' in message and '\n' not in message


def test_group_fills_empty_cells(csv):
    file = csv('# group_id,first_image,space_group,extra_params,label\n1,/a/a_1.cbf,P21,x=1,\n1,/b/b_1.cbf,,y=2,mine\n')
    (run,) = group_rows(read_csv(file).rows)
    assert run.options == with_defaults(space_group='P21', extra_params={'x': '1', 'y': '2'})
    assert run.label == 'mine'


def test_group_conflicts(csv):
    file = csv(
        '# group_id,first_image,space_group,unit_cell,extra_params,label\n'
        'a,/a/a_1.cbf,P21,,x=1,one\n'
        'a,/b/b_1.cbf,P1,,x=2,two\n'
        'b,/c/c_1.cbf,P1,78;78;37;90;90;90,,\n'
        'b,/d/d_1.cbf,,78;78;38;90;90;90,,\n'
    )
    with pytest.raises(ValueError) as error:
        group_rows(read_csv(file).rows)
    assert str(error.value).splitlines()[1:] == [
        '  line 2, line 3: the group has different values of `space_group`: P21 (line 2), P1 (line 3)',
        '  line 2, line 3: the group has different values of `extra_params.x`: 1 (line 2), 2 (line 3)',
        '  line 2, line 3: the group has different values of `label`: one (line 2), two (line 3)',
        '  line 4, line 5: the group has different values of `unit_cell`: 78;78;37;90;90;90 (line 4), '
        '78;78;38;90;90;90 (line 5)',
    ]


def test_options_that_clash_with_the_common_ones(csv):
    file = csv(f'# first_image,extra_params\n{IMAGE},\n{IMAGE},wave=0.9\n')
    with pytest.raises(ValueError, match='line 3: .*wavelength.* is given twice'):
        group_rows(read_csv(file).rows, {'wavelength': 1.0})


def test_merge(csv):
    rows = from_images(['/a/a_1.cbf', '/b/b_1.cbf'])
    assert len(group_rows(rows)) == 2
    assert len(group_rows(rows, merge=True)) == 1
    with pytest.raises(ValueError, match='have a `group_id` already'):
        group_rows(read_csv(csv(f'# group_id,first_image\n1,{IMAGE}\n')).rows, merge=True)


########
# Runs #
########
def test_images_relative_to_the_current_directory(raw, monkeypatch):
    monkeypatch.chdir(raw / 'a')
    (row,) = from_images(['xtal_1_00003.cbf.gz'])
    assert row.paths.find_images() == {'image': raw / 'a/xtal_1_00003.cbf.gz'}
    (row,) = from_images(['a/xtal_1_00003.cbf.gz'], DatasetPaths(raw_data_dir='..'))
    assert row.paths.find_images() == {'image': raw / 'a/xtal_1_00003.cbf.gz'}


def test_images_report_all_problems():
    with pytest.raises(ValueError) as error:
        from_images(['/x/x_1.cbf', '/raw/a/a_1.cbf', '/y/y_1.cbf'], DatasetPaths(raw_data_dir='/raw'))
    _, first, second = str(error.value).splitlines()
    assert first.startswith('  /x/x_1.cbf: ') and second.startswith('  /y/y_1.cbf: ')


def test_run_of_each_image(raw, tmp_path):
    rows = from_images(
        [raw / 'a/xtal_1_00001.cbf.gz', raw / 'b/xtal_1_00001.cbf.gz'], DatasetPaths(processed_data_dir=str(tmp_path))
    )
    first, second = configs(group_rows(rows, {'space_group': 'P21'}))
    assert isinstance(first, AutoPROCProcessJobConfig)
    assert first.sweeps == [find_sweep(raw / 'a/xtal_1_00001.cbf.gz')]
    assert first.options == with_defaults(space_group='P21')
    # The sweeps have the same name, but don't share a directory
    assert first.job_directory.to_dict() == {'parent': tmp_path / 'a/xtal_1', 'job': 'autoproc', 'label': None}
    assert second.job_directory.parent == tmp_path / 'b/xtal_1'
    assert not (tmp_path / 'a').exists()


def test_images_of_the_same_sweep_count_once(raw):
    images = [raw / f'a/xtal_{name}.cbf.gz' for name in ('2_00001', '1_00002', '2_00005')]
    (config,) = configs(group_rows(from_images(images), merge=True))
    assert [sweep.name for sweep in config.sweeps] == ['xtal_2', 'xtal_1']


def test_group_goes_to_the_directory_of_its_first_dataset(raw, tmp_path, csv):
    file = csv(
        '# group_id,raw_data_dir,dataset_dir,dataset_name,output_dir,label\n'
        f'1,{raw},b,xtal_1,,both\n'
        f'1,{raw},a,xtal_1.cbf.gz,other,\n'
    )
    (config,) = configs(group_rows(read_csv(file, DatasetPaths(processed_data_dir=str(tmp_path / 'out'))).rows))
    assert [sweep.directory for sweep in config.sweeps] == [raw / 'b', raw / 'a']
    assert (config.job_directory.parent, config.job_directory.label) == (tmp_path / 'out/b', 'both')


#############
# Workflows #
#############
@pytest.fixture
def workflow(raw):
    """A namelist file, whose sweeps have the images 1-5 of the directory ``a``."""
    file = raw / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', (raw / 'a').as_posix()))
    return file


def test_workflow(workflow, raw, tmp_path):
    (run,) = group_rows(from_nml_files([workflow], DatasetPaths(processed_data_dir=str(tmp_path))))
    found = find(run)
    assert run.missing_images(found) == []
    config = run.job_config(run.sweeps(found))
    assert isinstance(config, AutoPROCProcessWFJobConfig)
    assert config.nml_file == workflow
    assert [sweep.name for sweep in config.sweeps] == ['xtal_1', 'xtal_2']
    assert config.job_directory.to_dict() == {'parent': tmp_path / 'a/xtal_1', 'job': 'autoproc_wf', 'label': None}


def test_workflow_with_a_raw_data_directory(workflow, raw, tmp_path):
    paths = DatasetPaths(raw_data_dir=str(raw), processed_data_dir=str(tmp_path / 'out'))
    (config,) = configs(group_rows(from_nml_files([workflow], paths)))
    assert config.job_directory.parent == tmp_path / 'out/a'


def test_workflow_with_missing_images(workflow, raw):
    (raw / 'a/xtal_2_00005.cbf.gz').unlink()
    (run,) = group_rows(from_nml_files([workflow]))
    (message,) = run.missing_images(find(run))
    assert 'xtal_2_#####.cbf.gz' in message and message.endswith('has the images 1-5, but there are only 1-4')
    # autoPROC reads the images from the namelist file, so this is what it gets
    assert run.sweeps(find(run))[1].last_image == 5


def test_workflow_csv(workflow, csv):
    file = csv(f'# nml_file,space_group,first_image,label\n{workflow},P21,ignored,mine\n')
    datasets = read_csv(file, workflow=True)
    assert datasets.unknown_columns == ['first_image']
    (config,) = configs(group_rows(datasets.rows))
    assert config.options == with_defaults(space_group='P21')
    assert config.job_directory.label == 'mine'


def test_workflow_csv_errors(csv):
    with pytest.raises(ValueError, match='has no column `nml_file`'):
        read_csv(csv(f'# first_image\n{IMAGE}\n'), workflow=True)
    with pytest.raises(ValueError, match='line 2: `nml_file` is empty'):
        read_csv(csv('# nml_file,space_group\n,P21\n'), workflow=True)
    # The other way round, the column is not known
    with pytest.raises(ValueError, match='Without `first_image`'):
        read_csv(csv('# nml_file\nstratcal_gen.nml\n'))
