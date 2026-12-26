import pytest

from xtl.diffraction.images.sweeps import find_sweep
from xtl.diffraction.jobs.sweeps import FindImageSweepJob, FindImageSweepJobConfig
from xtl.jobs import AsyncPool, MultiprocessPool
from xtl_core.options.exceptions import OptionsValidationError


@pytest.fixture
def raw(tmp_path):
    for sweep, numbers in {1: (1, 2, 3), 2: (1, 3, 4, 7)}.items():
        for number in numbers:
            (tmp_path / f'xtal_{sweep}_{number:04d}.cbf').touch()
    return tmp_path


@pytest.mark.asyncio
@pytest.mark.parametrize('pool_cls', [AsyncPool, MultiprocessPool])
async def test_pool(raw, pool_cls):
    configs = [
        FindImageSweepJobConfig(image=raw / 'xtal_1_0002.cbf'),
        FindImageSweepJobConfig(directory=raw, name='xtal_2'),
        FindImageSweepJobConfig(image=raw / 'xtal_3_0001.cbf'),
    ]
    async with pool_cls() as pool:
        pool.submit(FindImageSweepJob, configs=configs)
        first, second, third = await pool.launch()
    assert first.data == find_sweep(raw / 'xtal_1_0001.cbf')
    assert second.data.missing_images == [(2, 2), (5, 6)]
    assert not third.success and isinstance(third.error, FileNotFoundError)


@pytest.mark.asyncio
async def test_warns_about_missing_images(raw, caplog):
    job = FindImageSweepJob(FindImageSweepJobConfig(directory=raw, name='xtal_2'))
    job.logger.addHandler(caplog.handler)
    assert (await job.run()).success
    assert 'Missing 3 of the images 1-7' in caplog.text
    assert 'xtal_2_####.cbf: 2, 5-6\n' in caplog.text


@pytest.mark.asyncio
async def test_warning_is_cut_short(tmp_path, caplog):
    for number in range(1, 26, 2):  # 12 gaps
        (tmp_path / f'xtal_{number:04d}.cbf').touch()
    job = FindImageSweepJob(FindImageSweepJobConfig(image=tmp_path / 'xtal_0001.cbf'))
    job.logger.addHandler(caplog.handler)
    assert len((await job.run()).data.missing_ranges) == 12
    assert ': 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 and 2 more\n' in caplog.text


@pytest.mark.parametrize('names', [(), ('directory',), ('name',), ('image', 'name'), ('image', 'directory', 'name')])
def test_input(tmp_path, names):
    values = {'image': tmp_path / 'x_1.cbf', 'directory': tmp_path, 'name': 'x'}
    with pytest.raises(OptionsValidationError, match='give either `image`'):
        FindImageSweepJobConfig(**{name: values[name] for name in names})


def test_serialization(raw):
    job = FindImageSweepJob(FindImageSweepJobConfig(image=raw / 'xtal_1_0001.cbf', h5_path='/entry/data'))
    assert FindImageSweepJob.deserialize(job.serialize()).config == job.config
