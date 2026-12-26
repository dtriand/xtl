from pathlib import Path

import pytest

from xtl.diffraction.images.sweeps import ImageSweep, find_named_sweep, find_sweep
from xtl_core.options.exceptions import OptionsValidationError


def touch(directory: Path, pattern: str, numbers) -> None:
    for number in numbers:
        (directory / pattern.format(number)).touch()


class TestNumberedImages:
    def test_whole_sweep(self, tmp_path):
        touch(tmp_path, 'xtal_1_{:05d}.cbf.gz', range(1, 21))
        sweep = find_sweep(tmp_path / 'xtal_1_00012.cbf.gz')  # any of its images
        assert sweep == ImageSweep(
            directory=tmp_path, template='xtal_1_#####.cbf.gz', first_image=1, last_image=20, missing_images=[]
        )
        assert sweep.missing_ranges == []
        assert (sweep.name, sweep.n_images, sweep.is_hdf5) == ('xtal_1', 20, False)
        assert sweep.first_image_path == tmp_path / 'xtal_1_00001.cbf.gz'
        assert ImageSweep.model_validate_json(sweep.model_dump_json()) == sweep

    def test_similar_names(self, tmp_path):
        touch(tmp_path, 'lyso_1_{:04d}.cbf', range(1, 4))
        touch(tmp_path, 'lyso_10_{:04d}.cbf', range(1, 6))
        touch(tmp_path, 'lyso_1_{:05d}.cbf', range(1, 8))
        touch(tmp_path, 'lyso_1_{:04d}.cbf.gz', range(1, 9))
        touch(tmp_path, 'lyso_1_{:04d}.txt', range(1, 10))
        (tmp_path / 'lyso_1_0001.cbf.tmp').touch()
        for name, last in {
            'lyso_1_0001.cbf': 3,
            'lyso_10_0001.cbf': 5,
            'lyso_1_00001.cbf': 7,
            'lyso_1_0001.cbf.gz': 8,
        }.items():
            assert find_sweep(tmp_path / name).last_image == last

    def test_missing_images(self, tmp_path):
        # Single images and blocks
        touch(tmp_path, 'xtal_{:03d}.img', [5, 6, 8, 9, 13, 15, 16, 20])
        sweep = find_sweep(tmp_path / 'xtal_009.img')
        assert (sweep.first_image, sweep.last_image) == (5, 20)
        assert sweep.missing_images == [(7, 7), (10, 12), (14, 14), (17, 19)]
        assert (sweep.n_missing, sweep.n_images) == (8, 8)
        assert sweep.missing_ranges == ['7', '10-12', '14', '17-19']
        assert ImageSweep.model_validate_json(sweep.model_dump_json()) == sweep

    @pytest.mark.parametrize(
        ('image', 'template', 'name'),
        [
            ('xtal.0001', 'xtal.####', 'xtal'),
            ('xtal0001.mccd', 'xtal####.mccd', 'xtal'),
            ('xtal-0001.img.bz2', 'xtal-####.img.bz2', 'xtal'),
            ('xtal_2_001.mar2300', 'xtal_2_###.mar2300', 'xtal_2'),
            ('0001.cbf', '####.cbf', ''),
            ('0001.mar2300', '####.mar2300', ''),
        ],
    )
    def test_names(self, tmp_path, image, template, name):
        (tmp_path / image).touch()
        sweep = find_sweep(tmp_path / image)
        assert (sweep.template, sweep.name, sweep.first_image) == (template, name, 1)
        assert sweep.first_image_path == tmp_path / image

    def test_errors(self, tmp_path):
        touch(tmp_path, 'xtal_{:04d}.cbf', [1])
        (tmp_path / 'xtal_0001_final.cbf').touch()
        with pytest.raises(FileNotFoundError, match='Image not found'):
            find_sweep(tmp_path / 'xtal_0002.cbf')
        with pytest.raises(ValueError, match='No image number'):
            find_sweep(tmp_path / 'xtal_0001_final.cbf')
        with pytest.raises(ValueError, match='only for HDF5 files'):
            find_sweep(tmp_path / 'xtal_0001.cbf', h5_path='/entry/data')


class TestNamedSweep:
    def test_names(self, tmp_path):
        touch(tmp_path, 'lyso_1_{:04d}.cbf', range(1, 4))
        touch(tmp_path, 'lyso_10_{:04d}.cbf', range(1, 6))
        touch(tmp_path, 'lyso_2_{}.h5', ['master', 'data_000001', 'data_000002'])
        expected = find_sweep(tmp_path / 'lyso_1_0001.cbf')
        for name in ('lyso_1', 'lyso_1.cbf', 'lyso_1_0002.cbf'):
            assert find_named_sweep(tmp_path, name) == expected
        for name in ('lyso_2', 'lyso_2.h5'):
            assert find_named_sweep(tmp_path, name).template == 'lyso_2_master.h5'

    def test_none_or_several(self, tmp_path):
        touch(tmp_path, 'xtal_{:04d}.cbf', [1])
        touch(tmp_path, 'xtal_{:04d}.img', [1])
        touch(tmp_path, 'xtal_{}.h5', ['master'])
        with pytest.raises(FileNotFoundError, match="No images named 'xta'"):
            find_named_sweep(tmp_path, 'xta')
        with pytest.raises(ValueError, match='Several .*: xtal_####.cbf, xtal_####.img, xtal_master.h5'):
            find_named_sweep(tmp_path, 'xtal')
        assert find_named_sweep(tmp_path, 'xtal.img').template == 'xtal_####.img'


class TestHDF5:
    def test_master_file(self, tmp_path):
        for sweep in (1, 10):
            touch(tmp_path, f'lyso_{sweep}_{{}}.h5', ['master', 'data_000001'])
        for image in ('lyso_1_master.h5', 'lyso_1_data_000001.h5'):
            sweep = find_sweep(tmp_path / image)
            assert sweep == ImageSweep(directory=tmp_path, template='lyso_1_master.h5')
            assert (sweep.name, sweep.is_hdf5, sweep.n_images) == ('lyso_1', True, None)
            assert sweep.first_image_path == tmp_path / 'lyso_1_master.h5'

    def test_errors(self, tmp_path):
        touch(tmp_path, '{}.h5', ['xtal', 'lyso_data_000001'])
        with pytest.raises(ValueError, match='Not the name of an HDF5 master or data file'):
            find_sweep(tmp_path / 'xtal.h5')
        with pytest.raises(FileNotFoundError, match='lyso_master.h5'):
            find_sweep(tmp_path / 'lyso_data_000001.h5')


class TestHDF5Images:
    """Counting the images in HDF5 files."""

    @pytest.fixture
    def master(self, tmp_path) -> Path:
        """Two data files with 4 and 3 images, linked from a master file."""
        h5py = pytest.importorskip('h5py')
        layout = h5py.VirtualLayout(shape=(7, 2, 2), dtype='u2')
        path = tmp_path / 'xtal_master.h5'
        with h5py.File(path, 'w') as master:
            data = master.create_group('entry/data')
            data['omega'] = [0.0, 0.1]  # not images
            for i, (start, n) in enumerate([(0, 4), (4, 3)], start=1):
                file = f'xtal_data_{i:06d}.h5'
                with h5py.File(tmp_path / file, 'w') as f:
                    f.create_dataset('data', shape=(n, 2, 2), dtype='u2')
                data[f'data_{i:06d}'] = h5py.ExternalLink(file, '/data')
                layout[start : start + n] = h5py.VirtualSource(file, 'data', shape=(n, 2, 2))
            data.create_virtual_dataset('data', layout)
            master.create_dataset('stack', shape=(5, 2, 2), dtype='u2')
        return path

    @pytest.mark.parametrize(
        ('h5_path', 'last'),
        [
            ('/entry/data', 7),
            ('entry/data/', 7),
            ('/entry/data/data', 7),  # a virtual dataset
            ('/entry/data/data_000002', 3),
            ('/stack', 5),
        ],
    )
    def test_count(self, master, h5_path, last):
        for sweep in (find_sweep(master, h5_path), find_named_sweep(master.parent, 'xtal', h5_path)):
            assert (sweep.first_image, sweep.last_image, sweep.n_images, sweep.n_missing) == (1, last, last, 0)
            assert sweep.first_image_path == master

    @pytest.mark.parametrize('h5_path', ['/entry/data', '/entry/data/data', '/entry/data/data_000002'])
    def test_missing_data_file(self, master, h5_path):
        (master.parent / 'xtal_data_000002.h5').unlink()
        with pytest.raises(FileNotFoundError, match='xtal_data_000002.h5'):
            find_sweep(master, h5_path)

    @pytest.mark.parametrize(
        ('h5_path', 'message'),
        [
            ('/entry/images', 'Cannot open /entry/images'),
            ('/entry/data/omega', 'Not a stack of images'),
            ('/entry', 'No images at /entry'),
        ],
    )
    def test_bad_path(self, master, h5_path, message):
        with pytest.raises(ValueError, match=message):
            find_sweep(master, h5_path)


@pytest.mark.parametrize(
    'values',
    [
        {'template': 'x_##.cbf'},
        {'template': 'x_##.cbf', 'first_image': 1},
        {'template': 'x_##.cbf', 'first_image': 3, 'last_image': 1},
    ],
)
def test_bad_sweep(values):
    with pytest.raises(OptionsValidationError):
        ImageSweep(directory=Path('/raw'), **values)
