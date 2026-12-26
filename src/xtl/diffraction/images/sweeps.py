"""
The images of a sweep, found from one of them or from their name.
"""

import os
from pathlib import Path
import re

from pydantic import model_validator

from xtl.shared.dependencies import requires_extra
from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import Self

_IMAGE = re.compile(r'(?P<prefix>|.*?\D)(?P<number>\d+)(?P<ext>(?:\.[A-Za-z]\w*)?(?:\.(?:gz|bz2|xz))?)')
"""
The number of an image is at the end of its name, before the extension. The shortest prefix is
taken, since an extension can end in digits too (``.mar2300``, ``.bz2``).
"""

_HDF5 = re.compile(r'(?P<name>.+)_(?P<kind>master|data_\d+)(?P<ext>\.(?:h5|hdf5))')

_HDF5_SUFFIXES = ('.h5', '.hdf5')


class ImageSweep(Options):
    """
    The images of a sweep: numbered files, or an HDF5 master file. This is plain data: nothing
    checks that the files (still) exist, since they may be on another machine.
    """

    directory: Path = Option(desc='Directory of the images')
    template: str = Option(
        desc='Name of the images, with a `#` for each digit of their number, or of the HDF5 master file'
    )
    first_image: int | None = Option(default=None, ge=0, desc='Number of the first image, if known')
    last_image: int | None = Option(default=None, ge=0, desc='Number of the last image, if known')
    missing_images: list[tuple[int, int]] | None = Option(
        default=None,
        desc='Images missing between the first and the last, if checked: the first and last number of each gap',
    )

    @model_validator(mode='after')
    def _check_range(self) -> Self:
        if (self.first_image is None) != (self.last_image is None):
            raise ValueError('`first_image` and `last_image` must be given together')
        if self.first_image is None and not self.is_hdf5:
            raise ValueError('`first_image` and `last_image` are required, unless the images are in an HDF5 file')
        if self.first_image is not None and self.first_image > self.last_image:
            raise ValueError(f'the first image ({self.first_image}) comes after the last ({self.last_image})')
        return self

    @property
    def is_hdf5(self) -> bool:
        """Whether the images are in HDF5 files."""
        return self.template.endswith(_HDF5_SUFFIXES)

    @property
    def name(self) -> str:
        """The name of the sweep: that of its images, without their number and extension."""
        if match := _HDF5.fullmatch(self.template):
            return match['name']
        return re.sub(r'[_.-]?#+[^#]*$', '', self.template)

    @property
    def n_missing(self) -> int | None:
        """The number of missing images, if checked."""
        if self.missing_images is None:
            return None
        return sum(last - first + 1 for first, last in self.missing_images)

    @property
    def n_images(self) -> int | None:
        """The number of images, without the missing ones, if known."""
        if self.first_image is None:
            return None
        return self.last_image - self.first_image + 1 - (self.n_missing or 0)

    @property
    def missing_ranges(self) -> list[str]:
        """The missing images as text, one item for each gap, *e.g.* ``['7', '12-15']``."""
        return [str(first) if first == last else f'{first}-{last}' for first, last in self.missing_images or []]

    @property
    def first_image_path(self) -> Path:
        """The path to the first image, or to the HDF5 master file."""
        return self.directory / re.sub(r'#+', lambda m: str(self.first_image).zfill(len(m[0])), self.template)


def find_sweep(image: str | Path, h5_path: str | None = None) -> ImageSweep:
    """
    Find the whole sweep that an image belongs to: the files in its directory with the same
    name, number of digits and extension.

    :param image: The path to any image of the sweep. For HDF5 files, the master file
        (``<name>_master.h5``) or any of the data files (``<name>_data_000001.h5``).
    :param h5_path: Where the images are within the HDF5 master file, *e.g.* ``/entry/data``:
        a stack of images, or a group of stacks named ``data_<number>``. The images are then
        counted from 1, and it is checked that the files with the data exist. Without it, the
        first and last image of HDF5 files are not known. Needs ``xtl[all]``.
    :raises FileNotFoundError: If the image, or a file with its data, doesn't exist.
    :raises ValueError: If the name of the image has no number, or there are no images at
        ``h5_path``.
    """
    image = Path(os.path.abspath(image))  # NB: `resolve()` would replace symbolic links
    if not image.exists():
        raise FileNotFoundError(f'Image not found: {image}')

    if image.name.endswith(_HDF5_SUFFIXES):
        match = _HDF5.fullmatch(image.name)
        if not match:
            raise ValueError(f'Not the name of an HDF5 master or data file (<name>_master.h5): {image}')
        return _hdf5_sweep(image.with_name(f'{match["name"]}_master{match["ext"]}'), h5_path)

    match = _IMAGE.fullmatch(image.name)
    if not match:
        raise ValueError(f'No image number at the end of the name: {image}')
    key = (match['prefix'], len(match['number']), match['ext'])
    return _numbered_sweep(image.parent, key, _numbered_images(image.parent)[key], h5_path)


def find_named_sweep(directory: str | Path, name: str, h5_path: str | None = None) -> ImageSweep:
    """
    Find a sweep from the name of its images.

    :param directory: The directory of the images.
    :param name: The name of the images without their number, with or without the extension:
        ``xtal_1`` or ``xtal_1.cbf.gz`` for ``xtal_1_00001.cbf.gz``. The full name of an
        image works too.
    :param h5_path: See :func:`find_sweep`.
    :raises FileNotFoundError: If there are no such images.
    :raises ValueError: If several sweeps have this name.
    """
    directory = Path(os.path.abspath(directory))
    if (directory / name).is_file():
        return find_sweep(directory / name, h5_path)

    numbered = {
        key: numbers
        for key, numbers in _numbered_images(directory).items()
        if name in (key[0].rstrip('_.-'), key[0].rstrip('_.-') + key[2])
    }
    masters = [
        file
        for file in sorted(os.listdir(directory))
        if (match := _HDF5.fullmatch(file))
        and match['kind'] == 'master'
        and name in (match['name'], match['name'] + match['ext'])
    ]
    if not numbered and not masters:
        raise FileNotFoundError(f'No images named {name!r} in {directory}')
    if len(numbered) + len(masters) > 1:
        templates = sorted([_template(key) for key in numbered] + masters)
        raise ValueError(f'Several sweeps are named {name!r} in {directory}: {", ".join(templates)}')
    if masters:
        return _hdf5_sweep(directory / masters[0], h5_path)
    ((key, numbers),) = numbered.items()
    return _numbered_sweep(directory, key, numbers, h5_path)


_Key = tuple[str, int, str]
"""What the images of a sweep share: the name before the number, its digits and the extension."""


def _numbered_images(directory: Path) -> dict[_Key, list[int]]:
    """The numbers of all images in a directory, by sweep. HDF5 files are left out."""
    sweeps: dict[_Key, list[int]] = {}
    for file in os.listdir(directory):
        if (match := _IMAGE.fullmatch(file)) and match['ext'] not in _HDF5_SUFFIXES:
            sweeps.setdefault((match['prefix'], len(match['number']), match['ext']), []).append(int(match['number']))
    return sweeps


def _template(key: _Key) -> str:
    prefix, digits, ext = key
    return f'{prefix}{"#" * digits}{ext}'


def _numbered_sweep(directory: Path, key: _Key, numbers: list[int], h5_path: str | None) -> ImageSweep:
    if h5_path is not None:
        raise ValueError(f'`h5_path` is only for HDF5 files, not for {directory / _template(key)}')
    numbers = sorted(numbers)
    return ImageSweep(
        directory=directory,
        template=_template(key),
        first_image=numbers[0],
        last_image=numbers[-1],
        missing_images=[(a + 1, b - 1) for a, b in zip(numbers, numbers[1:]) if b - a > 1],
    )


def _hdf5_sweep(master: Path, h5_path: str | None) -> ImageSweep:
    if not master.exists():
        raise FileNotFoundError(f'HDF5 master file not found: {master}')
    if h5_path is None:
        return ImageSweep(directory=master.parent, template=master.name)
    return ImageSweep(
        directory=master.parent,
        template=master.name,
        first_image=1,
        last_image=_count_hdf5_images(master, h5_path),
        missing_images=[],
    )


def _count_hdf5_images(master: Path, h5_path: str) -> int:
    """The number of images at a path of an HDF5 file, whose data may be in other files."""
    with requires_extra('all'):
        import h5py

    def check_exists(file: str) -> None:
        # Relative to the master file; `.` is the master file itself
        if file != '.' and not (master.parent / file).exists():
            raise FileNotFoundError(f'File with images of {master} not found: {master.parent / file}')

    def open_item(path: str) -> 'h5py.Dataset | h5py.Group':
        link = f.get(path, getlink=True) if path.strip('/') else None
        if isinstance(link, h5py.ExternalLink):
            check_exists(link.filename)
        try:
            return f[path]
        except KeyError as e:
            raise ValueError(f'Cannot open {path} in {master}: {e.args[0]}') from e

    with h5py.File(master, 'r') as f:
        item = open_item(h5_path)
        if isinstance(item, h5py.Group):
            names = [name for name in item if re.fullmatch(r'data_\d+', name)]
            stacks = {f'{h5_path.rstrip("/")}/{name}' for name in names}
        else:
            stacks = {h5_path}

        n_images = 0
        for path in sorted(stacks):
            stack = open_item(path)
            if not isinstance(stack, h5py.Dataset) or stack.ndim != 3:
                raise ValueError(f'Not a stack of images: {path} in {master}')
            if stack.is_virtual:
                for source in stack.virtual_sources():
                    check_exists(source.file_name)
            n_images += stack.shape[0]
    if not n_images:
        raise ValueError(f'No images at {h5_path} in {master}')
    return n_images
