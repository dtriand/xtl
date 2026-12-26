import asyncio
from pathlib import Path

from pydantic import model_validator

from xtl.diffraction.images.sweeps import ImageSweep, find_named_sweep, find_sweep
from xtl.jobs import Job, JobConfig
from xtl_core.options import Option
from xtl_core.system.compatibility.py310 import Self


class FindImageSweepJobConfig(JobConfig):
    """What to find a sweep from: one of its images, or its directory and name."""

    image: Path | None = Option(default=None, desc='Path to any image of the sweep')
    directory: Path | None = Option(default=None, desc='Directory of the images, if they are given by name')
    name: str | None = Option(default=None, desc='Name of the images without their number')
    h5_path: str | None = Option(
        default=None, desc='Path of the images within the HDF5 master file, to count them and check their files'
    )

    @model_validator(mode='after')
    def _check_input(self) -> Self:
        by_name = (self.directory is not None, self.name is not None)
        if by_name != ((False, False) if self.image is not None else (True, True)):
            raise ValueError('give either `image`, or both `directory` and `name`')
        return self


class FindImageSweepJob(Job[FindImageSweepJobConfig]):
    """
    Find the images of a sweep with :func:`~xtl.diffraction.images.sweeps.find_sweep`, or with
    :func:`~xtl.diffraction.images.sweeps.find_named_sweep` if they are given by name. The job
    fails if there are none, and warns if some are missing in between.
    """

    async def _execute(self) -> ImageSweep:
        config = self.config
        if config is None:
            raise ValueError(f'{type(self).__name__} requires a config object')

        # In a thread, since a directory can have many files, on a slow disk
        if config.image is not None:
            sweep = await asyncio.to_thread(find_sweep, config.image, config.h5_path)
        else:
            sweep = await asyncio.to_thread(find_named_sweep, config.directory, config.name, config.h5_path)
        if ranges := sweep.missing_ranges:
            more = f' and {len(ranges) - 10} more' if len(ranges) > 10 else ''
            self.logger.warning(
                'Missing %d of the images %d-%d of %s: %s',
                sweep.n_missing,
                sweep.first_image,
                sweep.last_image,
                sweep.directory / sweep.template,
                ', '.join(ranges[:10]) + more,
            )
        return sweep
