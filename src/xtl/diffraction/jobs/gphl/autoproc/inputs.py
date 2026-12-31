"""
What autoPROC is given to run: the sweeps, the options, and how each of its programs takes them.
"""

from abc import ABC, abstractmethod
from pathlib import Path
import random
import re
from typing import ClassVar

from pydantic import ConfigDict, field_validator

from xtl.diffraction.images.sweeps import ImageSweep
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions
from xtl.jobs.batchfiles import get_docstring
from xtl_core.options import Option, Options
from xtl_core.utils.paths import absolute_path


class AutoPROCInputBase(Options, ABC):
    """
    What the programs of autoPROC have in common. This is plain data: nothing reads or checks
    the files, since they may be on another machine.
    """

    # An option of the other program would do nothing
    model_config = ConfigDict(extra='forbid')

    program: ClassVar[str]
    """The program of autoPROC that is run."""

    sweeps: list[ImageSweep] = Option(min_length=1, desc='The sweeps to process together')
    options: AutoPROCOptions = Option(default_factory=AutoPROCOptions, desc='Options of autoPROC')

    @field_validator('sweeps')
    @classmethod
    def _make_absolute(cls, sweeps: list[ImageSweep]) -> list[ImageSweep]:
        return [
            sweep.model_copy(update={'directory': absolute_path(sweep.directory, keep_posix=True)}) for sweep in sweeps
        ]

    @property
    @abstractmethod
    def sweep_ids(self) -> list[str]:
        """The IDs of the sweeps in autoPROC, which name its files, in the same order."""

    @abstractmethod
    def command_args(self, macro: Path, output: Path) -> list[str | Path]:
        """
        The arguments of the program on the command line.

        :param macro: The macro file, with the contents of :meth:`to_macro`.
        :param output: The directory that the program creates for its output.
        """

    def macro_args(self) -> list[str]:
        """The arguments of the program that are given in the macro file, before those of the options."""
        return []

    def to_macro(self) -> str:
        """The contents of the macro file. Comments tell when it was made, and which images the sweeps have."""
        lines = [f'# autoPROC macro file for {self.program}', f'# {get_docstring()}', '', '### Sweeps']
        for id_, sweep in zip(self.sweep_ids, self.sweeps):
            line = f'# {id_}: {(sweep.directory / sweep.template).as_posix()}'
            if sweep.first_image is not None:
                line += f', images {sweep.first_image}-{sweep.last_image}'
            if sweep.n_missing:
                line += f' ({sweep.n_missing} missing)'
            lines.append(line)
        return '\n'.join([*lines, '', self.options.to_macro(self.macro_args())])


class AutoPROCInput(AutoPROCInputBase):
    """The input of ``process``, which gets the sweeps as arguments."""

    program: ClassVar[str] = 'process'

    idn: str = Option(
        default_factory=lambda: f'xtl{random.randint(0, 9999):04d}',
        desc='ID of the data in autoPROC. Several sweeps get a number each, e.g. `<idn>s01`',
    )

    @field_validator('idn')
    @classmethod
    def _check_idn(cls, idn: str) -> str:
        # It is a part of file names, and of a list with commas
        if not re.fullmatch(r'[A-Za-z0-9_-]+', idn):
            raise ValueError(f'The ID can only have letters, digits, `_` and `-`: {idn!r}')
        return idn

    @field_validator('sweeps')
    @classmethod
    def _check_paths(cls, sweeps: list[ImageSweep]) -> list[ImageSweep]:
        for sweep in sweeps:
            path = (sweep.directory / sweep.template).as_posix()
            # The macro file has no way to escape these, and `-Id` takes a list with commas
            if match := re.search('[\'"$\n]' if sweep.is_hdf5 else '[\'"$\n,]', path):
                raise ValueError(f'autoPROC cannot be given images with {match[0]!r} in their path: {path}')
        return sweeps

    @property
    def sweep_ids(self) -> list[str]:
        if len(self.sweeps) == 1:
            return [self.idn]
        return [f'{self.idn}s{i:02d}' for i in range(1, len(self.sweeps) + 1)]

    def command_args(self, macro: Path, output: Path) -> list[str | Path]:
        return ['-M', macro, '-d', output]

    def macro_args(self) -> list[str]:
        args = []
        for id_, sweep in zip(self.sweep_ids, self.sweeps):
            directory = sweep.directory.as_posix()
            if sweep.is_hdf5:
                args += ['-h5', (sweep.directory / sweep.template).as_posix()]
            else:
                args += ['-Id', f'{id_},{directory},{sweep.template},{sweep.first_image},{sweep.last_image}']
        return [*args, '-B']  # batch mode


class AutoPROCWorkflowInput(AutoPROCInputBase):
    """
    The input of ``aP_wf_process``, which reads the sweeps from a namelist file. They are given
    here too (see :func:`~xtl.diffraction.jobs.gphl.nml.read_workflow_sweeps`), in the same order.
    """

    program: ClassVar[str] = 'aP_wf_process'

    nml_file: Path = Option(desc='Path to the namelist file of the workflow (`stratcal_gen.nml`)')
    nml_replace: tuple[str, str] | None = Option(
        default=None,
        desc='The directory in the paths of the images in the namelist file, and the one to replace it with. '
        'The program then reads a copy of the file; `sweeps` has the new paths',
    )

    @field_validator('nml_file')
    @classmethod
    def _make_nml_absolute(cls, nml_file: Path) -> Path:
        return absolute_path(nml_file, keep_posix=True)

    @field_validator('nml_replace')
    @classmethod
    def _make_replacement_absolute(cls, replace: tuple[str, str] | None) -> tuple[str, str] | None:
        if replace is None:
            return None
        old, new = replace
        return old, absolute_path(new, keep_posix=True).as_posix()

    @property
    def sweep_ids(self) -> list[str]:
        return [f'{i:03d}' for i in range(1, len(self.sweeps) + 1)]

    def command_args(self, macro: Path, output: Path) -> list[str | Path]:
        return ['-i', self.nml_file, '-M', macro, '-o', output]
