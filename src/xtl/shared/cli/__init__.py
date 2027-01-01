"""
What the CLI shares with the rest of xtl: the titles of the groups of flags, the exit codes, the flags for the fields of
|Options|, and what called a command. Flags are only noted here, as text, so that the options don't depend on the CLI;
:func:`xtl.cli.utilities.flags.flags_from_options` makes the flags of a command from them.

Every command imports this module, so it must not import anything that takes long to load, such as pydantic.

.. |Options| replace:: :class:`Options <xtl_core.options.base.Options>`
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any, get_args

if TYPE_CHECKING:
    from pydantic.fields import FieldInfo


class CLIGroup:
    """
    Titles of the groups of flags in the help, for those that several commands have. A title that only one command
    has stays with that command.
    """

    MAIN = 'Main parameters'
    """What most users of a command need"""

    OUTPUT = 'Output parameters'
    """What a command writes, and where"""

    PLOTTING = 'Plotting parameters'
    """How a plot looks"""

    EXPERT = 'Expert parameters'
    """What few users need, and can get wrong"""

    PARALLELIZATION = 'Parallelization'
    """How many things run at the same time"""

    JOBS = 'Job execution'
    """Where and how jobs run"""

    DEBUGGING = 'Debugging'
    """What a command prints about itself"""

    HELP = 'Help'
    """Only for ``--help``, which every command has. It is the last group, after ``DEBUGGING``"""


class ExitCode(IntEnum):
    """
    What commands end with.
    """

    SUCCESS = 0
    """The command did its work, also if some of its jobs failed"""

    ERROR = 1
    """Unexpected error. Python ends with it if nothing catches an exception, so commands don't use it themselves"""

    USAGE = 2
    """An argument or flag is invalid. Typer uses it too"""

    INPUT = 3
    """An input file is invalid, or can't be read"""

    OUTPUT = 4
    """An output file already exists, or something can't be written or deleted"""

    REQUIREMENTS = 5
    """Something that the command needs is missing: a program, a Python package or another operating system"""

    JOB_FAILED = 6
    """A job failed, only with the setting ``cli.job_failure_code``
    (:attr:`~xtl.config.settings.CLISettings.job_failure_code`)"""

    STOPPED = 130
    """The user stopped the command: with Ctrl+C, by answering no, or by closing the program that reads its output"""


@dataclass(frozen=True)
class Caller:
    """
    The words that call a command. As text, they are as typed in the shell: ``xtl.diffraction plot 2d``.
    """

    program: str
    """The program, *e.g.* ``xtl.diffraction``"""

    command: tuple[str, ...] = ()
    """The command, after the groups that it is in, *e.g.* ``('plot', '2d')``. Empty if the program has only one."""

    def __str__(self) -> str:
        return ' '.join((self.program, *self.command))

    @property
    def slug(self) -> str:
        """The same for the names of files, *e.g.* ``xtl.diffraction_plot_2d``."""
        return '_'.join((self.program, *self.command))


@dataclass(frozen=True, init=False)
class CLIFlags:
    """
    The flags of an option, given in its annotation. They must be around the whole type, including its ``None``.

    .. code-block:: python

        class Settings(Options):
            threads: Annotated[int | None, CLIFlags('-t', '--threads', group='Performance')] = Option(default=None)
    """

    flags: tuple[str, ...]
    """The flags, *e.g.* ``-o`` and ``--output``."""

    group: str | None
    """The heading of the flags in the help."""

    metavar: str | None
    """What stands for the value in the help."""

    def __init__(self, *flags: str, group: str | None = None, metavar: str | None = None):
        """
        :param flags: The flags. A boolean that can be turned off too has a pair of them: ``--color/--no-color``.
        :param group: The heading of the flags in the help, *e.g.* one of :class:`CLIGroup`.
        :param metavar: What stands for the value in the help, *e.g.* ``LOW-HIGH`` (default: its type or choices).
        """
        if not flags:
            raise ValueError('Expected at least one flag')
        for flag in flags:
            if not all(part.strip().startswith('-') for part in flag.split('/')):
                raise ValueError(f'Not a flag, which starts with `-`: {flag!r}')
        object.__setattr__(self, 'flags', flags)
        object.__setattr__(self, 'group', group)
        object.__setattr__(self, 'metavar', metavar)


def get_cli_flags(field: 'FieldInfo') -> CLIFlags | None:
    """
    The flags of an option, if it has any.

    :raises TypeError: If the flags are around a part of the type only, *e.g.* ``Annotated[int, CLIFlags(...)] | None``.
    """
    flags = [item for item in field.metadata if isinstance(item, CLIFlags)]
    if flags:
        return flags[-1]  # the outermost
    if misplaced := _find_flags(field.annotation):
        raise TypeError(f'{misplaced} must be around the whole type of the option: {field.annotation}')
    return None


def _find_flags(annotation: Any) -> CLIFlags | None:
    if isinstance(annotation, CLIFlags):
        return annotation
    return next((flags for arg in get_args(annotation) if (flags := _find_flags(arg))), None)
