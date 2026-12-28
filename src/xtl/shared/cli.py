"""
Flags on the command line for the fields of |Options|. They are only noted here, as text, so that the options don't
depend on the CLI; :func:`xtl.cli.utilities.flags.flags_from_options` makes the flags of a command from them.

.. |Options| replace:: :class:`Options <xtl_core.options.base.Options>`
"""

from dataclasses import dataclass
from typing import Any, get_args

from pydantic.fields import FieldInfo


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
        :param group: The heading of the flags in the help.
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


def get_cli_flags(field: FieldInfo) -> CLIFlags | None:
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
