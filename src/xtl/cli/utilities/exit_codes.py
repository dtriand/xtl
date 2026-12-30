"""
Why commands end with which :class:`~xtl.shared.cli.ExitCode`, given as data. A command has the reasons from
:func:`exit_codes`, all in one place, and the docs list them. The tests look for codes that a command uses without a
reason, and for plain numbers.

Not listed are those that are the same for all commands: a flag or argument that typer or a
:class:`~typer.BadParameter` rejects, Ctrl+C, and unexpected errors.
"""

from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypeVar

from xtl.shared.cli import ExitCode

Command = TypeVar('Command', bound=Callable[..., Any])


def exit_codes(codes: Mapping[ExitCode, str | Iterable[str]]) -> Callable[[Command], Command]:
    """
    Say when a command ends with which exit code, other than ``SUCCESS`` and ``ERROR``.

    .. code-block:: python

        @app.command('validate')
        @exit_codes({ExitCode.INPUT: ['The config file is invalid', 'The config file could not be read']})
        @attach_console()
        def cli_validate(...):
            ...
            raise typer.Exit(ExitCode.INPUT)

    What :func:`~xtl.cli.utilities.console.attach_console` checks and asks is added by itself, *e.g.* that a program is
    missing.

    :param codes: One or more reasons for each code, as reStructuredText. Each is a sentence that says what happened,
        without a full stop, and can be understood on its own. What helps against it follows in parentheses, *e.g.*
        ``The output file already exists (use --force to overwrite it)``.
    :return: The decorator for the command.
    :raises ValueError: If there are no codes, or one of them is a plain number, ``SUCCESS`` or ``ERROR``, or has no
        reason.
    """
    reasons = {code: (text,) if isinstance(text, str) else tuple(text) for code, text in codes.items()}
    if (
        not reasons
        or not all(isinstance(code, ExitCode) for code in reasons)
        or reasons.keys() & {ExitCode.SUCCESS, ExitCode.ERROR}
        or not all(texts and all(texts) for texts in reasons.values())
    ):
        raise ValueError('Expected at least one `ExitCode` other than SUCCESS and ERROR, and a reason for each')

    def decorator(func: Command) -> Command:
        # The command's own reasons are the first, whatever the order of the decorators
        return _set_codes(func, reasons, get_exit_codes(func))

    return decorator


def add_exit_codes(func: Command, codes: Mapping[ExitCode, Iterable[str]]) -> Command:
    """
    Add what another decorator can end a command with, after the command's own reasons.

    :param func: The command.
    :param codes: The reasons for each code.
    """
    return _set_codes(func, get_exit_codes(func), codes)


def _set_codes(func: Command, *groups: Mapping[ExitCode, Iterable[str]]) -> Command:
    codes = sorted({code for group in groups for code in group})
    # Other decorators copy it with `functools.wraps`
    func.__xtl_exit_codes__ = {  # pyright: ignore[reportAttributeAccessIssue]
        code: tuple(reason for group in groups for reason in group.get(code, ())) for code in codes
    }
    return func


def get_exit_codes(func: Callable[..., Any]) -> dict[ExitCode, tuple[str, ...]]:
    """
    The exit codes of a command, with the reasons for each. Empty if it has none of its own.
    """
    return getattr(func, '__xtl_exit_codes__', {})
