"""
The console of a command, with the flags and checks that commands share: :func:`attach_console`.

Loading ``xtl.settings`` takes most of the time that a small command needs to start, so this module must not import
anything that loads them. The functions do so where a command asks for something that needs them.
"""

from collections.abc import Callable, Iterable
import functools
import inspect
from typing import Any, NamedTuple, get_type_hints

import typer

from xtl.cli.utilities.decorators import BadHookError, attach_hook, typer_async
from xtl.cli.utilities.exit_codes import add_exit_codes
from xtl.config.files import get_flag, read_active_values
from xtl.shared.cli import Caller, CLIGroup, ExitCode
from xtl.shared.cli.logging import current_log, logs_enabled
from xtl.tui.console import SYSTEMS, ConsoleIO
from xtl.tui.terminal import get_look


class _Flag(NamedTuple):
    """
    A flag of a command, as typer reads it from the command's signature.
    """

    type: Any
    """Type of the value, the annotation of the argument"""

    option: Any
    """The ``typer.Option()``, the default of the argument"""


# By the names of the arguments of `ConsoleIO`, which get the values
_YES = {'assume_yes': _Flag(bool, typer.Option(False, '--yes', '-y', help='Confirm all prompts automatically'))}
_VERBOSE = {
    'verbose': _Flag(
        int,
        typer.Option(
            0, '--verbose', '-v', count=True, rich_help_panel=CLIGroup.DEBUGGING, help='Print additional information'
        ),
    )
}
_DEBUG = {
    'debug': _Flag(
        bool,
        typer.Option(
            False,
            '--debug',
            rich_help_panel=CLIGroup.DEBUGGING,
            help='Print debug information',
        ),
    )
}


def _job_flags() -> dict[str, _Flag]:
    """
    The flags for jobs, by the names of the arguments of :func:`~xtl.cli.utilities.common.get_job_options`.
    """
    from xtl.cli.utilities.common import get_job_options

    types = get_type_hints(get_job_options)
    return {
        name: _Flag(types[name], param.default) for name, param in inspect.signature(get_job_options).parameters.items()
    }


def _unique_names(names: str | Iterable[str]) -> tuple[str, ...]:
    """
    The names without repetitions, in their order. A single name may be given as it is, without a list.
    """
    return tuple(dict.fromkeys([names] if isinstance(names, str) else names))


def _get_caller(ctx: typer.Context) -> Caller:
    """
    What called a command, from the context that typer runs it in.
    """
    words, current = [], ctx
    while current is not None:
        words.insert(0, current.info_name)
        current = current.parent
    return Caller(program=words[0], command=tuple(words[1:]))


def get_console(ctx: typer.Context | None, **kwargs: Any) -> ConsoleIO:
    """
    A console without flags, set up as in ``xtl.toml``. For what runs before the command, *e.g.* the callback of a flag
    that prints a list and exits; commands get theirs from :func:`attach_console`.

    :param ctx: Typer's context, which says what the console is for. None if there is none.
    :param kwargs: Arguments of :class:`~xtl.tui.console.ConsoleIO`.
    """
    return ConsoleIO(caller=_get_caller(ctx) if ctx is not None else None, **{**_get_format(), **kwargs})


def _get_format() -> dict[str, Any]:
    """
    The arguments of :class:`~xtl.tui.console.ConsoleIO` that are set in ``xtl.toml``, under ``[cli.format]`` and
    ``[cli.terminal]``.
    """
    values = read_active_values()
    striped_tables = get_flag(values, lambda settings: settings.cli.format.striped_tables, default=True)
    fancy_progress = get_flag(values, lambda settings: settings.cli.format.fancy_progress, default=True)
    arguments: dict[str, Any] = {
        'styles': get_look(values).styles,
        'striped_tables': striped_tables,
        'fancy_progress': fancy_progress,
    }
    if not get_flag(values, lambda settings: settings.cli.format.rich, default=True):
        arguments['color_system'] = None
    return arguments


def _print_log_file(console: ConsoleIO) -> None:
    """
    Print where the log of the command is, or that it has none. This goes to stderr, since another program may read the
    output, and not to the log itself.
    """
    log = current_log()
    if log is not None:
        text = f'Log: {log.path}'
    elif not logs_enabled(read_active_values()):
        text = 'Log: (disabled in xtl.toml)'
    else:
        text = 'Log: (none)'
    with console.dont_log():
        console.print_plain(text, style='muted', stderr=True)


def _has_context(func: Callable[..., Any]) -> bool:
    """
    Whether a command has an argument for typer's context.
    """
    types = get_type_hints(func).values()
    return any(isinstance(type_, type) and issubclass(type_, typer.Context) for type_ in types)


def _exit_by_jobs(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    End a command by how its jobs ended, if it would end with 0 otherwise: with ``REQUIREMENTS`` if any couldn't run
    without a missing dependency, and with ``JOB_FAILED`` if any failed and ``cli.job_failure_code`` is on.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, console: ConsoleIO, **kwargs: Any) -> Any:
        result, ending = None, None
        try:
            result = func(*args, console=console, **kwargs)
        except typer.Exit as e:
            if e.exit_code:
                raise
            ending = e  # as if it had returned

        # Those that the command names in `requires` were checked before it started
        if console.missing_dependencies:
            raise typer.Exit(ExitCode.REQUIREMENTS)
        if console.failed_jobs:
            from xtl import settings

            if settings.cli.job_failure_code:
                raise typer.Exit(ExitCode.JOB_FAILED)
        if ending is not None:
            raise ending
        return result

    return wrapper


def attach_console(
    *,
    verbose: bool = True,
    yes: bool = False,
    jobs: bool = False,
    requires: str | Iterable[str] = (),
    systems: str | Iterable[str] = (),
    check: bool = True,
    **kwargs: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Give a command its :class:`~xtl.tui.console.ConsoleIO`, in the argument ``console``, together with the flags and
    checks that it asks for. The arguments here say which flags the command has; their values come from its user. Every
    command has ``--debug``.

    .. code-block:: python

        @app.command('compare')
        @attach_console(jobs=True, requires=['atsas'])
        async def cli_saxs_compare(files: list[Path] = typer.Argument(...), *, console: ConsoleIO):
            async with console.get_pool('async') as pool:
                ...

    When the command is called, and before its own code runs:

    1. the console is made from the flags. It knows what called the command (``console.caller``), and so where its files
       go (:meth:`ConsoleIO.get_state_file() <xtl.tui.console.ConsoleIO.get_state_file>`). How it prints colors, tables
       and progress bars is set under ``[cli.format]`` and ``[cli.terminal]`` in ``xtl.toml``. With ``--debug``, it
       prints where the log of the command is, to stderr;
    2. with ``jobs``, the flags for jobs go into the settings;
    3. the operating system is checked, then the programs, where the flags for jobs say. If something is missing, the
       command says what, and ends with :attr:`ExitCode.REQUIREMENTS <xtl.shared.cli.ExitCode.REQUIREMENTS>`.

    Afterwards, a command with ``jobs`` ends by how the jobs in the pools of its console ended, but only if it would end
    with 0 otherwise: with ``ExitCode.REQUIREMENTS`` if a job couldn't run because a dependency is missing that isn't in
    ``requires``, and with :attr:`ExitCode.JOB_FAILED <xtl.shared.cli.ExitCode.JOB_FAILED>` if any job failed and
    ``cli.job_failure_code`` is on in ``xtl.toml``. The command itself only has to say what failed.

    A command that can also do something without its programs, or on other systems, turns the checks off and starts them
    itself where it needs them:

    .. code-block:: python

        @app.command('process')
        @attach_console(yes=True, jobs=True, requires=['autoproc:process'], systems=['linux'], check=False)
        async def cli_process(dry: bool = typer.Option(False, '--dry'), *, console: ConsoleIO):
            if dry:
                ...  # only show what would run
                return
            console.check_requirements()
            console.confirm_or_exit('Start?')

    The command can be ``async``; it doesn't need :func:`~xtl.cli.utilities.decorators.typer_async` then.

    In the help, the flags come after those of the command itself and of other hooks, wherever this decorator is among
    them: ``--yes``, those for jobs, then those for debugging. Only the group "Options", where ``--yes`` is, comes
    before the command's own groups, since typer always prints it first.

    The docs list why the console can end the command, together with the reasons that the command gives itself, with
    :func:`~xtl.cli.utilities.exit_codes.exit_codes`. What is the same for all commands with ``jobs`` is only in the
    page of the tools (``docs/source/cli/index.rst``), which those of the commands refer to.

    :param verbose: Whether the command has the flag ``-v/--verbose``, which can be repeated. Always with ``jobs``,
        whose progress bars then say what the pools do.
    :param yes: Whether the command has the flag ``-y/--yes``, for
        :meth:`ConsoleIO.confirm_or_exit() <xtl.tui.console.ConsoleIO.confirm_or_exit>`.
    :param jobs: Whether the command has the flags for jobs, such as ``--compute-site`` (see
        :func:`~xtl.cli.utilities.common.get_job_options`).
    :param requires: The external programs that the command needs: ``'atsas'`` for all programs of a dependency, by its
        name in ``settings.dependencies``, or ``'autoproc:process'`` for only one of them. Jobs that run only some
        programs name them in their ``_programs``; the command should ask for the same.
    :param systems: The operating systems that the command runs on, by their names in
        :data:`~xtl.tui.console.SYSTEMS`: ``linux``, ``macos`` and ``windows`` (default: all).
    :param check: Whether to check the system and the programs before the command starts. Otherwise the command calls
        :meth:`ConsoleIO.check_requirements() <xtl.tui.console.ConsoleIO.check_requirements>` itself.
    :param kwargs: Other arguments of :class:`~xtl.tui.console.ConsoleIO`, *e.g.* ``stderr=True``.
    :return: The decorator for the command.
    :raises ValueError: If a dependency, a program or a system isn't known, or for ``jobs`` without ``verbose``.
    :raises BadHookError: If the command has no argument ``console``, or one for typer's context, which only the console
        can have.
    """
    if jobs and not verbose:
        raise ValueError('A command with jobs needs the flag --verbose')
    # Mistakes in the names show when the command is defined, not when it runs
    requires, systems = _unique_names(requires), _unique_names(systems)
    dependencies = ()
    if requires:
        from xtl.jobs.dependencies import parse_requirements, unknown_dependencies, unknown_programs

        dependencies = tuple(parse_requirements(requires))
        if unknown := unknown_dependencies(dependencies):
            raise ValueError(f'Unknown dependencies: {", ".join(unknown)} (not in `settings.dependencies`)')
        if unknown := unknown_programs(requires):
            raise ValueError(f'Unknown programs: {", ".join(unknown)} (not provided by the dependency)')
    if unknown := [name for name in systems if name not in SYSTEMS]:
        raise ValueError(f'Unknown systems: {", ".join(unknown)} (not one of {", ".join(SYSTEMS)})')

    # Why the console can end the command, except for what all commands with jobs have
    reasons: dict[ExitCode, list[str]] = {}
    if yes:
        reasons[ExitCode.USAGE] = [
            'The command needs a confirmation, but does not run in an interactive terminal (use ``--yes`` to confirm)'
        ]
        reasons[ExitCode.STOPPED] = ['You answered "no" when asked for a confirmation']
    if systems and not jobs:
        titles = ' and '.join(SYSTEMS[name].title for name in systems)
        reasons.setdefault(ExitCode.REQUIREMENTS, []).append(
            f'The operating system is not supported (the command only runs on {titles})'
        )
    if dependencies and not jobs:
        links = ', '.join(f':ext:`{name}`' for name in dependencies)
        reasons.setdefault(ExitCode.REQUIREMENTS, []).append(f'A required program was not found: {links}')

    job_flags = _job_flags() if jobs else {}
    # In the order of the help
    flags = {
        **(_YES if yes else {}),
        **job_flags,
        **(_VERBOSE if verbose else {}),
        **_DEBUG,
    }

    def hook(**values: Any) -> ConsoleIO:
        # Without a context, the command was called as a function, not by typer
        ctx = values.pop('ctx', None)
        # What isn't for jobs is for the console. A flag that the command has itself doesn't get here
        job_values = {name: values.pop(name) for name in job_flags if name in values}
        console = get_console(ctx, **values, requires=requires, systems=systems, **kwargs)
        if console.debug:
            _print_log_file(console)
        if jobs:
            from xtl.cli.utilities.common import get_job_options

            console.apply_job_options(get_job_options(**job_values))
        if check:
            console.check_requirements()
        return console

    # `attach_hook` reads the flags from the signature, as typer does, which `**values` alone doesn't have
    hook.__signature__ = inspect.Signature(  # pyright: ignore[reportFunctionMemberAccess]
        [
            inspect.Parameter('ctx', inspect.Parameter.KEYWORD_ONLY, annotation=typer.Context),
            *(
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=flag.option, annotation=flag.type)
                for name, flag in flags.items()
            ),
        ]
    )
    hook.__annotations__ = {'ctx': typer.Context, **{name: flag.type for name, flag in flags.items()}}

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if 'console' not in inspect.signature(func).parameters:
            raise BadHookError(f'`{func.__name__}()` needs an argument `console`')
        if _has_context(func):
            # Typer fills in only one, and the console needs it
            raise BadHookError(f"`{func.__name__}()` can't have an argument for `typer.Context`: use `console.caller`")
        command = typer_async(func)
        if jobs:
            command = _exit_by_jobs(command)
        command = attach_hook(hook, hook_output='console', last=True)(command)
        # The docs list the commands that need each dependency (`docs/source/_helpers/settings_tables.py`)
        command.dependencies = dependencies  # pyright: ignore[reportFunctionMemberAccess]
        # And the exit codes of commands with jobs (`docs/source/_helpers/cli_help.py`)
        command.has_jobs = jobs  # pyright: ignore[reportFunctionMemberAccess]
        return add_exit_codes(command, reasons)

    return decorator
