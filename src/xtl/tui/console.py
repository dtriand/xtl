"""
The console that commands print to, ask with, and run their jobs from.
"""

import contextlib
from datetime import datetime
from functools import cached_property
from pathlib import Path
import re
import sys
from typing import Any, cast, Generator, IO, Iterable, NamedTuple, Optional, TYPE_CHECKING, TypeVar

import rich.console
import rich.control
import rich.style
import rich.text

from xtl.shared.cli import ExitCode
from xtl.shared.cli.logging import current_log, get_run_name
from xtl.shared.directories import XTL_STATE_DIR
from xtl.tui.styles import TERMINAL, Styles, fit_styles, make_theme
from xtl_core.system.compatibility import OS_LINUX, OS_MACOS, OS_WINDOWS

if TYPE_CHECKING:
    import rich.table

    from xtl_core.containers.tables import Table
    from xtl.jobs.pools import PoolType
    from xtl.cli.utilities.common import JobOptions
    from xtl.shared.cli import Caller
    from xtl.shared.cli.logging import CommandLog
    from xtl.tui.pools.display import PoolDisplay
    from xtl.tui.pools.live_pool import LivePool
    from xtl.tui.pools.runs import RunList

T = TypeVar('T', str, int, float)


class System(NamedTuple):
    """
    An operating system that a command can ask for.
    """

    title: str
    """How it is written in messages"""

    is_current: bool
    """Whether xtl runs on it now"""


SYSTEMS: dict[str, System] = {
    'linux': System('Linux', OS_LINUX),
    'macos': System('macOS', OS_MACOS),
    'windows': System('Windows', OS_WINDOWS),
}
"""The operating systems that a command can ask for, by the names that it uses"""


class _LogWriter(rich.console.Console):
    """
    Writes to the log of a command, as plain text.
    """

    def __init__(self, log: 'CommandLog'):
        # Wide enough for tables, whatever the size of the terminal
        super().__init__(
            file=cast(IO[str], log),
            width=200,
            height=100,
            color_system=None,
            force_terminal=False,
            legacy_windows=False,
        )
        self.log_file = log

    def get_style(self, *args: Any, **kwargs: Any) -> rich.style.Style:
        # Styles may be of a theme that only the printing console has
        return rich.style.Style.null()


class LoggedConsole(rich.console.Console):
    """
    A console that adds all it prints to the log of the command (see :mod:`xtl.shared.cli.logging`), if there is one:
    as plain text, with the answers to questions, but without live displays such as progress bars. Lines of text aren't
    folded there. The log gets it first, so that it is there even if it can't be printed.

    It knows xtl's styles by their names, *e.g.* ``error`` (see :class:`~xtl.tui.styles.Styles`).
    """

    _log_writer: _LogWriter | None = None
    _is_logged: bool = True

    def __init__(self, *args: Any, styles: Styles = TERMINAL, **kwargs: Any):
        """
        :param args: Arguments of :class:`rich.console.Console`.
        :param styles: How xtl's styles look (default: in the colors of the terminal). A terminal with only 16 colors
            always has the default, since the nearest of them can be another color, *e.g.* white for errors.
        :param kwargs: Keyword arguments of :class:`rich.console.Console`.
        """
        super().__init__(*args, **kwargs)
        self.push_theme(make_theme(fit_styles(styles, self)))

    def print(self, *objects: Any, **kwargs: Any) -> None:
        self._log(objects, kwargs)
        super().print(*objects, **kwargs)

    def input(self, prompt: rich.text.TextType = '', *, password: bool = False, **kwargs: Any) -> str:
        answer = super().input(prompt, password=password, **kwargs)
        if (log := current_log()) is not None and self._is_logged:
            log.write('(hidden)\n' if password else f'{answer.rstrip()}\n')
        return answer

    @contextlib.contextmanager
    def dont_log(self) -> Generator[None, None, None]:
        """
        Only print, for what the log has already in another form.
        """
        previous, self._is_logged = self._is_logged, False
        try:
            yield
        finally:
            self._is_logged = previous

    def _log(self, objects: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        log = current_log()
        if log is None or not self._is_logged:
            return
        if objects and all(isinstance(obj, (rich.control.Control, rich.console.NewLine)) for obj in objects):
            # A live display that is drawn or removed
            return
        if self._log_writer is None or self._log_writer.log_file is not log:
            self._log_writer = _LogWriter(log)

        kwargs = {
            'markup': self._markup,
            'emoji': self._emoji,
            'soft_wrap': self.soft_wrap,
            **{name: value for name, value in kwargs.items() if value is not None},
        }
        if all(isinstance(obj, (str, rich.text.Text)) for obj in objects):
            kwargs['soft_wrap'] = True
            kwargs.pop('justify', None)
        try:
            self._log_writer.print(*objects, **kwargs)
        except Exception as e:
            # Printing it will most likely fail too, and say why
            log.write(f'# Could not log what is printed here: {e}\n')


class ConsoleIO(LoggedConsole):
    def __init__(
        self,
        *args: Any,
        verbose: int = 0,
        debug: bool = False,
        assume_yes: bool = False,
        requires: Iterable[str] = (),
        systems: Iterable[str] = (),
        caller: Optional['Caller'] = None,
        striped_tables: bool = True,
        fancy_progress: bool = True,
        **kwargs: Any,
    ):
        """
        A console for the commands, with the options that they share. Commands get theirs with
        :func:`~xtl.cli.utilities.console.attach_console`, which also calls :meth:`apply_job_options` and
        :meth:`check_requirements`; a console made by hand does neither by itself.

        :param args: Arguments of :class:`rich.console.Console`.
        :param verbose: How much to print, the number of ``-v`` flags.
        :param debug: Whether to print debug information, the ``--debug`` flag.
        :param assume_yes: Whether to go on without asking, the ``--yes`` flag (see :meth:`confirm_or_exit`).
        :param requires: The external programs that the command needs: names of dependencies, or ``'autoproc:process'``
            for one program of a dependency (see :func:`~xtl.jobs.dependencies.parse_requirements`).
        :param systems: The operating systems that the command runs on, by their names in :data:`SYSTEMS` (default:
            all).
        :param caller: The program and command that the console is for, which name its files (see
            :meth:`get_state_file`).
        :param striped_tables: Whether every other row of a table is dimmed (see :meth:`print_table`).
        :param fancy_progress: Whether the progress bars of pools have parts for the jobs that are done, that have
            failed and that are running (see :class:`~xtl.tui.pools.progress.PoolProgress`).
        :param kwargs: Keyword arguments of :class:`LoggedConsole` and :class:`rich.console.Console`, *e.g.*
            ``stderr=True``.
        """
        super().__init__(*args, **kwargs)
        self.striped_tables = striped_tables
        self.fancy_progress = fancy_progress
        self._console_kwargs = kwargs
        self.verbose = verbose
        self.debug = debug
        self.assume_yes = assume_yes
        self.requires = tuple(requires)
        self.systems = tuple(systems)
        self.caller = caller
        self.failed_jobs = 0
        """How many jobs have failed in the pools of the console that are closed"""
        self.missing_dependencies: set[str] = set()
        """The names of the dependencies that kept jobs from running in these pools"""
        # The same for all files of a run
        self._started = datetime.now()
        # Whether the command has the flags for jobs, so that messages can suggest them
        self._has_job_options = False
        # What the running pools are shown in, managed by the display itself
        self._pool_display: 'PoolDisplay | None' = None

    def _get_caller(self) -> 'Caller':
        if self.caller is None:
            raise RuntimeError('The console has no caller: it needs one from `@attach_console()`, or as an argument')
        return self.caller

    @cached_property
    def _stderr_console(self) -> LoggedConsole:
        """Prints to stderr what the ``print`` methods are asked to, with the same format."""
        kwargs = {name: value for name, value in self._console_kwargs.items() if name not in ('file', 'stderr')}
        return LoggedConsole(stderr=True, **kwargs)

    def _get_output(self, stderr: bool) -> LoggedConsole:
        """
        The console that prints: this one, or that for stderr.
        """
        # A live display in a terminal catches what goes to stderr, and prints it with this console: it would be in the
        # log twice
        if not stderr or self.is_live and self.is_terminal:
            return self
        self._stderr_console._is_logged = self._is_logged
        return self._stderr_console

    def print(self, *objects: Any, stderr: bool = False, **kwargs: Any) -> None:
        """
        Print to the terminal and the log.

        :param objects: What to print.
        :param stderr: Whether to print to stderr, *e.g.* a warning of a command whose output another program may read.
        :param kwargs: Other arguments of ``rich.console.Console.print()``.
        """
        output = self._get_output(stderr)
        if output is self:
            super().print(*objects, **kwargs)
        else:
            output.print(*objects, **kwargs)

    def print_json(self, *args: Any, stderr: bool = False, **kwargs: Any) -> None:
        """
        Print JSON: formatted and in color in a terminal, otherwise in one line for another program to read.

        :param args: The JSON.
        :param stderr: Whether to print to stderr.
        :param kwargs: Other arguments of ``rich.console.Console.print_json()``, *e.g.* ``data={'a': 1}``.
        """
        output = self._get_output(stderr)
        if not output.is_terminal:
            # Only ASCII, since the other program may expect another encoding
            kwargs = {'indent': None, 'ensure_ascii': True, **kwargs}
        if output is self:
            super().print_json(*args, **kwargs)
        else:
            output.print_json(*args, **kwargs)

    @property
    def state_dir(self) -> Path:
        """
        The directory for what the program keeps between runs, *e.g.* ``~/.local/state/xtl/xtl.saxs`` (see
        :data:`~xtl.shared.directories.XTL_STATE_DIR`). It may not exist: whoever writes there creates it.

        :raises RuntimeError: If the console has no caller.
        """
        return XTL_STATE_DIR.subdir(self._get_caller().program)

    @property
    def _run_name(self) -> str:
        """What the names of all files of this run start with, so that they are next to each other."""
        caller, log = self._get_caller(), current_log()
        if log is not None and log.caller == caller:
            # Its time and number, which other runs that started in the same second don't have
            return log.run_name
        return get_run_name(caller, self._started)

    def get_log_file(self) -> Path:
        """
        The path of the log of this run in :attr:`state_dir`: ``<program>_<command>_<time>.log``, *e.g.*
        ``xtl.saxs_subtract_20260131-154500.log``. The time is when the command started, followed by ``_2`` and so on if
        others started in the same second. Nothing is created: the command's
        :class:`~xtl.cli.utilities.scripts.Script` writes the log (see :mod:`xtl.shared.cli.logging`), unless ``cli.cmd_logs`` is off.

        :raises RuntimeError: If the console has no caller.
        """
        return self.state_dir / f'{self._run_name}.log'

    def get_state_file(self, filename: str) -> Path:
        """
        The path of a file of this run in :attr:`state_dir`: ``<program>_<command>_<time>_<filename>``, *e.g.*
        ``xtl.saxs_subtract_20260131-154500_results.csv`` for ``results.csv``. The time is when the command started.
        Nothing is created.

        :param filename: The name of the file with its extension: letters, digits, ``.``, ``_`` and ``-``, not starting
            with a dot.
        :raises RuntimeError: If the console has no caller.
        :raises ValueError: If the name has other characters, *e.g.* those of a path.
        """
        if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9._-]*', filename):
            raise ValueError(
                f'The name of a file may have letters, digits, `.`, `_` and `-`, and not start with a dot, '
                f'got {filename!r}'
            )
        return self.state_dir / f'{self._run_name}_{filename}'

    def confirm(self, question: str, **kwargs: Any) -> bool:
        """
        Ask a question with yes or no as the answer, whatever ``assume_yes`` is (see :meth:`confirm_or_exit`).

        :param question: The question.
        :param kwargs: Other arguments of ``rich.prompt.Confirm.ask()``, *e.g.* ``default=False``.
        :return: Whether the answer was yes.
        :raises typer.Exit: With :attr:`ExitCode.USAGE <xtl.shared.cli.ExitCode.USAGE>` if the input ends before there
            is an answer.
        """
        import rich.prompt

        with self._exit_at_end_of_input():
            return rich.prompt.Confirm.ask(question, console=self, **kwargs)

    @contextlib.contextmanager
    def _exit_at_end_of_input(self) -> Generator[None, None, None]:
        """
        End the command if there is nobody to answer a question, *e.g.* with ``< /dev/null``, or after Ctrl+D.
        """
        import typer

        try:
            yield
        except EOFError as e:
            # The question is still on the last line
            self.print_plain('\nError: The input ended before there was an answer', style='error', stderr=True)
            raise typer.Exit(ExitCode.USAGE) from e

    def confirm_or_exit(self, question: str, *, assume_yes: bool | None = None) -> None:
        """
        Ask whether to go on, for commands with a ``--yes`` flag; the default answer is no.

        :param question: The question.
        :param assume_yes: Go on without asking (default: the console's ``assume_yes``).
        :raises typer.Exit: With :attr:`ExitCode.STOPPED <xtl.shared.cli.ExitCode.STOPPED>` if the answer is no, or
            :attr:`ExitCode.USAGE <xtl.shared.cli.ExitCode.USAGE>` if the terminal isn't interactive, *e.g.* in a batch
            job, or the input ends before there is an answer.
        """
        import typer

        if self.assume_yes if assume_yes is None else assume_yes:
            return
        if not sys.stdin.isatty():
            message = 'Not an interactive terminal: use --yes to go on without being asked'
            self.print_plain(message, style='error', stderr=True)
            raise typer.Exit(ExitCode.USAGE)
        if not self.confirm(question, default=False):
            self.print_plain('Aborted.', style='error', stderr=True)
            raise typer.Exit(ExitCode.STOPPED)

    def ask(self, question: 'rich.text.TextType', *, type: type[T] = str, default: T | None = None, **kwargs: Any) -> T:
        """
        Ask for text or a number, again until the answer is of the right type.

        :param question: The question, shown as it is, *e.g.* with units in brackets. For styles, give it as a
            :class:`rich.text.Text`.
        :param type: The type of the answer: ``str``, ``int`` or ``float``.
        :param default: The answer if nothing is typed. Without one, something has to be.
        :param kwargs: Other arguments of ``rich.prompt.Prompt.ask()``, *e.g.* ``choices=['a', 'b']``.
        :return: The answer.
        :raises TypeError: If it can't ask for that type, or the default is of another one. A whole number is fine as the
            default of a ``float``.
        :raises typer.Exit: With :attr:`ExitCode.USAGE <xtl.shared.cli.ExitCode.USAGE>` if the input ends before there
            is an answer.
        """
        from rich.prompt import FloatPrompt, IntPrompt, Prompt

        prompts: dict[Any, Any] = {str: Prompt, int: IntPrompt, float: FloatPrompt}
        if type not in prompts:
            raise TypeError(f'Can only ask for str, int or float, got {type!r}')
        if default is not None:
            # Rich returns it as it is
            if not isinstance(default, (int, float) if type is float else type):
                raise TypeError(f'The default has to be of type {type.__name__}, got {default!r}')
            kwargs['default'] = type(default)
        if isinstance(question, str):
            question = rich.text.Text(question, style='prompt')
        while True:
            # Rich converts what is typed, and asks again if it can't
            with self._exit_at_end_of_input():
                answer: T = prompts[type].ask(question, console=self, **kwargs)
            # But it takes nothing for an answer if it asks for text
            if answer != '' or default is not None:
                return answer

    def print_table(self, table: 'Table | rich.table.Table', *, stderr: bool = False, **kwargs: Any) -> None:
        """
        Print a table, with every other row dimmed if ``striped_tables`` is on.

        :param table: The table. One of rich's is for what :class:`~xtl_core.containers.tables.Table` can't do.
        :param stderr: Whether to print to stderr.
        :param kwargs: Arguments of :meth:`Table.to_rich() <xtl_core.containers.tables.Table.to_rich>`, *e.g.*
            ``title='Results'``, ``box=None``, or ``markup=True`` if the text in the table is markup.
        :raises TypeError: If there are other arguments for one of rich's tables, which has its own already.
        """
        from rich.table import Table as RichTable

        if not isinstance(table, RichTable):
            table = table.to_rich(**kwargs)
        elif kwargs:
            raise TypeError(f'Not for a table of rich: {", ".join(kwargs)}')
        if self.striped_tables and not table.row_styles:
            table.row_styles = ['', 'muted']
        self.print(table, stderr=stderr)

    def print_plain(self, text: str, style: str | None = None, *, stderr: bool = False) -> None:
        """
        Print text as it is, e.g. with paths or messages of errors, or for another program to read: brackets aren't
        markup, ``:x:`` isn't an emoji, nothing is highlighted, and long lines aren't folded, so that a path can be
        copied. Only tabs become spaces, and control characters are left out.

        :param text: The text.
        :param style: The style of all of the text.
        :param stderr: Whether to print to stderr.
        """
        self.print(text, style=style, markup=False, emoji=False, highlight=False, soft_wrap=True, stderr=stderr)

    @property
    def is_live(self) -> bool:
        """Whether a live display (e.g. a :class:`~xtl.tui.pools.live_pool.LivePool`'s) is running on the console."""
        # NB: rich keeps the running displays in a stack (nested ones render inside the outer)
        return bool(getattr(self, '_live_stack', None))

    def apply_job_options(self, options: 'JobOptions') -> None:
        """
        Put the values of the flags for jobs into ``xtl.settings``, for all jobs of this process, and with ``-v`` print
        those that are used. Call it before :meth:`check_dependencies`, which looks for the programs there.

        :param options: The values, from :func:`~xtl.cli.utilities.common.get_job_options`.
        """
        from xtl import settings

        self._has_job_options = True

        # Modify runtime settings
        settings.jobs.compute_site = options.compute_site
        settings.jobs.permissions.update = options.permissions.update
        settings.jobs.permissions.files = options.permissions.files
        settings.jobs.permissions.directories = options.permissions.directories
        settings.jobs.keep_temp = options.keep_temp

        # Inject modules to settings: those of a dependency replace its modules (and its path, which can't be set
        #  together with them), the rest the common modules
        if options.has_modules:
            common = []
            for dep_name, modules in options.modules.items():
                dependency = settings.dependencies.get(dep_name)
                if dependency is not None:
                    dependency.path = None
                    dependency.modules = modules
                else:
                    common.extend(modules)
            if common:
                settings.dependencies.modules = common

        # Report job settings
        if self.verbose >= 1:
            from xtl.jobs.dependencies import parse_requirements
            from xtl_core.system.compatibility import OS_POSIX

            self.print(f'Using compute site: [muted]{options.compute_site}[/]', highlight=False)
            if options.permissions.update and OS_POSIX:
                self.print(
                    f'Updating permissions to: [muted]'
                    f'{options.permissions.files.octal[2:]} (files), '
                    f'{options.permissions.directories.octal[2:]} (directories)',
                    highlight=False,
                )
            # The modules of the command's dependencies
            names = sorted(parse_requirements(self.requires))
            dependencies = {name: settings.dependencies.get(name).modules for name in names}
            if options.compute_site == 'modules' and (settings.dependencies.modules or any(dependencies.values())):
                self.print('Using modules: ', highlight=False)
                if settings.dependencies.modules:
                    self.print(
                        f'- all jobs: [muted]{", ".join(settings.dependencies.modules)}[/muted]', highlight=False
                    )
                for dep, modules in dependencies.items():
                    if modules:
                        self.print(f'- {dep}: [muted]{", ".join(modules)}[/muted]', highlight=False)

    def check_requirements(self) -> None:
        """
        Check that the command can run here: the operating system, then the external programs.
        :func:`~xtl.cli.utilities.console.attach_console` does this before a command starts, unless told not to.

        :raises typer.Exit: If it can't.
        """
        self.check_system()
        self.check_dependencies()

    def check_system(self) -> None:
        """
        Check that this is one of the operating systems that the command runs on.

        :raises typer.Exit: If it isn't.
        """
        if not self.systems or any(SYSTEMS[name].is_current for name in self.systems):
            return
        import typer

        # Nothing about the current one if it has no name here, e.g. FreeBSD
        current = next((f', not on {system.title}' for system in SYSTEMS.values() if system.is_current), '')
        supported = ' and '.join(SYSTEMS[name].title for name in self.systems)
        self.print_plain(f'This only runs on {supported}{current}', style='error', stderr=True)
        raise typer.Exit(ExitCode.REQUIREMENTS)

    def check_dependencies(self, dependencies: Optional[Iterable[str]] = None) -> None:
        """
        Check that the command's dependencies can be found, once, before it starts any jobs: each with the compute
        site and shell that a job needing it would use (see :func:`~xtl.jobs.dependencies.select_site_and_shell`).
        The outcome is remembered in the settings, so pools and jobs don't check again. Call it after
        :meth:`apply_job_options`, which may change the compute site and modules. Nothing is checked if
        ``settings.dependencies.check`` is off.

        While a dependency is checked, a transient line says where and how (site, shell, modules or path). If one is
        missing or can't be checked, these lines stay, followed by all problems (and what the checks printed, with
        ``-v``), all to stderr, and the command ends. The log of the command has the lines in any case.

        A dependency is always checked as a whole, since the outcome is for all jobs that need it, but if only some of
        its programs are asked for, only those have to be there (and its modules).

        :param dependencies: Dependencies or programs, as in ``requires`` (default: the console's ``requires``).
        :raises typer.Exit: If a dependency is missing, or couldn't be checked.
        """
        requirements = tuple(dependencies) if dependencies is not None else self.requires
        if not requirements:
            return

        from rich.markup import escape

        from xtl import settings
        from xtl.jobs.dependencies import (
            describe_setup,
            parse_requirements,
            select_site_and_shell,
            unknown_dependencies,
            unknown_programs,
        )
        from xtl.jobs.exceptions import DependencyError

        if not settings.dependencies.check:
            return

        required = parse_requirements(requirements)
        # One line per problem, e.g. `module atsas/9.9 not found (required for atsas)`, and what each check printed
        problems = [
            *(
                f'unknown dependency {name} (not in the [dependencies] of xtl.toml)'
                for name in unknown_dependencies(required)
            ),
            *(f'unknown program {name} (not provided by the dependency)' for name in unknown_programs(requirements)),
        ]
        only_missing = not problems  # else some couldn't be checked, and may well be there
        details: list[tuple[str, str]] = []
        # Where and how each dependency is checked, shown while it runs and kept only if a dependency is missing
        checked: list[str] = []
        for name, programs in ((name, some) for name, some in required.items() if name in settings.dependencies):
            try:
                site, shell = select_site_and_shell([name])
            except (DependencyError, ValueError) as error:
                problems.append(f'{name} could not be checked: {error}')
                only_missing = False
                continue
            setup = describe_setup(settings.dependencies.get(name), site)
            checked.append(
                f'Checking dependency: [muted]{name} ({type(site).__name__}, {shell.name}, {escape(setup)})[/]'
            )
            # The log always has it, already now in case the check hangs
            self._log((checked[-1],), {})
            with self.status(checked[-1]):
                for check in site.check_dependencies([name], shell=shell):
                    if programs is not None:
                        check = check.for_programs(programs)
                    problems.extend(check.problems())
                    only_missing = only_missing and not check.error
                    if not check.found and check.details:
                        details.append((f'{name} ({type(site).__name__}, {shell.name})', check.details))

        if not problems:
            self._log(('Found all dependencies',), {})
            return
        with self.dont_log():
            for line in checked:
                self.print(line, highlight=False, stderr=True)
        common = [
            *([f'path {settings.dependencies.path}'] if settings.dependencies.path is not None else []),
            *([f'modules {", ".join(settings.dependencies.modules)}'] if settings.dependencies.modules else []),
        ]
        if checked and common:
            self.print(f'Set up for every job: [muted]{escape("; ".join(common))}[/]', highlight=False, stderr=True)
        title = 'Missing dependencies:' if only_missing else 'Problems with dependencies:'
        self.print(f'[bold]{title}[/]', style='error', stderr=True)
        for problem in problems:
            self.print(f'- {escape(problem)}', style='error', highlight=False, stderr=True)
        if self.verbose >= 1:
            for label, text in details:
                self.print(f'What the check of {label} printed:', style='secondary', highlight=False, stderr=True)
                self.print(escape(text), style='muted', highlight=False, stderr=True)
        elif details:
            self.print('Run with -v to see what the checks printed.', highlight=False, stderr=True)
        # Only a command with the flags for jobs has these two
        flags = ', or use --compute-site/--modules' if self._has_job_options else ''
        self.print(f'Check [b]dependencies[/] in xtl.toml (xtl.config where, xtl.config deps){flags}.', stderr=True)

        import typer

        raise typer.Exit(ExitCode.REQUIREMENTS)

    def get_pool(
        self,
        pool_type: Optional['PoolType'] = None,
        max_jobs: int = 1,
        *,
        title: str = 'Job logs',
        label: str = 'Running',
        print_job_errors: bool = True,
        report_jobs: bool = False,
    ) -> 'LivePool':
        """
        Get a pool for job execution which redirects job logs and status updates to a transient Live view on the
        console. Pools that run at the same time share it: it has the latest messages of all, and a progress bar for
        each.

        :param pool_type: Type of pool to use.
        :param max_jobs: Max number of jobs to run concurrently in the pool.
        :param title: The title of the panel with the messages. Pools that share it have that of the first.
        :param label: What this pool does, *e.g.* ``'Merging'``: written at its progress bar and, if several pools share
            the panel, before its messages and at its number of failed jobs. The default one is only at the bar.
        :param print_job_errors: Whether to say that jobs have failed, and where their errors are, once the live view is
            closed. The errors themselves are only printed if the command has no log.
        :param report_jobs: Whether to print how each job ended, with its error if it failed, and how many ended in
            which way. This goes to stdout, as the output of the command.
        """
        from xtl.tui.pools.live_pool import LivePool

        return LivePool(
            pool_type=pool_type,
            max_jobs=max_jobs,
            console=self,
            title=title,
            label=label,
            print_job_errors=print_job_errors,
            report_jobs=report_jobs,
        )

    @cached_property
    def run_list(self) -> 'RunList':
        """The list of the recorded runs of the command, which its pools add to."""
        from xtl.tui.pools.runs import RunList

        return RunList(self)

    def print_traceback(self, exception: Exception, *, message: str | None = None, stderr: bool = False) -> None:
        """
        Print an error: only its message, with ``-v`` its traceback, or with ``--debug`` that of rich, with the values
        of the variables.

        :param exception: The error.
        :param message: A line to print after it.
        :param stderr: Whether to print to stderr.
        """
        if self.debug:
            # Rich traceback
            try:
                raise exception
            except Exception:
                self._get_output(stderr).print_exception(show_locals=True)
        elif self.verbose:
            # Standard traceback
            import traceback

            lines = traceback.format_exception(type(exception), exception, exception.__traceback__)
            self.print(''.join(lines).rstrip('\n'), style='error', stderr=stderr)
        else:
            # Only exception message
            self.print(f'{exception}', style='error', stderr=stderr)
        if message:
            self.print(f'{message}', style='error', stderr=stderr)
