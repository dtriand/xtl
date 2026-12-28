"""
The console that commands print to, ask with, and run their jobs from.
"""

import sys
from typing import Any, Iterable, Optional, TYPE_CHECKING

import rich.console

if TYPE_CHECKING:
    from xtl.jobs.pools import PoolType
    from xtl.cli.utilities.common import JobOptions
    from xtl.tui.live_pool import LivePool


class ConsoleIO(rich.console.Console):
    def __init__(
        self,
        *args: Any,
        verbose: int = 0,
        debug: bool = False,
        assume_yes: bool = False,
        **kwargs: Any,
    ):
        """
        A console for the commands, with the options that they share.

        :param args: Arguments of :class:`rich.console.Console`.
        :param verbose: How much to print, the number of ``-v`` flags.
        :param debug: Whether to print debug information, the ``--debug`` flag.
        :param assume_yes: Whether to go on without asking, the ``--yes`` flag (see :meth:`confirm_or_exit`).
        :param kwargs: Keyword arguments of :class:`rich.console.Console`, *e.g.* ``stderr=True``.
        """
        super().__init__(*args, **kwargs)
        self.verbose = verbose
        self.debug = debug
        self.assume_yes = assume_yes

    def confirm(self, question: str, **kwargs: Any) -> bool:
        """
        Ask a question with yes or no as the answer, whatever ``assume_yes`` is (see :meth:`confirm_or_exit`).

        :param question: The question.
        :param kwargs: Other arguments of ``rich.prompt.Confirm.ask()``, *e.g.* ``default=False``.
        :return: Whether the answer was yes.
        """
        import rich.prompt

        return rich.prompt.Confirm.ask(question, console=self, **kwargs)

    def confirm_or_exit(self, question: str, *, assume_yes: bool | None = None) -> None:
        """
        Ask whether to go on, for commands with a ``--yes`` flag; the default answer is no.

        :param question: The question.
        :param assume_yes: Go on without asking (default: the console's ``assume_yes``).
        :raises typer.Exit: If the terminal isn't interactive, e.g. in a batch job.
        :raises typer.Abort: If the answer is no.
        """
        import typer

        if self.assume_yes if assume_yes is None else assume_yes:
            return
        if not sys.stdin.isatty():
            self.print_plain('Not an interactive terminal: use --yes to go on without being asked', style='red')
            raise typer.Exit(code=1)
        if not self.confirm(question, default=False):
            raise typer.Abort()

    def print_plain(self, text: str, style: str | None = None) -> None:
        """
        Print text as it is, e.g. with paths or messages of errors: brackets aren't markup, nothing is highlighted,
        and long lines aren't folded, so that a path can be copied.

        :param text: The text.
        :param style: The style of all of the text.
        """
        self.print(text, style=style, markup=False, highlight=False, soft_wrap=True)

    @property
    def is_live(self) -> bool:
        """Whether a live display (e.g. a :class:`~xtl.tui.live_pool.LivePool`'s) is running on the console."""
        # NB: rich keeps the running displays in a stack (nested ones render inside the outer)
        return bool(getattr(self, '_live_stack', None))

    def apply_job_options(self, options: 'JobOptions') -> None:
        """
        Update job related options globally and report the settings used, with ``-v``.

        :param options: Job options overrides.
        """
        from xtl import settings
        from xtl.cli.utilities.decorators import CLI_DEPENDENCIES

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
            from xtl_core.system.compatibility import OS_POSIX

            self.print(f'Using compute site: [dim]{options.compute_site}[/]', highlight=False)
            if options.permissions.update and OS_POSIX:
                self.print(
                    f'Updating permissions to: [dim]'
                    f'{options.permissions.files.octal[2:]} (files), '
                    f'{options.permissions.directories.octal[2:]} (directories)',
                    highlight=False,
                )
            # The modules of the command's dependencies (see `requires`)
            dependencies = {name: settings.dependencies.get(name).modules for name in sorted(CLI_DEPENDENCIES.get())}
            if options.compute_site == 'modules' and (settings.dependencies.modules or any(dependencies.values())):
                self.print('Using modules: ', highlight=False)
                if settings.dependencies.modules:
                    self.print(f'- all jobs: [dim]{", ".join(settings.dependencies.modules)}[/dim]', highlight=False)
                for dep, modules in dependencies.items():
                    if modules:
                        self.print(f'- {dep}: [dim]{", ".join(modules)}[/dim]', highlight=False)

    def check_dependencies(self, dependencies: Optional[Iterable[str]] = None) -> None:
        """
        Check that the command's dependencies can be found, once, before it starts any jobs: each with the compute
        site and shell that a job needing it would use (see :func:`~xtl.jobs.dependencies.select_site_and_shell`).
        The outcome is remembered in the settings, so pools and jobs don't check again. Call it after
        :meth:`apply_job_options`, which may change the compute site and modules. Nothing is checked if
        ``settings.dependencies.check`` is off.

        While a dependency is checked, a transient line says where and how (site, shell, modules or path). If a
        dependency is missing, these lines stay, followed by what is missing (and what the check printed, with
        ``-v``), and it exits with code 1.

        :param dependencies: Names of dependencies (default: those the command declares with
            :func:`~xtl.cli.utilities.decorators.requires`).
        :raises typer.Exit: If a dependency is missing.
        """
        from rich.markup import escape

        from xtl import settings
        from xtl.cli.utilities.decorators import CLI_DEPENDENCIES
        from xtl.jobs.dependencies import describe_setup, select_site_and_shell, unknown_dependencies
        from xtl.jobs.exceptions import DependencyError

        names = tuple(dependencies) if dependencies is not None else CLI_DEPENDENCIES.get()
        if not names or not settings.dependencies.check:
            return

        # One line per problem, e.g. `module atsas/9.9 not found (required for atsas)`, and what each check printed
        problems = [
            f'unknown dependency {name} (not in the [dependencies] of xtl.toml)' for name in unknown_dependencies(names)
        ]
        details: list[tuple[str, str]] = []
        # Where and how each dependency is checked, shown while it runs and kept only if a dependency is missing
        checked: list[str] = []
        for name in (name for name in names if name in settings.dependencies):
            try:
                site, shell = select_site_and_shell([name])
            except (DependencyError, ValueError) as error:
                problems.append(f'{name} could not be checked: {error}')
                continue
            setup = describe_setup(settings.dependencies.get(name), site)
            checked.append(
                f'Checking dependency: [dim]{name} ({type(site).__name__}, {shell.name}, {escape(setup)})[/]'
            )
            with self.status(checked[-1]):
                for check in site.check_dependencies([name], shell=shell):
                    problems.extend(check.problems())
                    if not check.found and check.details:
                        details.append((f'{name} ({type(site).__name__}, {shell.name})', check.details))

        if not problems:
            return
        for line in checked:
            self.print(line, highlight=False)
        common = [
            *([f'path {settings.dependencies.path}'] if settings.dependencies.path is not None else []),
            *([f'modules {", ".join(settings.dependencies.modules)}'] if settings.dependencies.modules else []),
        ]
        if checked and common:
            self.print(f'Set up for every job: [dim]{escape("; ".join(common))}[/]', highlight=False)
        self.print('Missing dependencies:', style='bold red')
        for problem in problems:
            self.print(f'- {escape(problem)}', style='red', highlight=False)
        if self.verbose >= 1:
            for label, text in details:
                self.print(f'What the check of {label} printed:', style='bold', highlight=False)
                self.print(escape(text), style='dim', highlight=False)
        elif details:
            self.print('Run with -v to see what the checks printed.', highlight=False)
        self.print(
            'Check [b]dependencies[/] in xtl.toml (xtl.config where, xtl.config deps), or use --compute-site/--modules.'
        )

        import typer

        raise typer.Exit(code=1)

    def get_pool(
        self,
        pool_type: Optional['PoolType'] = None,
        max_jobs: int = 1,
        *,
        title: str = 'Job logs',
        print_job_errors: bool = True,
    ) -> 'LivePool':
        """
        Get a pool for job execution which redirects job logs and status updates to a transient Live view on the
        console.

        :param pool_type: Type of pool to use.
        :param max_jobs: Max number of jobs to run concurrently in the pool.
        :param title: The title of the panel with the jobs' logs.
        :param print_job_errors: Whether to print the errors of failed jobs once the pool has exited.
        """
        from xtl.tui.live_pool import LivePool

        return LivePool(
            pool_type=pool_type,
            max_jobs=max_jobs,
            console=self,
            title=title,
            print_job_errors=print_job_errors,
        )

    def print_traceback(self, exception: Exception, *, message: str | None = None) -> None:
        """
        Print an error: only its message, with ``-v`` its traceback, or with ``--debug`` that of rich, with the values
        of the variables.

        :param exception: The error.
        :param message: A line to print after it.
        """
        if self.debug:
            # Rich traceback
            try:
                raise exception
            except Exception:
                self.print_exception(show_locals=True)
        elif self.verbose:
            # Standard traceback
            import traceback

            for line in traceback.format_exception(type(exception), exception, exception.__traceback__):
                self.print(line, style='red')
        else:
            # Only exception message
            self.print(f'{exception}', style='red')
        if message:
            self.print(f'{message}', style='red')
