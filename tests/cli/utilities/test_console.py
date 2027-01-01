import asyncio
from datetime import datetime
import subprocess
import sys

import pytest
from rich.color import ColorSystem
import typer
from typer.testing import CliRunner

from tests.cli.helpers import invoke
from tests.jobs.helpers import Failing, Talker
from xtl import settings
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.decorators import BadHookError, attach_hook, typer_async
from xtl.config.settings import XTLSettings
from xtl.jobs.exceptions import DependencyError
from xtl.shared.cli import Caller, ExitCode
from xtl.shared.cli.logging import CommandLog
from xtl.tui import console as console_module
from xtl.tui.styles import XTL
from xtl.tui.console import ConsoleIO


@pytest.fixture
def restore_settings():
    """Put back the settings that a command changes."""
    before = settings.to_dict()
    yield
    settings.update_from(XTLSettings.from_dict(before))


@pytest.fixture
def on_windows(monkeypatch):
    systems = {name: system._replace(is_current=name == 'windows') for name, system in console_module.SYSTEMS.items()}
    monkeypatch.setattr(console_module, 'SYSTEMS', systems)


@pytest.fixture
def checked(monkeypatch) -> list[tuple[str, ...]]:
    """The programs that were checked; none is really looked for."""
    names = []
    monkeypatch.setattr(ConsoleIO, 'check_dependencies', lambda console: names.append(console.requires))
    return names


def order_in(text: str, *parts: str) -> list[str]:
    """The parts in the order that they appear in the text."""
    assert all(part in text for part in parts), text
    return sorted(parts, key=text.index)


def get_sizes(width: int = typer.Option(1, '--width'), height: int = typer.Option(2, '--height')) -> tuple[int, int]:
    return width, height


class TestAttachConsole:
    @staticmethod
    def app(**kwargs) -> typer.Typer:
        app = typer.Typer()

        @app.command()
        @attach_console(**kwargs)
        def show(*, console: ConsoleIO):
            print(type(console).__name__, console.verbose, console.debug, console.assume_yes, console.stderr)

        return app

    def test_flags(self):
        app = self.app()
        assert invoke(app) == (0, 'ConsoleIO 0 False False False\n')
        assert invoke(app, '-vv', '--debug') == (0, 'Log: (none)\nConsoleIO 2 True False False\n')
        # Only for commands that ask for it
        assert '--yes' not in invoke(app, '--help').output
        assert invoke(app, '--yes').exit_code == 2

    def test_without_verbose(self):
        app = self.app(verbose=False)
        assert invoke(app) == (0, 'ConsoleIO 0 False False False\n')
        assert invoke(app, '--verbose').exit_code == 2
        # On every command
        assert invoke(app, '--debug') == (0, 'Log: (none)\nConsoleIO 0 True False False\n')

    def test_debug_says_where_the_log_is(self, monkeypatch, tmp_path):
        monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(tmp_path / 'state'))
        config = tmp_path / 'xtl.toml'
        config.write_text('')
        monkeypatch.setenv('XTL_CONFIG', str(config))
        app = typer.Typer()

        @app.command()
        @attach_console()
        def show(*, console: ConsoleIO):
            console.print('done')

        with CommandLog(Caller('xtl.test'), ['--debug'], datetime.now().astimezone()) as log:
            # Not with what other programs may read
            run = CliRunner().invoke(app, ['--debug'])
            assert (run.stdout, run.stderr) == ('done\n', f'Log: {log.path}\n')
            assert CliRunner().invoke(app, []).stderr == ''
        content = log.path.read_text(encoding='utf-8')
        assert 'done\n' in content and 'Log:' not in content

        config.write_text('[cli]\ncmd_logs = false')
        run = CliRunner().invoke(app, ['--debug'])
        assert (run.stdout, run.stderr) == ('done\n', 'Log: (disabled in xtl.toml)\n')

    def test_yes_flag(self):
        app = self.app(yes=True)
        assert invoke(app, '-v') == (0, 'ConsoleIO 1 False False False\n')
        assert invoke(app, '-v', '--yes') == invoke(app, '-v', '-y') == (0, 'ConsoleIO 1 False True False\n')
        assert 'Confirm all prompts automatically' in invoke(app, '--help').output

    def test_other_arguments_of_the_console(self):
        assert invoke(self.app(stderr=True)) == (0, 'ConsoleIO 0 False False True\n')
        assert invoke(self.app(stderr=True, yes=True), '-y') == (0, 'ConsoleIO 0 False True True\n')

    @pytest.mark.parametrize(
        'text, colors, striped, fancy',
        [
            ('', 'standard', True, True),
            ('[cli.format]\nrich = false', None, True, True),
            ('[cli.format]\nstriped_tables = false', 'standard', False, True),
            ('[cli.format]\nfancy_progress = false', 'standard', True, False),
            ('[cli', 'standard', True, True),
        ],
    )
    def test_format_of_the_config_file(self, monkeypatch, tmp_path, text, colors, striped, fancy):
        file = tmp_path / 'xtl.toml'
        file.write_text(text)
        monkeypatch.setenv('XTL_CONFIG', str(file))
        monkeypatch.setattr('rich.console.Console._detect_color_system', lambda console: ColorSystem.STANDARD)
        app = typer.Typer()

        @app.command()
        @attach_console()
        def show(*, console: ConsoleIO):
            colors = console.color_system, console._stderr_console.color_system
            print(*colors, console.striped_tables, console.fancy_progress)

        assert invoke(app) == (0, f'{colors} {colors} {striped} {fancy}\n')

    @pytest.mark.parametrize(
        'text, color',
        [
            ('', 'red'),
            ('[cli.terminal]\ntheme = "light"', 'red'),
            ('[cli.terminal]\nstyle = "xtl"', XTL['dark'].error),
            ('[cli.terminal]\nstyle = "xtl"\ntheme = "light"', XTL['light'].error),
            ('[cli.terminal]\nstyle = "xtl"\n[cli.format]\nrich = false', 'red'),
        ],
    )
    def test_styles_of_the_config_file(self, monkeypatch, tmp_path, text, color):
        file = tmp_path / 'xtl.toml'
        file.write_text(text)
        monkeypatch.setenv('XTL_CONFIG', str(file))
        for name in ('COLORFGBG', 'XTL_CLI_THEME'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr('rich.console.Console._detect_color_system', lambda console: ColorSystem.TRUECOLOR)
        app = typer.Typer()

        @app.command()
        @attach_console()
        def show(*, console: ConsoleIO):
            print(*(output.get_style('error').color.name for output in (console, console._stderr_console)))

        assert invoke(app) == (0, f'{color} {color}\n')

    def test_jobs_need_the_verbose_flag(self):
        with pytest.raises(ValueError, match='needs the flag --verbose'):
            attach_console(jobs=True, verbose=False)

    def test_job_flags_are_in_the_settings(self, restore_settings):
        app = typer.Typer()

        @app.command()
        @attach_console(jobs=True)
        def show(*, console: ConsoleIO):
            print(settings.jobs.keep_temp)

        assert invoke(app, '--keep-temp') == (0, 'True\n')
        assert invoke(app, '--delete-temp') == (0, 'False\n')
        assert invoke(self.app(), '--keep-temp').exit_code == 2

    @pytest.mark.parametrize(
        'decorators',
        [
            [attach_console()],
            [attach_console(), typer_async],
            # With another hook in between, or around it
            [attach_console(), attach_hook(get_sizes, hook_output='sizes')],
            [attach_hook(get_sizes, hook_output='sizes'), attach_console()],
        ],
        ids=['alone', 'typer_async', 'hook inside', 'hook outside'],
    )
    def test_async_command(self, decorators):
        async def show(name: str = typer.Option('a', '--name'), *, sizes: tuple = (), console: ConsoleIO):
            await asyncio.sleep(0)
            print(name, console.verbose)

        if len(decorators) == 1 or typer_async in decorators:
            show = attach_hook(get_sizes, hook_output='sizes')(show)
        for decorator in reversed(decorators):
            show = decorator(show)
        app = typer.Typer()
        app.command()(show)
        assert invoke(app, '--name', 'b', '-v', '--width', 3) == (0, 'b 1\n')

    def test_a_light_command_does_not_load_the_settings(self):
        """They take most of the time that a command needs to start."""
        code = (
            'import sys, typer\n'
            'from xtl.cli.utilities.console import attach_console\n'
            'app = typer.Typer()\n'
            '@app.command()\n'
            '@attach_console(yes=True, systems=["linux", "macos", "windows"])\n'
            # Not pydantic, which newer versions of typer load themselves
            'def show(*, console): print([m for m in ("xtl.config.settings", "asyncio") if m in sys.modules])\n'
            'app()'
        )
        run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        assert run.stdout == '[]\n', run.stderr

    def test_order_of_the_help(self):
        """Its flags come after all others, wherever the decorator is."""
        width = typer.Option(1, '--width', rich_help_panel='Sizes')

        def get_width(width: int = width) -> int:
            return width

        console = attach_console(yes=True, jobs=True)
        other = attach_hook(get_width, hook_output='size')
        for decorators in ((console, other), (other, console)):

            def show(name: str = typer.Option('a', '--name'), *, size: int, console: ConsoleIO): ...

            for decorator in decorators:
                show = decorator(show)
            app = typer.Typer()
            app.command()(show)
            output = invoke(app, '--help').output
            groups = ['Options', 'Sizes', 'Job execution', 'Debugging']
            assert order_in(output, *(f' {group} ─' for group in groups)) == [f' {group} ─' for group in groups]
            flags = ['--name', '--yes', '--width', '--compute-site', '--verbose', '--debug']
            assert order_in(output, *flags) == flags

    def test_programs(self, checked, restore_settings):
        app = self.app(requires=['atsas', 'easybragg', 'atsas'])
        assert invoke(app).exit_code == 0
        assert invoke(self.app(requires='atsas')).exit_code == 0
        some = self.app(jobs=True, requires=['autoproc:process', 'autoproc:aP_wf_process', 'atsas'])
        assert invoke(some, '-v').exit_code == 0
        assert checked == [
            ('atsas', 'easybragg'),
            ('atsas',),
            ('autoproc:process', 'autoproc:aP_wf_process', 'atsas'),
        ]
        # For the table of the docs, without the programs
        assert app.registered_commands[0].callback.dependencies == ('atsas', 'easybragg')
        assert some.registered_commands[0].callback.dependencies == ('autoproc', 'atsas')

    def test_system(self, on_windows, checked):
        assert invoke(self.app(systems=['linux', 'windows'])).exit_code == 0
        checked.clear()
        run = invoke(self.app(systems=['linux', 'macos'], requires=['atsas']))
        assert run == (ExitCode.REQUIREMENTS, 'This only runs on Linux and macOS, not on Windows\n')
        # The programs aren't looked for on a wrong system
        assert checked == []

    def test_checks_left_to_the_command(self, on_windows, checked):
        app = typer.Typer()

        @app.command()
        @attach_console(requires=['atsas'], systems=['linux'], check=False)
        def show(dry: bool = typer.Option(False, '--dry'), *, console: ConsoleIO):
            if not dry:
                console.check_requirements()
            print('done')

        assert invoke(app, '--dry') == (0, 'done\n')
        assert invoke(app) == (ExitCode.REQUIREMENTS, 'This only runs on Linux, not on Windows\n')

    @pytest.mark.parametrize(
        'switched_on, failed, ending, expected',
        [
            (False, 1, None, 0),
            (True, 0, None, 0),
            (True, 1, None, ExitCode.JOB_FAILED),
            (True, 1, 0, ExitCode.JOB_FAILED),
            # What the command says comes first
            (True, 1, ExitCode.OUTPUT, ExitCode.OUTPUT),
        ],
    )
    def test_failed_jobs(self, monkeypatch, restore_settings, switched_on, failed, ending, expected):
        monkeypatch.setattr(settings.cli, 'job_failure_code', switched_on)
        app = typer.Typer()

        @app.command()
        @attach_console(jobs=True)
        async def run(*, console: ConsoleIO):
            async with console.get_pool('async', print_job_errors=False) as pool:
                pool.submit(Talker, job_ids=['a'])
                pool.submit(Failing, configs=[None] * failed)
                await pool.launch()
            if ending is not None:
                raise typer.Exit(ending)

        assert invoke(app).exit_code == expected

    @pytest.mark.parametrize('switched_on', [False, True])
    def test_jobs_with_a_missing_dependency(self, monkeypatch, restore_settings, switched_on):
        # One that the command doesn't name in `requires`, so it only shows when the jobs are launched
        def is_missing(*args, **kwargs):
            raise DependencyError('not found', dependencies=('atsas',))

        monkeypatch.setattr('xtl.jobs.pools.base.ensure_dependencies', is_missing)
        monkeypatch.setattr(Failing, '_dependencies', frozenset({'atsas'}))
        monkeypatch.setattr(settings.dependencies, 'check', True)
        monkeypatch.setattr(settings.cli, 'job_failure_code', switched_on)
        app = typer.Typer()

        @app.command()
        @attach_console(jobs=True)
        async def run(*, console: ConsoleIO):
            async with console.get_pool('async') as pool:
                pool.submit(Talker, job_ids=['a'])
                pool.submit(Failing, job_ids=['b'])
                await pool.launch()

        assert invoke(app).exit_code == ExitCode.REQUIREMENTS

    def test_unknown_names(self):
        with pytest.raises(ValueError, match='Unknown dependencies: nope'):
            attach_console(requires=['atsas', 'nope'])
        with pytest.raises(ValueError, match='Unknown programs: atsas:nope'):
            attach_console(requires=['atsas:datcmp', 'atsas:nope'])
        with pytest.raises(ValueError, match='Unknown systems: beos'):
            attach_console(systems=['linux', 'beos'])

    def test_command_without_the_argument(self):
        with pytest.raises(BadHookError, match='needs an argument `console`'):

            @attach_console()
            def show(): ...

    def test_caller(self):
        def show(*, console: ConsoleIO):
            print(console.caller, console.caller.command, console.state_dir.name)

        app, plot, single = typer.Typer(name='tool'), typer.Typer(name='plot'), typer.Typer()
        unnamed = typer.Typer()
        for parent, name in ((plot, '2d'), (plot, '3d'), (unnamed, 'show'), (single, 'tool')):
            parent.command(name)(attach_console()(show))
        app.add_typer(plot)
        app.add_typer(unnamed)
        assert invoke(app, 'plot', '2d') == (0, "tool plot 2d ('plot', '2d') tool\n")
        assert invoke(app, 'show', '-v') == (0, "tool show ('show',) tool\n")
        # The program is the command
        assert invoke(single) == (0, 'tool () tool\n')

    def test_called_as_a_function(self):
        @attach_console()
        def show(*, console: ConsoleIO):
            return console.caller

        assert show() is None

    def test_command_with_a_context(self):
        # Typer fills in only one of them
        with pytest.raises(BadHookError, match="can't have an argument for `typer.Context`"):

            @attach_console()
            def show(context: typer.Context, *, console: ConsoleIO): ...
