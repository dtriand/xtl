"""
The logs of commands: what was typed, where, what it printed, how it ended. A program's
:class:`~xtl.cli.utilities.scripts.Script` opens one for each command, unless ``cli.cmd_logs`` is off in ``xtl.toml``, and the
rest of the CLI finds it with :func:`current_log`: the consoles add what they print (see
:class:`~xtl.tui.console.LoggedConsole`), and the pools the messages of their jobs. Whatever goes wrong with a log, the
command goes on.

Every command imports this module, so it must not import anything that takes long to load, such as ``xtl.settings``.
"""

from collections.abc import Sequence
import contextlib
from datetime import datetime
import os
from pathlib import Path
import re
import sys
import threading
from types import TracebackType
from typing import TYPE_CHECKING, Any, TextIO

from xtl.config.files import ConfigFileInfo, get_active, get_flag, read_values
from xtl.shared import environment
from xtl.shared.cli import Caller
from xtl.shared.directories import XTL_STATE_DIR
from xtl_core.system.environment import EnvVar
from xtl_core.system.os import get_os_info, get_username
from xtl_core.utils.paths import keep_latest
from xtl_core.utils.strings import format_duration

if TYPE_CHECKING:
    from xtl.config.settings import XTLSettings

MAX_LOGS = 100
"""How many logs of each command are kept"""

LAST_LOG = 'last'
"""The file in the state directory with the path of the log of the command that was started last"""

_current: 'CommandLog | None' = None


def current_log() -> 'CommandLog | None':
    """
    The log of the command that is running, or None if it has none.
    """
    return _current


def logs_enabled(values: dict[str, Any]) -> bool:
    """
    Whether commands write logs (:attr:`~xtl.config.settings.CLISettings.cmd_logs`). The logs of their jobs have a
    setting of their own, :attr:`~xtl.config.settings.CLISettings.job_logs`.

    :param values: The values in the config file, from :func:`~xtl.config.files.read_values`.
    """

    def cmd_logs(settings: 'XTLSettings') -> bool:
        return settings.cli.cmd_logs

    return get_flag(values, cmd_logs, default=True)


def get_run_name(caller: Caller, started: datetime, number: int = 1) -> str:
    """
    What the names of all files of a run start with, *e.g.* ``xtl.saxs_subtract_20260131-154500``, so that they are next
    to each other.

    :param caller: What called the command.
    :param started: When it started.
    :param number: Which of the runs that started in the same second it is. From the second on, it is in the name.
    """
    name = f'{caller.slug}_{started:%Y%m%d-%H%M%S}'
    return f'{name}_{number}' if number > 1 else name


class CommandLog:
    """
    The log of one run of a command, written as the command goes, so that it survives a crash. It starts with
    what was typed, after a ``$``; other lines of the log itself start with ``#``. Without a last line that says how the command ended, it was killed.

    It can be written to like a file, *e.g.* by rich or a :class:`logging.StreamHandler`, from any thread. Only the
    process that opened it writes to it, not the ones it started.

    .. code-block:: python

        with CommandLog(Caller('xtl.saxs', ('subtract',)), sys.argv[1:], started) as log:
            log.exit_code = run()
    """

    def __init__(self, caller: Caller, args: Sequence[str], started: datetime, *, becomes_last: bool = True):
        """
        :param caller: What called the command.
        :param args: What was typed after the program.
        :param started: When the program started, with its time zone.
        :param becomes_last: Whether :data:`LAST_LOG` has the path of this log from now on.
        """
        self._becomes_last = becomes_last
        self.caller = caller
        self.args = list(args)
        self.started = started
        self.number = 1
        """Which of the runs of the command that started in the same second it is"""

        self.path: Path | None = None
        """The log file, or None if there is none"""

        self.exit_code: int = 0
        """How the command ended, unless it raises something"""

        self.stopped: str | None = None
        """Why the command ended early, if that isn't an error of it"""

        self._file: TextIO | None = None
        self._config: ConfigFileInfo | None = None
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._ending = ''  # what the log ends with now, to have one empty line before the footer

    @property
    def run_name(self) -> str:
        """What the names of all files of the run start with (see :func:`get_run_name`)."""
        return get_run_name(self.caller, self.started, self.number)

    def show_command(self, *flags: str) -> str:
        """
        The command that shows this log, to be copied into a shell.

        :param flags: Flags of ``xtl.admin logs show``, *e.g.* ``'--errors'``.
        """
        return _quote(['xtl.admin', 'logs', 'show', str(self.path), *flags])

    def write(self, text: str) -> None:
        """
        Add text to the log. Without a log, nothing happens.

        :param text: The text, with its line breaks.
        """
        # A forked process has a copy of the log
        if self._file is None or not text or os.getpid() != self._pid:
            return
        try:
            with self._lock:
                self._file.write(text)
                self._file.flush()
                self._ending = (self._ending + text)[-2:]
        except OSError as e:
            # e.g. the disk is full
            self._file = None
            self._warn(e)

    def flush(self) -> None:
        """Nothing to do, since :meth:`write` does it; files are expected to have it."""

    def __enter__(self) -> 'CommandLog':
        global _current
        try:
            self._config = get_active()
            values, problem = {}, None
            if self._config is not None:
                try:
                    values = read_values(self._config.path)
                except (OSError, ValueError) as e:
                    problem = str(e)
            if logs_enabled(values):
                self._open()
                self.write(self._header(problem))
                _current = self
                self._clean_up()
        except Exception as e:
            self._warn(e)
        return self

    def __exit__(
        self, error_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        global _current
        _current = None
        if self._file is None:
            return
        try:
            self.write(self._footer(error))
            self._file.close()
        except Exception as e:
            self._warn(e)

    @staticmethod
    def _warn(error: Exception) -> None:
        with contextlib.suppress(OSError):  # nobody reads stderr anymore
            print(
                f'Could not write the log of this command: {error}\n'
                'To switch these logs off, set `cmd_logs = false` under `[cli]` in xtl.toml.',
                file=sys.stderr,
            )

    def _open(self) -> None:
        directory = XTL_STATE_DIR.subdir(self.caller.program)
        directory.mkdir(parents=True, exist_ok=True)
        while True:
            path = directory / f'{self.run_name}.log'
            try:
                # Fails if another run that started in the same second has it. Only the user can read it
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                break
            except FileExistsError:
                self.number += 1
        # Arguments may have bytes that aren't text
        self._file = open(descriptor, 'w', encoding='utf-8', errors='backslashreplace')
        self.path = path

    def _clean_up(self) -> None:
        """
        Make this the last log, and delete the oldest ones of the command.
        """
        assert self.path is not None
        if self._becomes_last:
            # In one step, so that it's never half-written
            new = XTL_STATE_DIR.subdir(f'{LAST_LOG}.{os.getpid()}')
            try:
                new.write_text(f'{self.path}\n', encoding='utf-8')
                new.replace(XTL_STATE_DIR.subdir(LAST_LOG))
            except OSError:
                # e.g. on Windows, while another program reads it
                new.unlink(missing_ok=True)

        # With the time, since `process_*` would also find the logs of `process_wf`
        pattern = re.compile(rf'{re.escape(self.caller.slug)}_\d{{8}}-\d{{6}}(_\d+)?\.log')
        keep_latest((path for path in self.path.parent.iterdir() if pattern.fullmatch(path.name)), MAX_LOGS)

    def _header(self, config_problem: str | None) -> str:
        """
        What was typed, and where it runs.

        :param config_problem: Why the config file can't be read, if so.
        """
        import platform
        import socket

        from xtl import __version__

        username = get_username()
        user = f'{username}@' if username else ''
        if self._config is None:
            config = ['none, default settings used']
        elif config_problem is None:
            config = [f'{self._config.path} ({self._config.name})']
        else:
            config = [
                f'{self._config.path} ({self._config.name}) could not be read, default settings used',
                config_problem,
            ]
        ours = [variable.name for variable in vars(environment).values() if isinstance(variable, EnvVar)]
        variables = [
            f'{name}={os.environ[name]}' for name in (*ours, *environment.LOGGED_VARIABLES) if name in os.environ
        ]

        lines = [
            *_prompt(_quote([self.caller.program, *self.args])),
            '',
            *_field('Started', [f'{self.started:%Y-%m-%d %H:%M:%S} {_utc_offset(self.started)}']),
            *_field('Directory', [str(Path.cwd())]),
            # Not `platform.node()`, which takes ~50 ms on Windows
            *_field('Host', [f'{user}{socket.gethostname()} ({get_os_info()}), process {os.getpid()}']),
            *_field('xtl', [f'{__version__}, Python {platform.python_version()} in {sys.prefix}']),
            *_field('Config', config),
            *_field('Environment', variables),
        ]
        return '\n'.join(lines) + '\n\n'

    def _footer(self, error: BaseException | None) -> str:
        """
        How the command ended.

        :param error: What it raised, if anything.
        """
        # An empty line before it, unless there is one
        text = '\n' * (2 - len(self._ending) + len(self._ending.rstrip('\n')))
        if isinstance(error, SystemExit):
            # As Python does: a message is printed, and the code is 1
            self.exit_code = error.code if isinstance(error.code, int) else int(error.code is not None)
        elif error is not None:
            import traceback

            text += ''.join(traceback.format_exception(type(error), error, error.__traceback__)) + '\n'
            self.exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1

        duration = format_duration((datetime.now().astimezone() - self.started).total_seconds())
        finished = f'{datetime.now():%Y-%m-%d %H:%M:%S} ({duration}), exit code {self.exit_code}'
        lines = [
            *_field('Settings', self._settings_problems()),
            *_field('Stopped', [self.stopped] if self.stopped else []),
            *_field('Finished', [finished]),
        ]
        return text + '\n'.join(lines) + '\n'

    def _settings_problems(self) -> list[str]:
        """
        What was wrong with the settings, which is only known once they were loaded. If they weren't, it didn't matter.
        """
        import xtl

        settings: Any = vars(xtl).get('settings')
        if settings is None:
            return []
        if settings.source is None and self._config is not None:
            errors, _ = settings.check_file(self._config.path)
            return [f'default ones used, since {self._config.path} is not valid', *errors] if errors else []
        return settings.check()


def _quote(words: list[str]) -> str:
    """The words as they can be typed in a shell of this system."""
    if os.name == 'nt':
        import subprocess

        return subprocess.list2cmdline(words)
    import shlex

    return shlex.join(words)


def _prompt(command: str) -> list[str]:
    """The lines of a command as in a shell: after ``$``, and ``>`` if an argument has line breaks."""
    return [f'{">" if i else "$"} {line}'.rstrip() for i, line in enumerate(command.splitlines())]


def _field(name: str, values: Sequence[str]) -> list[str]:
    """Lines with a name and its values below each other; none without values."""
    lines = [line for value in values for line in value.splitlines()]
    return [f'# {f"{name}:" if i == 0 else "":<13}{line}' for i, line in enumerate(lines)]


def _utc_offset(time: datetime) -> str:
    offset = f'{time:%z}'
    return f'{offset[:3]}:{offset[3:5]}'
