"""
What the tests of :mod:`xtl.jobs.pools` share: pools whose records are collected, jobs, and scripts that send themselves
Ctrl+C.
"""

import asyncio
import logging
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import typing
from pathlib import Path

import pytest

from xtl.jobs.config import JobConfig
from xtl.jobs.jobs import Job
from xtl.jobs.logging import LoggerConfig
from xtl.jobs.pools import BasePool
from xtl_core.options import Option
from xtl_core.system.compatibility import PY310_OR_LESS


class Records(logging.Handler):
    """Collects the records of a pool's logger."""

    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self, level: int = logging.NOTSET) -> list[str]:
        return [r.getMessage() for r in self.records if r.levelno >= level]


def recorded(pool_cls: type[BasePool], **kwargs) -> tuple[BasePool, Records]:
    """A pool whose records, down to DEBUG, are collected."""
    records = Records()
    pool = pool_cls(logger_config=LoggerConfig(level=logging.DEBUG, handlers=[records]), **kwargs)
    return pool, records


class WhereAmI(Job[JobConfig]):
    """Returns the process id and the name of the thread it runs in."""

    async def _execute(self):
        return os.getpid(), threading.current_thread().name


class MarksConfig(JobConfig):
    marker: typing.Optional[Path] = Option(default=None, desc='Where the job notes what happened to it')
    seconds: float = Option(default=10, desc='How long the job runs')


class Marks(Job[MarksConfig]):
    """Notes in its marker file that it started, then, if it is cancelled, that it was."""

    async def _execute(self):
        self.config.marker.write_text('started')
        try:
            await asyncio.sleep(self.config.seconds)
        except asyncio.CancelledError:
            self.config.marker.write_text('cancelled')
            raise


class Blocks(Job[MarksConfig]):
    """Notes that it started, then blocks its event loop, so that no cancellation reaches it."""

    async def _execute(self):
        self.config.marker.write_text('started')
        time.sleep(self.config.seconds)


def run_ctrl_c_script(tmp_path: Path, script: str, *args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    """
    Run a script that sends itself Ctrl+C, in a console or a session of its own, so that Ctrl+C reaches only the
    script and its processes; `ctrl_c()` is defined for it. A script that hangs prints the stacks of its threads, and
    is ended with its processes after `timeout` seconds, which fails the test with its output.

    Skipped on Python 3.10, where the script may hang: ``asyncio.run()`` lets Ctrl+C raise ``KeyboardInterrupt``
    anywhere in the event loop, also between a task's steps, which leaves that task waiting forever and cancellation
    can't end it. A second Ctrl+C gets out. Since 3.11, ``asyncio.run()`` cancels the main task on Ctrl+C instead.
    """
    if PY310_OR_LESS:
        pytest.skip('Ctrl+C can leave a task waiting forever with asyncio on Python 3.10')
    ctrl_c = textwrap.dedent(
        f"""
        import ctypes, faulthandler, os, signal


        def ctrl_c():
            if os.name == 'nt':
                os.kill(0, signal.CTRL_C_EVENT)
            else:
                os.killpg(0, signal.SIGINT)


        if __name__ == '__main__':
            # Ctrl+C may be off for children; not here in the pool's processes, which import this script again, and
            #  ignore Ctrl+C from their start
            if os.name == 'nt':
                ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
            faulthandler.dump_traceback_later({max(timeout - 20, timeout / 2)})
        """
    )
    path = tmp_path / 'script.py'
    path.write_text(ctrl_c + textwrap.dedent(script))
    if os.name == 'nt':
        # A console of its own (Ctrl+C reaches every process of a console), with its window hidden
        startupinfo = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=subprocess.SW_HIDE)
        options = {'creationflags': subprocess.CREATE_NEW_CONSOLE, 'startupinfo': startupinfo}
    else:
        options = {'start_new_session': True}
    root = str(Path(__file__).parents[3])
    cmd = [sys.executable, str(path), *args]
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, [root, os.environ.get('PYTHONPATH')]))},
        **options,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Ending only the script leaves its pipes open in the pool's processes, and reading them hangs too
            if os.name == 'nt':
                subprocess.run(['taskkill', '/T', '/F', '/PID', str(process.pid)], capture_output=True)
            else:
                os.killpg(process.pid, signal.SIGKILL)
            try:
                stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                stdout, stderr = '', '(no output: processes of the script still run)'
            pytest.fail(f'The script hung for {timeout} s\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}')
    return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)
