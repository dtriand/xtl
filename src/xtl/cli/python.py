"""
``xtl.python``: the Python that xtl is installed with, for scripts that import xtl.
"""

import os
import sys

from xtl_core.system.compatibility import OS_WINDOWS


def run_python() -> int:
    """
    Run the Python that xtl is installed with, with the arguments of this process.

    :return: Its exit code. Only on Windows: elsewhere, Python replaces this process.
    """
    command = [sys.executable, *sys.argv[1:]]
    if not OS_WINDOWS:
        os.execv(sys.executable, command)

    # NB: Windows can't replace a process: `os.execv()` starts another and ends this one, so the shell wouldn't wait
    import signal
    import subprocess

    # Ctrl+C reaches both processes, and it's up to Python what to do
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    code = subprocess.call(command)
    # `sys.exit()` only takes signed numbers, but e.g. a crash is 0xC0000005
    return code - 2**32 if code >= 2**31 else code
