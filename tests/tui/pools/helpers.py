"""
Consoles and pools for the tests of the live display.
"""

import io
from typing import IO

from xtl.tui.console import ConsoleIO
from xtl.tui.pools.live_pool import LivePool


def console(file: IO[str] | None = None, **kwargs) -> ConsoleIO:
    """A console whose output, also what goes to stderr, is in its file."""
    kwargs = {'file': file or io.StringIO(), 'width': 100, **kwargs}
    c = ConsoleIO(**kwargs)
    c._stderr_console = ConsoleIO(**kwargs)
    return c


def live(pool_type: str = 'async', **kwargs) -> LivePool:
    return LivePool(console=kwargs.pop('console', None) or console(), pool_type=pool_type, max_jobs=2, **kwargs)


def output(c: ConsoleIO) -> str:
    return c.file.getvalue()
