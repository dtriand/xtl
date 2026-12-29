"""
Consoles and pools for the tests of the live display.
"""

import io

from xtl.tui.console import ConsoleIO
from xtl.tui.pools.live_pool import LivePool


def console(**kwargs) -> ConsoleIO:
    return ConsoleIO(file=io.StringIO(), width=100, **kwargs)


def live(pool_type: str = 'async', **kwargs) -> LivePool:
    return LivePool(console=kwargs.pop('console', None) or console(), pool_type=pool_type, max_jobs=2, **kwargs)


def output(c: ConsoleIO) -> str:
    return c.file.getvalue()
