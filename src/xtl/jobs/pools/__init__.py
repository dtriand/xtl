"""
The types of pools, which run jobs: in the caller's event loop, in threads or in processes, all of them a
:class:`~xtl.jobs.pools.base.BasePool`.
"""

__all__ = [
    'AsyncPool',
    'BasePool',
    'JobPool',
    'JobSubmission',
    'MultiprocessPool',
    'PoolProtocol',
    'PoolType',
    'ProxyPool',
    'SimplePool',
    'ThreadedPool',
]

from .base import BasePool, JobPool, PoolProtocol, PoolType, ProxyPool
from .local import AsyncPool, SimplePool
from .processes import MultiprocessPool
from .submissions import JobSubmission
from .threads import ThreadedPool
