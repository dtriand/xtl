"""
Links from the API reference to the source code on GitHub, for ``sphinx.ext.linkcode``. They go to the commit that the
docs are built from, so that their line numbers stay right. ``sphinx-build -vv`` prints why an object has no link.
"""

import functools
import importlib
import inspect
import operator
import os
from pathlib import Path

from sphinx.util import logging

logger = logging.getLogger(__name__)

REPOSITORY = 'https://github.com/dtriand/xtl'

COMMIT = os.environ.get('GITHUB_SHA', 'dev')
"""The commit that GitHub builds the docs from, or a branch for docs that are built elsewhere"""

ROOT = Path(__file__).resolve().parents[2]
"""The directory of the repository"""

SOURCES = ('src/', 'packages/xtl-core/src/')
"""Where our code is; anything else in the repository, *e.g.* ``.venv``, isn't on GitHub"""


def find_link(domain: str, info: dict[str, str]) -> str | None:
    """
    The address of an object's source code, if it has any and it is ours.

    :param domain: The language of the object.
    :param info: Its ``module``, and its ``fullname`` in there, *e.g.* ``MyClass.my_method``.
    """
    if domain != 'py' or not info['module']:
        return None

    name = f'{info["module"]}.{info["fullname"]}'
    try:
        obj = operator.attrgetter(info['fullname'])(importlib.import_module(info['module']))
        # Properties have no source code, but their functions do
        if isinstance(obj, property):
            obj = obj.fget
        elif isinstance(obj, functools.cached_property):
            obj = obj.func
        lines, first = inspect.getsourcelines(obj)
        path = Path(inspect.getsourcefile(obj)).resolve().relative_to(ROOT).as_posix()
    except (AttributeError, TypeError, OSError, ValueError) as e:
        # Only instances have it, it has no source code (e.g. a constant), or it is from outside the repository
        logger.debug('No source link for %s: %r', name, e)
        return None
    if not path.startswith(SOURCES):
        logger.debug('No source link for %s: it is in %s', name, path)
        return None
    return f'{REPOSITORY}/blob/{COMMIT}/{path}#L{first}-L{first + len(lines) - 1}'
