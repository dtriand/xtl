"""
Python packages that xtl only installs with one of its extras, ``xtl[extra]`` or ``xtl[all]``.
"""

import sys
from types import TracebackType
from typing import Literal


class MissingDependencyError(ModuleNotFoundError):
    """
    A package is missing that one of xtl's extras installs.
    """

    def __init__(self, message: str, *, name: str | None = None, extra: str | None = None):
        """
        :param message: The error message
        :param name: Name of the missing package
        :param extra: The extra that installs it
        """
        # The keyword arguments are optional, so that the exception can be unpickled
        super().__init__(message, name=name)
        self.extra = extra


def missing_dependency_message(user: str, package: str, extra: str) -> str:
    """
    What is missing, and how to install it.

    :param user: The module or command that needs the package
    :param package: Name of the missing package
    :param extra: The extra of xtl that installs it
    """
    return f'{user} needs {package}, which is not installed.\nInstall it with: pip install "xtl[{extra}]"'


class requires_extra:
    """
    Context manager for the imports of optional packages. If one of them is not installed, it raises a
    :class:`MissingDependencyError` that says how to install it:

    .. code-block:: python

        with requires_extra('extra'):
            import pandas as pd

    ``extra`` is what the whole module needs, not only the package: a module that imports both matplotlib (in ``extra``)
    and pyFAI (in ``all``) asks for ``all``, so that one installation is enough.
    """

    def __init__(self, extra: Literal['extra', 'all']):
        """
        :param extra: The extra of xtl that installs the packages imported in the block
        """
        self.extra = extra
        self._module = sys._getframe(1).f_globals.get('__name__', 'xtl')

    def __enter__(self) -> None:
        return None

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        if not isinstance(exc, ModuleNotFoundError) or isinstance(exc, MissingDependencyError):
            return
        # A missing submodule means that the package is installed, but not in a version that has it
        if exc.name is None or '.' in exc.name:
            return
        raise MissingDependencyError(
            missing_dependency_message(self._module, exc.name, self.extra), name=exc.name, extra=self.extra
        ) from exc
