"""
The root of the exceptions raised by xtl-core, and :func:`describe_error` to show any exception to users.

Exceptions that callers may want to catch specifically subclass :class:`XTLCoreError` and the matching built-in
(e.g. :class:`~xtl_core.options.exceptions.OptionsValidationError` is also a :class:`ValueError`). xtl's own root,
:class:`xtl.exceptions.XTLError`, subclasses :class:`XTLCoreError` too, so ``except XTLCoreError`` catches the
exceptions of both packages.
"""

__all__ = ['XTLCoreError', 'describe_error']


class XTLCoreError(Exception):
    """
    Base class for the exceptions raised by xtl-core and xtl.
    """


def describe_error(error: BaseException) -> str:
    """
    An error in words for users: its message, or the name of its type if it has none. An error of the system about a
    file reads ``No such file or directory: <file>``, without its number.

    :param error: The error.
    """
    if isinstance(error, OSError) and error.strerror and error.filename is not None:
        return f'{error.strerror}: {error.filename}'
    return str(error) or type(error).__name__
