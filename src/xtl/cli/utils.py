import asyncio
import time
import traceback
import warnings
from functools import wraps
from typing import Callable, Optional

import click
import tabulate

from xtl_core.system.os.permissions import FilePermissions
from xtl.math import si_units


def parser_permissions(value: str) -> FilePermissions:
    return FilePermissions(value)


def typer_async(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        return asyncio.run(func(*args, **kwargs))

    return wrapper


class Timer:
    def __init__(
        self,
        silent: bool = False,
        high_precision: bool = False,
        message: str = 'Completed in',
        si_units: bool = True,
        echo_func: Callable = print,
    ):
        self._high_precision = high_precision
        self._silent = silent
        self._message = message
        self._si_units = si_units
        self._echo_func = echo_func
        self._timer_func = time.perf_counter_ns if self._high_precision else time.perf_counter
        self._t0: Optional[float | int] = None
        self._t1: Optional[float | int] = None

    @property
    def duration(self):
        if self._t0 is None or self._t1 is None:
            return None
        else:
            return self._t1 - self._t0

    def report(self):
        duration = self.duration
        if duration is None:
            return None
        if self._high_precision:
            duration = duration / 1e9
        if self._si_units:
            duration = si_units(duration, suffix='s', digits=3)
        self._echo_func(f'{self._message} {duration}')

    def __enter__(self):
        self._t0 = self._timer_func()
        return self

    def __exit__(self, *args):
        self._t1 = self._timer_func()
        if not self._silent:
            self.report()


# Tabulate formatting settings
tabulate.MIN_PADDING = 0
tabulate._table_formats['two_columns'] = tabulate.TableFormat(
    lineabove=None,
    linebelowheader=tabulate.Line('', '-', '  ', ''),
    linebetweenrows=None,
    linebelow=None,
    headerrow=tabulate.DataRow('', '   ', ''),
    datarow=tabulate.DataRow('', ' : ', ''),
    padding=0,
    with_header_hide=None,
)


class Catcher:
    """
    Catch any exception (and record the warnings) raised in a ``with`` block, report them with ``echo_func`` (or
    ``traceback_func``) unless ``silent``, and carry on. The exceptions are kept in :attr:`errors` and the warnings in
    :attr:`warnings`; :attr:`raised` tells whether an exception was caught. Ctrl+C isn't caught.
    """

    def __init__(
        self,
        silent: bool = False,
        error_message: str = 'Exception was raised: ',
        echo_func: Callable = print,
        traceback_func: Optional[Callable] = None,
        error_kwargs: dict = None,
        warning_kwargs: dict = None,
    ):
        self.silent = silent
        self.echo_func = echo_func
        self.traceback_func = traceback_func
        self._errors = []
        self.error_message = error_message
        self.error_kwargs = error_kwargs or {}
        self.warning_kwargs = warning_kwargs or {}
        self._warnings = []
        self._warnings_ctx: warnings.catch_warnings
        self.raised = False

    def __enter__(self):
        self._warnings_ctx = warnings.catch_warnings(record=True)
        self._warnings = self._warnings_ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._warnings_ctx.__exit__(exc_type, exc_val, exc_tb)
        for w in self._warnings:
            if not self.silent:
                self.echo_func(f'Warning was raised by: {w.filename}:{w.lineno}', **self.warning_kwargs)
                self.echo_func(f'    {w.category.__name__}: {w.message}', **self.warning_kwargs)
        if exc_type and not issubclass(exc_type, Exception):
            return False
        if exc_type:
            self.log_exception([exc_type, exc_val, exc_tb])
            if not self.silent:
                if self.traceback_func is not None:
                    self.traceback_func(exc_val)
                else:
                    self.echo_func(self.error_message, **self.error_kwargs)
                    for line in traceback.format_exception(exc_type, exc_val, exc_tb):
                        self.echo_func(f'    {line}', **self.error_kwargs)
        return True

    @property
    def errors(self):
        return self._errors

    @property
    def warnings(self):
        return self._warnings

    def log_exception(self, exc: object):
        self._errors.append(exc)
        self.raised = True


def update_docstring(field, value):
    """
    Decorator that replaces a field in a function's docstring with a specified value.

    :param field: String to replace
    :param value: Value to replace string with
    :return:
    """

    def _doc(func):
        func.__doc__ = func.__doc__.replace(field, value)
        return func

    return _doc


def dict_to_table(dict):
    """
    Convert a dictionary to a list of lists.

    :param dict dict: Dictionary to convert
    :return: List of lists
    :rtype: list
    """
    table = []
    for key, value in dict.items():
        table.append([key, value])
    return table


def flatten_dict(dict_):
    new_dict = {}
    for key, value in dict_.items():
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, dict):
                    new_dict[f'{key}.{k}'] = flatten_dict(v)
                else:
                    new_dict[f'{key}.{k}'] = v
        else:
            new_dict[key] = value
    return new_dict


class OutputQueue:
    def __init__(self, debug=False):
        self.debug = debug
        self._echo_queue = []

    def append_to_queue(self, entry):
        self._echo_queue.append(entry)
        if self.debug:
            self.print()

    def pop_from_queue(self):
        return self._echo_queue.pop(-1)

    def append_table(self, table, title: str = '', *tabulate_args, **tabulate_kwargs):
        """

        :param table: Iterable to be passed to tabulate
        :param str title:
        :param tabulate_args: Extra tabulate args
        :param tabulate_kwargs: Extra tabulate kwargs
        :return:
        """
        if title:
            self.append_to_queue((f'{title.upper()}\n{"=" * len(title)}', {'bold': True}))
        self.append_to_queue((tabulate.tabulate(table, *tabulate_args, **tabulate_kwargs), {}))
        self.append_to_queue(('\n', {}))

    def _output_generator(self):
        while len(self._echo_queue) > 0:
            yield self._echo_queue.pop(0)

    def print(self):
        entries = self._output_generator()
        for entry in entries:
            content, instructions = entry
            click.secho(content, **instructions)


class GroupWithCommandOptions(click.Group):
    """
    Allow application of options to group with multi command.

    Code from https://stackoverflow.com/a/48509916
    """

    def add_command(self, cmd, name=None):
        click.Group.add_command(self, cmd, name=name)

        # Add the group parameters to the command
        for param in self.params:
            cmd.params.append(param)

        # Hook the commands invoke with our own
        cmd.invoke = self.build_command_invoke(cmd.invoke)
        self.invoke_without_command = True

    def build_command_invoke(self, original_invoke):

        def command_invoke(ctx):
            """
            Insert invocation of group function
            """

            # Separate the group parameters
            ctx.obj = dict(_params=dict())
            for param in self.params:
                name = param.name
                ctx.obj['_params'][name] = ctx.params[name]
                del ctx.params[name]

            # Call the group function with its parameters
            params = ctx.params
            ctx.params = ctx.obj['_params']
            self.invoke(ctx)
            ctx.params = params

            # Now call the original invoke (the command)
            original_invoke(ctx)

        return command_invoke
