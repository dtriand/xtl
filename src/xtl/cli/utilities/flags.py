"""
Flags of a command from the options of a class, which declares them with :class:`~xtl.shared.cli.CLIFlags`.
"""

from collections.abc import Callable, Iterator, Mapping
from enum import Enum
import inspect
from pathlib import PurePath
from types import NoneType, UnionType
from typing import Any, Literal, Optional, Union, get_args, get_origin

from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined
from rich.markup import escape
import typer

from xtl.shared.cli import CLIFlags, get_cli_flags
from xtl_core.options import Options
from xtl_core.options.exceptions import OptionsValidationError


def flags_from_options(
    options_cls: type[Options], *, defaults: Mapping[str, Any] | None = None
) -> Callable[..., dict[str, Any]]:
    """
    A hook for :func:`~xtl.cli.utilities.decorators.attach_hook` that gives a command the flags of all options with
    :class:`~xtl.shared.cli.CLIFlags`, also of nested ones. The command gets a dict of the values that were given, by
    the names of the options; the names of nested ones are joined with ``_``, *e.g.* ``xds_njobs`` for ``xds.njobs``. A
    value that isn't valid is reported with its flag.

    .. code-block:: python

        class MyOptions(Options):
            size: Annotated[int, CLIFlags('-s', '--size', group='Sizes')] = Option(default=1, gt=0, desc='The size')

        @app.command('measure')
        @attach_hook(flags_from_options(MyOptions), hook_output='options')
        def cli_measure(options: dict[str, Any]):
            options = MyOptions(**options)

    :param options_cls: The class of the options.
    :param defaults: Defaults to show in the help, by the same names, where the command uses others than the class.
    """
    fields = {path.replace('.', '_'): (path, field, flags) for path, field, flags in _fields_with_flags(options_cls)}
    params = [
        inspect.Parameter(
            name,
            inspect.Parameter.KEYWORD_ONLY,
            default=typer.Option(
                # Left out unless given, so that the caller knows; the help shows what applies then
                None,
                *flags.flags,
                show_default=False,
                case_sensitive=False,
                metavar=flags.metavar or _choices(field.annotation),
                help=_help(field, flags, (defaults or {}).get(name, field.default)),
                rich_help_panel=flags.group,
            ),
            annotation=Optional[_flag_type(field.annotation)],
        )
        for name, (_, field, flags) in fields.items()
    ]

    def hook(**values: Any) -> dict[str, Any]:
        given = {name: value for name, value in values.items() if value is not None and value != []}
        data: dict[str, Any] = {}
        for name, value in given.items():
            *parents, child = fields[name][0].split('.')
            group = data
            for parent in parents:
                group = group.setdefault(parent, {})
            group[child] = value
        try:
            options_cls(**data)
        except OptionsValidationError as e:
            raise _bad_parameter(e, {path: flags for path, _, flags in fields.values()}) from e
        return given

    hook.__name__ = f'{options_cls.__name__}_hook'
    hook.__signature__ = inspect.Signature(params)  # pyright: ignore[reportFunctionMemberAccess]
    hook.__annotations__ = {param.name: param.annotation for param in params}
    return hook


def flag_order(*names: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Decorates a hook to have its flags in this order in the help. Those of a group are together, and the groups are in
    the order of their first flags.

    :param names: The names of the parameters of the hook. The others go last, in their own order.
    :raises ValueError: If the hook doesn't have a parameter.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(func)
        if unknown := [name for name in names if name not in signature.parameters]:
            raise ValueError(f'`{func.__name__}()` has no parameters {", ".join(unknown)}')
        params = [signature.parameters[name] for name in dict.fromkeys([*names, *signature.parameters])]
        # Keywords, since otherwise the order is not free. `attach_hook()` calls hooks with keywords only
        params = [param.replace(kind=inspect.Parameter.KEYWORD_ONLY) for param in params]
        func.__signature__ = signature.replace(parameters=params)  # pyright: ignore[reportFunctionMemberAccess]
        return func

    return decorator


def _fields_with_flags(options_cls: type[Options], parent: str = '') -> Iterator[tuple[str, FieldInfo, CLIFlags]]:
    """The paths of the fields with flags, ``nested.name`` for nested ones, the fields, and their flags."""
    for name, field in options_cls.model_fields.items():
        if isinstance(field.annotation, type) and issubclass(field.annotation, Options):
            yield from _fields_with_flags(field.annotation, f'{parent}{name}.')
        elif flags := get_cli_flags(field):
            yield f'{parent}{name}', field, flags


def _flag_type(annotation: Any) -> Any:
    """
    The type that typer converts the value of a flag to. What it doesn't know is text, which the options validate.
    """
    if get_origin(annotation) in (Union, UnionType):
        args = [arg for arg in get_args(annotation) if arg is not NoneType]
        annotation = args[0] if len(args) == 1 else str
    if get_origin(annotation) is list:
        return list[_flag_type(*get_args(annotation))]
    if annotation in (int, float, bool) or get_origin(annotation) is Literal:
        return annotation
    if isinstance(annotation, type) and issubclass(annotation, (Enum, PurePath)):
        return annotation
    return str


def _choices(annotation: Any) -> str | None:
    """The choices of a flag as they are written, since typer shows them in lowercase. ``None`` if it has none."""
    flag_type = _flag_type(annotation)
    if get_origin(flag_type) is list:
        (flag_type,) = get_args(flag_type)
    if get_origin(flag_type) is Literal:
        choices = get_args(flag_type)
    elif isinstance(flag_type, type) and issubclass(flag_type, Enum):
        choices = [item.value for item in flag_type]
    else:
        return None
    return f'<{"|".join(str(choice) for choice in choices)}>'


def _help(field: FieldInfo, flags: CLIFlags, default: Any) -> str:
    text = field.description or ''
    if get_origin(_flag_type(field.annotation)) is list:
        text += '; can be given several times'
    if default is None or default is PydanticUndefined:  # required, or made by a `default_factory`
        return escape(text)
    if isinstance(default, bool):
        # As click does: the flag that is the default
        on, _, off = flags.flags[-1].partition('/')
        if not (default or off):
            return escape(text)
        default = (on if default else off).strip().lstrip('-')
    elif isinstance(default, Enum):
        default = default.value
    return escape(f'{text} [default: {default}]')


def _bad_parameter(error: OptionsValidationError, flags: Mapping[str, CLIFlags]) -> typer.BadParameter:
    """The first problem, as typer reports those that it finds itself."""
    problem = error.errors[0]
    message = problem['msg'].removeprefix('Value error, ')
    location = problem['loc'].partition('.')[2]
    for path, item in flags.items():
        if location == path or location.startswith((f'{path}.', f'{path}[')):
            return typer.BadParameter(message, param_hint=' / '.join(repr(flag) for flag in item.flags))
    return typer.BadParameter(message)
