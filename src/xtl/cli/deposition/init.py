"""
``xtl.deposition init TARGET SOURCE [FILE]... -o DIR``, with flags for the source's inputs and options.

The commands are made when they're looked up, from the installed plugins: one group per target, and in it one command
per source, with options from the source's ``Options`` model. The help lists only the pairs that fit; any other pair
is a command too, which fails saying why.
"""

import inspect
from collections.abc import Callable
from enum import Enum
from pathlib import Path, PurePath
from types import NoneType, UnionType
from typing import Any, Literal, Optional, Union, get_args, get_origin

import typer
import typer.main
from pydantic.fields import FieldInfo
from rich.markup import escape
from pydantic_core import PydanticUndefined
from typer.core import TyperGroup

from xtl.cli.utilities import epilog
from xtl.deposition.core.inputs import flag
from xtl.deposition.core.protocols import Source, Target, options_model
from xtl.deposition.core.registry import PluginError, Registry, UnknownPluginError, missing_models
from xtl.deposition.core.workflow import IncompatiblePairError, require_compatible

_REGISTRY = 'xtl.deposition.registry'
_PREFIX = 'source_option__'
"""Prefix of the parameter names of the source's options, which keeps them apart from the command's own"""
_INPUT = 'input_file__'
"""Prefix of the parameter names of the input flags"""
_OWN = {'files', 'output', 'force', 'help'}
"""Names of the command's own options, which a source's option can't take"""


def _registry(ctx) -> Registry:
    """The installed plugins, found once per command line."""
    if _REGISTRY not in ctx.meta:
        ctx.meta[_REGISTRY] = Registry.from_entry_points()
    return ctx.meta[_REGISTRY]


def _command(func: Callable[..., None], name: str, **settings: Any):
    """``func`` as a Typer command, as ``@app.command()`` makes it."""
    app = typer.Typer(add_completion=False, rich_markup_mode='rich')
    app.command(name=name, epilog=epilog, **settings)(func)
    return typer.main.get_command(app)


def _with_signature(func: Callable[..., None], params: list[inspect.Parameter]) -> Callable[..., None]:
    """``func``, taking ``params`` as Typer reads them: from its signature and its annotations."""
    func.__signature__ = inspect.Signature(params)  # pyright: ignore[reportFunctionMemberAccess]
    func.__annotations__ = {p.name: p.annotation for p in params}
    return func


def _failing(name: str, error: Exception):
    """A command that takes any arguments and fails with ``error``."""
    message = str(error.args[0] if isinstance(error, LookupError) and error.args else error)

    def fail(ctx: typer.Context) -> None:
        from rich.markup import escape

        from xtl.cli.deposition.utils import console

        console.print(f'[red]Error:[/] {escape(message)}')
        raise typer.Exit(1)

    fail.__doc__ = message
    return _command(fail, name, context_settings={'ignore_unknown_options': True, 'allow_extra_args': True})


def _without_none(annotation: Any) -> Any:
    if get_origin(annotation) in (Union, UnionType):
        args = [a for a in get_args(annotation) if a is not NoneType]
        if len(args) == 1:
            return args[0]
    return annotation


def _is_scalar(annotation: Any) -> bool:
    """Whether a field's type has a command-line form: anything else is set in the TOML only."""
    if annotation in (str, int, float, bool) or get_origin(annotation) is Literal:
        return True
    return isinstance(annotation, type) and issubclass(annotation, (Enum, PurePath))


def _parameter(name: str, info: FieldInfo) -> inspect.Parameter | None:
    """The command-line option of a source's option, e.g. ``--scale`` for ``scale``; ``None`` if it has none."""
    annotation = _without_none(info.annotation)
    dashed = name.replace('_', '-')
    if name in _OWN or dashed in _OWN or not _is_scalar(annotation):
        return None
    decl = f'--{dashed}/--no-{dashed}' if annotation is bool else f'--{dashed}'
    help = escape(info.description or '')
    if (default := info.default) is not PydanticUndefined and default is not None:
        help += escape(f' [default: {default.value if isinstance(default, Enum) else default}]')
    # Left out (None) unless given, so that the model's default applies; the help shows that default
    option = typer.Option(None, decl, help=help, show_default=False)
    return inspect.Parameter(
        f'{_PREFIX}{name}', inspect.Parameter.KEYWORD_ONLY, default=option, annotation=Optional[annotation]
    )


def _summary(cls: type) -> str:
    """The first paragraph of a class's docstring, on one line."""
    paragraph = inspect.cleandoc(cls.__doc__ or '').split('\n\n', 1)[0]
    return ' '.join(paragraph.split())


def _init_command(target: type[Target], source: type[Source]):
    """``init TARGET SOURCE``: the command for one pair."""
    params = [
        inspect.Parameter(
            'files',
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=Optional[list[Path]],
            default=typer.Argument(
                None,
                metavar='[FILE]...',
                exists=True,
                dir_okay=False,
                resolve_path=True,
                help='Input files, each taken for the input it looks like',
                show_default=False,
            ),
        ),
        inspect.Parameter(
            'output',
            inspect.Parameter.KEYWORD_ONLY,
            annotation=Path,
            default=typer.Option(
                ..., '-o', '--output', metavar='DIR', file_okay=False, help='The deposition directory to create'
            ),
        ),
        inspect.Parameter(
            'force',
            inspect.Parameter.KEYWORD_ONLY,
            annotation=bool,
            default=typer.Option(False, '--force', help='Overwrite the TOML of an existing deposition'),
        ),
    ]
    # One flag per input, which names its file outright
    for role, spec in source.inputs.items():
        help = escape(spec.description) + ('' if spec.required else ' (optional)')
        option = typer.Option(
            None,
            flag(role),
            metavar='FILE',
            exists=True,
            dir_okay=False,
            resolve_path=True,
            help=help,
            rich_help_panel='Input files',
        )
        params.append(
            inspect.Parameter(
                f'{_INPUT}{role}', inspect.Parameter.KEYWORD_ONLY, annotation=Optional[Path], default=option
            )
        )
    for name, info in options_model(source).model_fields.items():
        if name != 'format' and not info.exclude and (param := _parameter(name, info)) is not None:
            params.append(param)

    def run(files: list[Path] | None, output: Path, force: bool, **given: Any) -> None:
        from rich.markup import escape

        from xtl.cli.deposition.utils import console, user_errors
        from xtl.deposition.core.workflow import init

        inputs = {k.removeprefix(_INPUT): v for k, v in given.items() if k.startswith(_INPUT) and v is not None}
        options = {k.removeprefix(_PREFIX): v for k, v in given.items() if k.startswith(_PREFIX) and v is not None}
        with user_errors():
            dep = init(
                output,
                target=target.name,
                source=source.name,
                files=files or [],
                given=inputs,
                options=options,
                exist_ok=force,
            )
        console.print(f'Created a {escape(target.name)} deposition from {escape(source.name)}: {escape(str(dep.path))}')
        console.print(f'Fill in [b]\\[target][/b] in {escape(str(dep.toml_path))}, then run:')
        console.print(f'  xtl.deposition check {escape(str(dep.path))}')

    summary = _summary(source)
    roles = ', '.join(f'{role} ({flag(role)})' for role in source.inputs)
    run.__doc__ = (
        f'Start a [b]{target.name}[/b] deposition from the files of [b]{source.name}[/b].'
        + (f'\n\n{source.name}: {summary}' if summary else '')
        + f'\n\nIts inputs: {roles}. Give the files as FILE, each taken for the input it looks like, or name them'
        + " with their flags; it stops if it can't tell them all apart."
        + '\n\nOptions not given take the defaults of the source; all can be changed later in the TOML.'
    )
    return _command(_with_signature(run, params), source.name, short_help=summary or None)


class _TargetGroup(TyperGroup):
    """``init TARGET``: one command per source."""

    def __init__(self, target: type[Target]):
        super().__init__(name=target.name, help=_summary(target) or None, no_args_is_help=True, epilog=epilog)
        self.target = target

    def list_commands(self, ctx) -> list[str]:
        sources, _ = _registry(ctx).sources()
        return [name for name, source in sources.items() if not missing_models(source, self.target)]

    def get_command(self, ctx, cmd_name: str):
        try:
            source = _registry(ctx).source(cmd_name)
            require_compatible(source, self.target)
        except (IncompatiblePairError, PluginError, UnknownPluginError) as e:
            return _failing(cmd_name, e)
        return _init_command(self.target, source)


class InitGroup(TyperGroup):
    """``init``: one group per target."""

    def list_commands(self, ctx) -> list[str]:
        registry = _registry(ctx)
        targets, _ = registry.targets()
        sources, _ = registry.sources()
        return [
            name
            for name, target in targets.items()
            if any(not missing_models(source, target) for source in sources.values())
        ]

    def get_command(self, ctx, cmd_name: str):
        try:
            target = _registry(ctx).target(cmd_name)
        except (PluginError, UnknownPluginError) as e:
            return _failing(cmd_name, e)
        return _TargetGroup(target)
