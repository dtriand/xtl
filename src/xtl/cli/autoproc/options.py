"""
The first line of a CSV file for :cli:`xtl.autoproc process` or :cli:`xtl.autoproc process_wf` has the names of its
columns, in any order. This is a list of all that it can have. Only the datasets themselves are needed: ``first_image``;
or ``raw_data_dir``, ``dataset_dir`` and ``dataset_name``; or for workflows ``nml_file``.

Where there is a flag, it sets the same for all datasets that have no value in the column. In columns that take several
values, they are separated by semicolons, *e.g.* ``78;78;37;90;90;90`` for a unit cell.

With ``-v``, the list also has the names that autoPROC itself has for the parameters. Those that have no column can be
given in ``extra_params``.
"""

from enum import Enum
import inspect
from pathlib import Path
from types import NoneType
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

import typer

from xtl.cli.autoproc._helpers.flags import get_workflow_flags
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.diffraction.jobs.gphl.autoproc.datasets import DEFAULTS, LIST_COLUMNS, dataset_columns
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions
from xtl.diffraction.jobs.gphl.options import ALIAS_TAG, ARGUMENT_TAG, format_value
from xtl.shared.links import LINKS
from xtl.tui.console import ConsoleIO

if TYPE_CHECKING:
    from pydantic.fields import FieldInfo
    import rich.table

app = typer.Typer()

_FLAGS = {
    'raw_data_dir': 'raw_dir',
    'processed_data_dir': 'out_dir',
    'output_subdir': 'out_subdir',
    'resolution_low': 'resolution',
    'resolution_high': 'resolution',
    'extra_params': 'extra',
}
"""The parameters of :func:`get_workflow_flags` for the columns with another name."""

_VALUES = {
    **dict.fromkeys(('first_image', 'raw_data_dir', 'dataset_dir', 'processed_data_dir'), 'path'),
    **dict.fromkeys(('output_dir', 'output_subdir', 'h5_path', 'nml_from', 'nml_to'), 'path'),
    'unit_cell': 'a;b;c;α;β;γ',
    'extra_params': 'name=value;…',
}
"""What to write in the columns where the type of the field doesn't say it."""

_NOTES = {'process': '*', 'process_wf': '**'}
"""The marks of columns that only one of the commands takes."""

_NAMES_WIDTH = 31
"""How wide the column with autoPROC's names can be. Longer ones are folded, to leave room for the descriptions."""


@app.command('options', short_help='List the columns that CSV files can have')
@examples(
    Example('', desc='All columns, and the flags that do the same for all datasets'),
    Example('-v', desc="Also autoPROC's own names of the parameters"),
)
@attach_console(highlight=False)
def cli_autoproc_options(*, console: ConsoleIO):
    """
    List the columns that the CSV files of [b]process[/b] and [b]process_wf[/b] can have.
    """
    images, workflows = dataset_columns(), dataset_columns(workflow=True)
    marks = {name: _NOTES['process'] for name in images.keys() - workflows.keys()}
    marks |= {name: _NOTES['process_wf'] for name in workflows.keys() - images.keys()}

    console.print_table(_columns_table('Datasets', {**images, **workflows}, marks=marks))
    console.print()
    show_names = console.verbose >= 1
    options = AutoPROCOptions.flat_fields()
    options['extra_params'] = options.pop('extra_params')  # for what isn't above it
    console.print_table(_columns_table('Options of autoPROC', options, show_names=show_names))
    console.print()
    if not show_names:
        console.print("Use [b]-v[/b] to also show autoPROC's own names of the parameters.")
    link = LINKS['autoproc:parameters']
    console.print('All parameters of autoPROC, for [b]extra_params[/b]:')
    console.print_plain(link.url)


def _columns_table(
    title: str, fields: 'dict[str, FieldInfo]', *, marks: dict[str, str] | None = None, show_names: bool = False
) -> 'rich.table.Table':
    """
    A table of columns that a CSV file can have.

    :param title: The title of the table.
    :param fields: The columns, and the fields behind them.
    :param marks: The marks from :data:`_NOTES` of some columns, which are explained below the table.
    :param show_names: Whether to show what autoPROC calls the parameters.
    """
    import rich.box
    import rich.table
    from rich.text import Text

    table = rich.table.Table(
        title=Text(title, style='bold'),
        title_justify='left',
        box=rich.box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        header_style='bold cyan',
    )
    table.add_column('Column header', no_wrap=True)
    table.add_column('Flag', no_wrap=True)
    table.add_column('Value', no_wrap=True)
    if show_names:
        table.add_column('autoPROC', overflow='fold', max_width=_NAMES_WIDTH)
    table.add_column('Description')
    for name, field in fields.items():
        mark = (marks or {}).get(name)
        cells = [
            Text.assemble((name, 'cyan'), (f' {mark}' if mark else '', 'dim')),
            Text(_flag(name), style='green'),
            Text(_value(name, field)),
            *([Text(_autoproc_names(field), style='magenta')] if show_names else []),
            Text(_description(name, field)),
        ]
        table.add_row(*cells)
    if marks:
        notes = ', '.join(f'{mark} only for {command}' for command, mark in _NOTES.items())
        table.caption = Text(notes, style='italic')
    return table


def _flag(name: str) -> str:
    """The flag that does the same for all datasets, *e.g.* ``-u/--unit-cell``. Empty if there is none."""
    param = inspect.signature(get_workflow_flags).parameters.get(_FLAGS.get(name, name))
    # NB: Of `--anomalous/--no-anomalous`, the first is enough
    return '/'.join(flag.partition('/')[0] for flag in param.default.param_decls) if param else ''


def _type(field: 'FieldInfo') -> Any:
    """The type of a field without ``None``."""
    args = [arg for arg in get_args(field.annotation) if arg is not NoneType]
    is_optional = NoneType in get_args(field.annotation)
    return args[0] if is_optional and len(args) == 1 else field.annotation


def _value(name: str, field: 'FieldInfo') -> str:
    """What to write in a column, in a few words."""
    if name in _VALUES:
        return _VALUES[name]
    if name in LIST_COLUMNS:
        return 'text;text;…'
    kind = _type(field)
    if isinstance(kind, type) and issubclass(kind, Enum):
        return ' or '.join(item.value for item in kind)
    return {bool: 'yes or no', int: 'integer', float: 'number', Path: 'path'}.get(kind, 'text')


def _description(name: str, field: 'FieldInfo') -> str:
    """The description of a field, with the choices of a list and the default of the commands."""
    text = field.description or ''
    choices = [choice for arg in get_args(_type(field)) if get_origin(arg) is Literal for choice in get_args(arg)]
    if choices:
        text += f': {", ".join(choices)}'
    if name in DEFAULTS:
        default = DEFAULTS[name]
        text += f' [default: {default.value if isinstance(default, Enum) else format_value(default)}]'
    return text


def _autoproc_names(field: 'FieldInfo') -> str:
    """What autoPROC calls the parameter, or the flag that it is given with. Several are on lines of their own."""
    tags = field.json_schema_extra
    if not isinstance(tags, dict):
        return ''
    names: Any = tags.get(ALIAS_TAG) or [tags.get(ARGUMENT_TAG, '')]
    return '\n'.join(names)
