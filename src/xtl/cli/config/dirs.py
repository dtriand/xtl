"""
See :doc:`/configuration/directories` for what is in them, and how to change where they are.
"""

import typer

from xtl.cli.utilities.console import attach_console
from xtl.tui.console import ConsoleIO


app = typer.Typer()


@app.command(name='dirs', short_help='Show the directories that XTL uses')
@attach_console(verbose=False, highlight=False)
def cli_config_dirs(as_json: bool = typer.Option(False, '--json', help='Output as JSON'), *, console: ConsoleIO):
    """
    Show the directories where XTL keeps its own files and their size.
    """
    from xtl.shared.directories import DIRECTORIES

    output = [
        {
            'name': directory.name.removeprefix('XTL_').removesuffix('_DIR').lower(),
            'path': str(directory.path),
            'exists': directory.path.is_dir(),
            'size': directory.size(),
            'variable': directory.variable,
            'description': directory.desc.replace('`', ''),
        }
        for directory in DIRECTORIES
    ]

    if as_json:
        # Fancy colors for interactive terminals
        if console.is_terminal:
            console.print_json(data=output)
        else:
            import json

            console.print_plain(json.dumps(output))
        return

    from rich.markup import escape
    from rich.table import Table

    from xtl.math import si_units

    table = Table(box=None, pad_edge=False)
    table.add_column('Name')
    table.add_column('Path', overflow='fold')
    table.add_column('Size', justify='right', no_wrap=True)
    table.add_column('Contents')
    for row in output:
        size = si_units(row['size'], suffix='B', base=1024, digits=1) if row['exists'] else '[muted]missing[/]'
        table.add_row(row['name'], escape(row['path']), size, escape(row['description']))
    console.print(table)

    for row in output:
        if row['variable']:
            console.print(f'[muted]Set {row["variable"]} to use another directory for {row["name"]}.[/]')
