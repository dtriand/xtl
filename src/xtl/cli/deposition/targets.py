import typer

from xtl.cli.utilities import epilog

app = typer.Typer()


@app.command(name='targets', short_help='List the available targets and sources', epilog=epilog)
def cli_deposit_targets():
    """
    List the available targets and the sources that fit them.
    """
    from itertools import groupby

    from rich.markup import escape

    from xtl.cli.deposition.utils import console
    from xtl.deposition.core.registry import Registry, family, missing_models

    registry = Registry.from_entry_points()
    targets, target_errors = registry.targets()
    sources, source_errors = registry.sources()

    console.print('[b]Targets[/b]')
    if not targets:
        console.print('  none installed')
    for archive, names in groupby(sorted(targets), key=family):
        console.print(f'  {escape(archive)}')
        for name in names:
            target = targets[name]
            fitting = [s for s, source in sources.items() if not missing_models(source, target)]
            console.print(
                f'    [b]{escape(name)}[/b]  requires {escape(", ".join(sorted(target.requires)))}; '
                f'from {escape(", ".join(fitting)) if fitting else "[dim]no installed source[/]"}'
            )

    console.print('[b]Sources[/b]')
    if not sources:
        console.print('  none installed')
    for name, source in sources.items():
        console.print(f'  [b]{escape(name)}[/b]  provides {escape(", ".join(sorted(source.provides)))}')

    errors = [('target', n, e) for n, e in target_errors.items()] + [('source', n, e) for n, e in source_errors.items()]
    if errors:
        console.print('[b]Not loaded[/b]')
        for _, _, error in errors:
            console.print(f'  [yellow]{escape(str(error))}[/]')
