import typer

from xtl.cli.admin.logs._helpers.common import OUTCOME_STYLES, iter_logs
from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.examples import Example, examples
from xtl.shared.cli.log_files import Outcome
from xtl.tui.console import ConsoleIO


app = typer.Typer()


@app.command(name='list', short_help='List the logs of commands')
@examples(
    Example('', desc='The latest logs'),
    Example('xtl.saxs', 'xtl.saxs compare', desc='Only those of a program or a command'),
    Example('--failed -n 5', desc='The last five commands that failed'),
)
@attach_console(verbose=False, highlight=False)
def cli_admin_logs_list(
    words: list[str] | None = typer.Argument(
        None, metavar='[PROGRAM [COMMAND]]', help='Only the logs of this program or command'
    ),
    limit: int = typer.Option(20, '--number', '-n', min=1, help='How many logs to list'),
    failed: bool = typer.Option(False, '--failed', help='Only commands that failed'),
    as_json: bool = typer.Option(False, '--json', help='Output as JSON'),
    *,
    console: ConsoleIO,
):
    """
    List the logs of commands, the newest first. The numbers are for [b]xtl.admin logs show[/b].

    A command that is [i]unfinished[/i] still runs, or was killed. The logs of [b]xtl.admin[/b] itself are only listed if
    asked for.
    """
    assert console.caller is not None
    output = []
    for number, log in iter_logs(words or [], console.caller.program):
        try:
            outcome = log.outcome
            if failed and outcome is not Outcome.FAILED:
                continue
            output.append(
                {
                    'number': number,
                    'started': log.started.isoformat() if log.started else None,
                    'outcome': outcome.value if outcome else None,
                    'exit_code': log.exit_code,
                    'duration': log.duration,
                    'command': log.command,
                    'path': str(log.path),
                }
            )
        except OSError:
            continue  # e.g. deleted in the meantime
        if len(output) == limit:
            break

    if as_json:
        # Fancy colors for interactive terminals
        if console.is_terminal:
            console.print_json(data=output)
        else:
            import json

            console.print_plain(json.dumps(output))
        return

    if not output:
        console.print_plain('No logs found', stderr=True)
        return

    from rich.markup import escape
    from rich.table import Table

    # Only the last column gets narrower for long commands
    table = Table(box=None, pad_edge=False, expand=True)
    table.add_column('#', justify='right', no_wrap=True)
    table.add_column('Started', no_wrap=True)
    table.add_column('Outcome', no_wrap=True)
    table.add_column('Duration', no_wrap=True, justify='right')
    table.add_column('Command', no_wrap=True, overflow='ellipsis', ratio=1)
    for row in output:
        style = OUTCOME_STYLES.get(row['outcome'], 'dim')
        table.add_row(
            str(row['number'] or ''),
            # Without its time zone
            (row['started'] or '')[:19].replace('T', ' '),
            f'[{style}]{row["outcome"] or "unknown"}[/]',
            row['duration'] or '',
            # Arguments may have line breaks
            escape(' '.join((row['command'] or row['path']).split())),
        )
    console.print_table(table)
