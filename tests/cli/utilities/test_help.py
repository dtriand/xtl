import typer
from typer.core import TyperCommand, TyperGroup

from tests.cli.helpers import invoke
from xtl.cli.utilities.help import HELP_TEXT, set_help_option


def test_own_classes_are_kept():
    class Group(TyperGroup):
        pass

    class Command(TyperCommand):
        pass

    app = typer.Typer(cls=Group)
    app.command('one', cls=Command)(lambda: None)
    app.command('two')(lambda: None)
    set_help_option(app)
    classes = [app.info.cls, *(command.cls for command in app.registered_commands)]
    assert [issubclass(cls, base) for cls, base in zip(classes, (Group, Command, TyperCommand))] == [True] * 3
    # The same if the program is loaded again
    set_help_option(app)
    assert classes == [app.info.cls, *(command.cls for command in app.registered_commands)]


def test_command_without_help():
    app = typer.Typer(add_completion=False)
    app.command('one', add_help_option=False)(lambda: None)
    app.command('two')(lambda: None)
    set_help_option(app)
    assert invoke(app, 'one').exit_code == 0
    assert invoke(app, 'one', '--help').exit_code == 2
    output = invoke(app, 'two', '--help').output
    assert HELP_TEXT in output and f'{HELP_TEXT}.' not in output
