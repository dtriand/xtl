"""
Tests for what the docs say about the commands.
"""

import ast
import inspect
from pathlib import Path
import re
import sys

import pytest

from tests.cli.test_entry_points import SCRIPTS, load
from xtl.cli.utilities.exit_codes import get_exit_codes
from xtl.cli.utilities.scripts import walk_commands
from xtl.config.settings import CLISettings
from xtl.shared.cli import ExitCode

DOCS = Path(__file__).parents[2] / 'docs/source'
# Not the older tools
PROGRAMS = {script.name: script for script in SCRIPTS.values() if script.name.startswith('xtl.')}


def find_exits(source: str) -> tuple[set[ExitCode], list[str]]:
    """
    How the commands in a file end.

    :return: The exit codes in it, except those that ``@exit_codes`` explains, and the lines that exit without an
        ``ExitCode``: a plain number other than 0, or ``typer.Abort``.
    """

    class Finder(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            name = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
            if name == 'exit_codes':
                return
            values = [*node.args, *(keyword.value for keyword in node.keywords)]
            is_number = any(isinstance(value, ast.Constant) and value.value for value in values)
            if name == 'Abort' or name == 'Exit' and is_number:
                wrong.append(ast.unparse(node))
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if getattr(node.value, 'id', None) == 'ExitCode':
                codes.add(ExitCode[node.attr])
            self.generic_visit(node)

    codes, wrong = set(), []
    Finder().visit(ast.parse(source))
    return codes, wrong


def test_find_exits():
    source = """
@exit_codes({ExitCode.STOPPED: 'Not used'})
def command():
    typer.Exit()
    typer.Exit(code=0)
    typer.Exit(3)
    typer.Exit(code=4)
    typer.Exit(ExitCode.INPUT)
    fail('message', code=ExitCode.OUTPUT)
    raise typer.Abort()
"""
    codes, wrong = find_exits(source)
    assert codes == {ExitCode.INPUT, ExitCode.OUTPUT}
    assert wrong == ['typer.Exit(3)', 'typer.Exit(code=4)', 'typer.Abort()']


# TODO: The commands of `xtl.autoproc` are about to be replaced
@pytest.mark.parametrize('program', [name for name in PROGRAMS if name != 'xtl.autoproc'])
def test_exit_codes_are_explained(program):
    for words, command in walk_commands(load(PROGRAMS[program]), program):
        codes, wrong = find_exits(inspect.getsource(sys.modules[command.callback.__module__]))
        assert wrong == [], ' '.join(words)
        # Also not with `ExitCode.ERROR`, which can't be explained
        assert codes - {ExitCode.SUCCESS} <= get_exit_codes(command.callback).keys(), ' '.join(words)


def test_all_exit_codes_are_in_the_docs():
    page = (DOCS / 'cli/index.rst').read_text(encoding='utf-8')
    table = page.partition('.. _job-exit-codes:')[0]
    assert re.findall(r'^   \* - ``(\d+)``$', table, re.MULTILINE) == [str(int(code)) for code in ExitCode]
    assert f'exit code {ExitCode.JOB_FAILED:d} ' in CLISettings.model_fields['job_failure_code'].description
