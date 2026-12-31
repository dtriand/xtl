"""
Tests for the pages of the programs in the docs, and the directives that make them from the commands.
"""

import ast
import getpass
import importlib
import inspect
from pathlib import Path
import platform
import re
import sys

import pytest

from tests.cli.test_entry_points import SCRIPTS, load
from xtl.cli.utilities.exit_codes import get_exit_codes
from xtl.cli.utilities.scripts import walk_commands
from xtl.config.settings import CLISettings
from xtl.shared.cli import ExitCode

DOCS = Path(__file__).parents[2] / 'docs/source'
# The older tools have no pages
PROGRAMS = {script.name: script for script in SCRIPTS.values() if script.name.startswith('xtl.')}


@pytest.fixture
def cli_help(monkeypatch):
    pytest.importorskip('sphinx')
    monkeypatch.syspath_prepend(DOCS)
    return importlib.import_module('_helpers.cli_help')


@pytest.mark.parametrize('program', PROGRAMS)
def test_every_program_has_a_page(program):
    page = (DOCS / f'cli/{program}.rst').read_text(encoding='utf-8')
    assert re.findall(r'^\.\. cli-help:: (.+)$', page, re.MULTILINE) == [program]
    assert f'{program}.rst' in (DOCS / 'cli/index.rst').read_text(encoding='utf-8')


@pytest.mark.parametrize('program', PROGRAMS)
def test_help_is_the_same_on_every_computer(cli_help, program):
    load(PROGRAMS[program])
    for words in cli_help.get_commands(program):
        text = cli_help.render_help(words).plain
        assert text.lstrip().startswith(f'Usage: {" ".join(words)}')
        assert max(len(line) for line in text.splitlines()) <= cli_help.WIDTH
        # Rounded frames, also on Windows
        assert '╭─ Options' in text and '┌' not in text
        # Both names of the option, as in a terminal
        assert re.search(r'--help +-h ', text)
        for name in (str(Path.home()), str(Path.cwd()), platform.node(), getpass.getuser()):
            assert not re.search(rf'(?<!\w){re.escape(name)}(?!\w)', text), f'{" ".join(words)} has {name}'


def test_commands_and_their_packages(cli_help):
    commands = cli_help.get_commands('xtl.admin')
    assert sorted(commands) == [
        ('xtl.admin', 'clean'),
        ('xtl.admin', 'logs', 'list'),
        ('xtl.admin', 'logs', 'show'),
    ]
    assert cli_help.get_package(commands, ('xtl.admin',)) == 'xtl.cli.admin'
    assert cli_help.get_package(commands, ('xtl.admin', 'logs')) == 'xtl.cli.admin.logs'
    with pytest.raises(ValueError, match='Unknown program: nothing'):
        cli_help.get_commands('nothing')


def test_block_has_the_styles_and_links_of_the_help(cli_help):
    text = cli_help.render_help(('xtl.saxs', 'compare'))
    block = cli_help.make_block(text)
    assert block.astext() == text.plain

    nodes = {node.astext(): node for node in block.children}
    assert nodes['--csv']['classes'] == ['cli-bold', 'cli-cyan']
    assert nodes['datcmp']['refuri'].startswith('https://')
    assert nodes['datcmp'].children[0]['classes'] == ['cli-magenta']


def test_sections_of_a_page(cli_help, tmp_path):
    from docutils import nodes
    from sphinx.application import Sphinx
    from sphinx.util.docutils import docutils_namespace

    source, build = tmp_path / 'source', tmp_path / 'build'
    source.mkdir()
    source.joinpath('index.rst').write_text('Admin\n=====\n.. cli-help:: xtl.admin\n', encoding='utf-8')
    config = {'extensions': ['_helpers.shell_tabs', '_helpers.cli_help'], 'root_doc': 'index'}
    with docutils_namespace():
        app = Sphinx(source, None, build, build / 'doctrees', 'dummy', config, status=None, warning=None)
        app.build()
        page = app.env.get_doctree('index')

    def get_sections(node):
        return {child[0].astext(): child for child in node.children if isinstance(child, nodes.section)}

    commands = get_sections(page[0])
    assert list(commands) == ['xtl.admin logs', 'xtl.admin clean']
    in_logs = get_sections(commands['xtl.admin logs'])
    assert list(in_logs) == ['xtl.admin logs list', 'xtl.admin logs show']

    # The docstring of the module, the help and the exit codes, in this order
    clean = commands['xtl.admin clean']
    assert clean[1].astext().startswith('With one or more names')
    assert 'cli-help' in clean[-2]['classes'] and 'Usage: xtl.admin clean' in clean[-2].astext()
    assert 'cli-exit-codes' in clean[-1]['classes']
    # A command that only ends in the usual codes has no table
    assert 'cli-help' in in_logs['xtl.admin logs list'][-1]['classes']


def test_exit_codes_as_text(cli_help):
    text = cli_help.write_exit_codes({ExitCode.USAGE: ('Not found', 'Not known'), ExitCode.OUTPUT: ('Too large',)})
    assert text.startswith('.. list-table::')
    # One row per code, with a paragraph for each reason
    rows = re.findall(r'^   \* - (.+)\n     - (.+(?:\n\n       .+)*)$', text, re.MULTILINE)
    assert rows == [
        ('Exit code', 'Reason'),
        ('``2``', 'Not found\n\n       Not known'),
        ('``4``', 'Too large'),
    ]
    assert cli_help.write_exit_codes({}) == ''

    # Those of all commands with jobs are only linked
    link = '<job-exit-codes>`'
    assert '.. _job-exit-codes:' in (DOCS / 'cli/index.rst').read_text(encoding='utf-8')
    only_shared = cli_help.write_exit_codes({}, has_jobs=True)
    assert link in only_shared and 'list-table' not in only_shared
    both = cli_help.write_exit_codes({ExitCode.USAGE: ('Not found',)}, has_jobs=True)
    assert both.index(link) < both.index('list-table')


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
