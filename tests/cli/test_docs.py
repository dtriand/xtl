"""
Tests for the pages of the programs in the docs, and the directives that make them from the commands.
"""

import ast
import getpass
import inspect
import io
from pathlib import Path
import platform
import re
import sys

import pytest

from tests.cli.test_entry_points import SCRIPTS, load
import xtl.cli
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
    return pytest.importorskip('cli_help')


@pytest.mark.parametrize('program', PROGRAMS)
def test_every_program_has_a_page(program):
    page = (DOCS / f'cli/{program}.rst').read_text(encoding='utf-8')
    assert re.findall(r'^\.\. cli-help:: (.+)$', page, re.MULTILINE) == [program]
    contents = (DOCS / 'cli/index.rst').read_text(encoding='utf-8')
    assert f'{program}.rst' in contents
    # What is left out has a page of its own
    for group in re.findall(r'^   :without: (.+)$', page, re.MULTILINE):
        name = f'{program}-{group}.rst'
        assert f'.. cli-help:: {program} {group}\n' in (DOCS / 'cli' / name).read_text(encoding='utf-8')
        assert name in contents


@pytest.mark.parametrize('program', PROGRAMS)
def test_help_is_the_same_on_every_computer(cli_help, program):
    load(PROGRAMS[program])
    for words in cli_help.get_commands(program):
        text = cli_help.render_help(words).plain
        assert text.lstrip().startswith(f'Usage: {" ".join(words)}')
        assert max(len(line) for line in text.splitlines()) <= cli_help.WIDTH
        # Rounded frames, also on Windows
        assert '╭─ Options' in text and '┌' not in text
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


@pytest.fixture
def build_page(cli_help, tmp_path):
    """
    Builds a page with some text and the directive, and returns the page, with its links, and what Sphinx says about it.
    """
    from sphinx.application import Sphinx
    from sphinx.util.docutils import docutils_namespace

    def build_page(directive: str, text: str = ''):
        source, build = tmp_path / 'source', tmp_path / 'build'
        source.mkdir()
        page = f'Title\n=====\n{text}\n\n.. cli-help:: {directive}\n'
        source.joinpath('index.rst').write_text(page, encoding='utf-8')
        config = {'extensions': ['shell_tabs', 'cli_help'], 'root_doc': 'index'}
        warnings = io.StringIO()
        with docutils_namespace():
            app = Sphinx(source, None, build, build / 'doctrees', 'dummy', config, status=None, warning=warnings)
            app.build()
            return app.env.get_and_resolve_doctree('index', app.builder)[0], warnings.getvalue()

    return build_page


def get_sections(node) -> dict:
    from docutils import nodes

    return {child[0].astext(): child for child in node.children if isinstance(child, nodes.section)}


def get_ids(node) -> dict[str, list[str]]:
    return {title: section['ids'] for title, section in get_sections(node).items()}


def test_sections_of_a_page(build_page):
    page, _ = build_page('xtl.admin')
    # They are in the address of the page: `xtl.admin.html#logs-list`
    assert get_ids(page) == {'logs commands': ['logs'], 'clean command': ['clean']}
    commands = get_sections(page)
    assert get_ids(commands['logs commands']) == {
        'logs list command': ['logs-list'],
        'logs show command': ['logs-show'],
    }
    in_logs = get_sections(commands['logs commands'])

    # The docstring of the module, the help and the exit codes, in this order
    clean = commands['clean command']
    assert clean[1].astext().startswith('With one or more names')
    assert 'cli-help' in clean[-2]['classes'] and 'Usage: xtl.admin clean' in clean[-2].astext()
    assert 'cli-exit-codes' in clean[-1]['classes']
    # A command that only ends in the usual codes has no table
    assert 'cli-help' in in_logs['logs list command'][-1]['classes']


def test_page_of_a_group(build_page):
    page, _ = build_page('xtl.admin logs')
    assert get_ids(page) == {'list command': ['list'], 'show command': ['show']}


def test_page_without_a_group(build_page):
    page, _ = build_page('xtl.admin\n   :without: logs')
    assert get_ids(page) == {'clean command': ['clean']}


@pytest.mark.parametrize('directive', ['xtl.admin nothing', 'xtl.admin\n   :without: nothing'])
def test_page_of_an_unknown_group(build_page, directive):
    page, warnings = build_page(directive)
    assert get_ids(page) == {} and 'Unknown command: xtl.admin nothing' in warnings


@pytest.mark.parametrize(
    'text, expected',
    [
        ('xtl.admin', ('xtl.admin',)),
        ('xtl.admin clean', ('xtl.admin', 'clean')),
        ('xtl.admin logs', ('xtl.admin', 'logs')),
        ('xtl.admin logs --help', ('xtl.admin', 'logs')),
        ('xtl.admin logs show xtl.saxs compare', ('xtl.admin', 'logs', 'show')),
        ('xtl.config deps atsas', ('xtl.config', 'deps')),
    ],
)
def test_find_command(cli_help, text, expected):
    assert cli_help.find_command(text) == expected


@pytest.mark.parametrize(
    'text, message',
    [
        ('xtl.nothing clean', 'Unknown program: xtl.nothing'),
        ('xtl.admin claen', 'Unknown command: xtl.admin claen'),
        ('xtl.admin logs shwo 3', 'Unknown command: xtl.admin logs shwo$'),
    ],
)
def test_find_unknown_command(cli_help, text, message):
    with pytest.raises(ValueError, match=message):
        cli_help.find_command(text)


def test_links_to_commands(build_page):
    from docutils import nodes

    page, warnings = build_page(
        'xtl.admin',
        ':cli:`xtl.admin`, :cli:`xtl.admin logs show --latest`, :cli:`its log <xtl.admin logs>`, '
        ':cli:`xtl.admin claen`, :cli:`xtl.saxs compare`',
    )
    # The first ones, before those in the help
    links = [link for link in page[1].findall(nodes.reference)]
    assert [(link.astext(), link.get('refid')) for link in links] == [
        ('xtl.admin', None),
        ('xtl.admin logs show --latest', 'logs-show'),
        ('its log', 'logs'),
    ]
    assert [isinstance(link[0], nodes.literal) for link in links] == [True, True, False]
    # Not a command, and a command without a page
    assert 'Unknown command: xtl.admin claen' in warnings
    assert 'reference target not found: xtl.saxs compare' in warnings


def test_links_name_commands(cli_help):
    """All links in the docs, also in the docstrings of commands."""
    texts = {}
    for file in [*DOCS.rglob('*.rst'), *Path(xtl.cli.__file__).parent.rglob('*.py')]:
        for text in re.findall(r':cli:`([^`]+)`', file.read_text(encoding='utf-8')):
            title_and_target = re.fullmatch(r'.+<(.+)>', text, re.DOTALL)
            texts[title_and_target[1] if title_and_target else text] = file.name
    assert texts
    for text in texts:
        cli_help.find_command(text)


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


# TODO: These are about to be replaced
OLD_COMMANDS = {('xtl.autoproc', name) for name in ('options', 'fixnml', 'summarize', 'process_v1', 'process_wf_v1')}


@pytest.mark.parametrize('program', PROGRAMS)
def test_exit_codes_are_explained(program):
    for words, command in walk_commands(load(PROGRAMS[program]), program):
        if words in OLD_COMMANDS:
            continue
        codes, wrong = find_exits(inspect.getsource(sys.modules[command.callback.__module__]))
        assert wrong == [], ' '.join(words)
        # Also not with `ExitCode.ERROR`, which can't be explained
        assert codes - {ExitCode.SUCCESS} <= get_exit_codes(command.callback).keys(), ' '.join(words)


def test_all_exit_codes_are_in_the_docs():
    page = (DOCS / 'cli/index.rst').read_text(encoding='utf-8')
    table = page.partition('.. _job-exit-codes:')[0]
    assert re.findall(r'^   \* - ``(\d+)``$', table, re.MULTILINE) == [str(int(code)) for code in ExitCode]
    assert f'exit code {ExitCode.JOB_FAILED:d} ' in CLISettings.model_fields['job_failure_code'].description
