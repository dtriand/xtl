"""
What all commands do in the same way. This is checked in their source, without importing them, since it also is about
code that only runs in some cases, such as questions.
"""

import ast
from pathlib import Path

import pytest

import xtl.cli

DIRECTORY = Path(xtl.cli.__file__).parent

# Where the console and its flags are made, the old console, and programs that aren't on `@attach_console()`
EXEMPT = {'utilities/console.py', 'cliio.py', 'cli.py', 'cli_diffplot.py', 'cli_difftegrate.py', 'cli_h5peek.py'}
# The commands of `xtl.autoproc` that are still the old ones
EXEMPT |= {'autoproc/fixnml.py', 'autoproc/options.py', 'autoproc/summarize.py'}
EXEMPT_DIRECTORIES = {'autoproc/v1'}

CONSOLES = {'Console', 'LoggedConsole', 'ConsoleIO', 'CliIO'}
FLAGS = {'-v', '--verbose', '--debug', '--yes'}
QUESTIONS = {'confirm', 'ask', 'input', 'prompt'}


def get_name(node: ast.expr) -> str | None:
    """The last part of a name, e.g. ``print`` for ``console.print``."""
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None


def get_calls(node: ast.AST) -> dict[str, ast.Call]:
    return {name: call for call in ast.walk(node) if isinstance(call, ast.Call) and (name := get_name(call.func))}


def get_yes(command: ast.FunctionDef | ast.AsyncFunctionDef) -> bool | None:
    """Whether a function asks ``@attach_console()`` for ``--yes``. None if it doesn't have that decorator."""
    for decorator in command.decorator_list:
        if isinstance(decorator, ast.Call) and get_name(decorator.func) == 'attach_console':
            return any(keyword.arg == 'yes' and ast.unparse(keyword.value) == 'True' for keyword in decorator.keywords)
    return None


def find_mistakes(source: str) -> list[str]:
    """
    What the commands in a module don't do as all others.
    """
    tree, mistakes = ast.parse(source), []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if get_name(node.func) in CONSOLES:
            mistakes.append(f'line {node.lineno}: makes its own console')
        if get_name(node.func) in ('Option', 'CLIFlags'):
            flags = {arg.value for arg in node.args if isinstance(arg, ast.Constant)} & FLAGS
            if flags:
                mistakes.append(f'line {node.lineno}: has its own {", ".join(sorted(flags))}')

    functions = {
        node.name: node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for command in functions.values():
        if (yes := get_yes(command)) is None:
            continue
        # The command, and the functions of the module that it uses, also through others
        used, new = set(), {command.name}
        while new:
            used |= new
            names = {node.id for name in new for node in ast.walk(functions[name]) if isinstance(node, ast.Name)}
            new = (names & functions.keys()) - used
        calls = {name for function in used for name in get_calls(functions[function])}

        if yes and calls & QUESTIONS:
            mistakes.append(f'{command.name}: has --yes, but asks with {", ".join(sorted(calls & QUESTIONS))}()')
        if yes and 'confirm_or_exit' not in calls:
            mistakes.append(f'{command.name}: has --yes, but no confirm_or_exit()')
        if not yes and 'confirm_or_exit' in calls:
            mistakes.append(f'{command.name}: confirm_or_exit() needs --yes')
    return mistakes


def test_commands():
    mistakes = {}
    for file in DIRECTORY.rglob('*.py'):
        path = file.relative_to(DIRECTORY)
        if path.as_posix() in EXEMPT or path.parent.as_posix() in EXEMPT_DIRECTORIES:
            continue
        if found := find_mistakes(file.read_text(encoding='utf-8')):
            mistakes[path.as_posix()] = found
    assert mistakes == {}


class TestFindMistakes:
    """That the check itself finds them."""

    @pytest.mark.parametrize(
        'body, message',
        [
            ('cli = Console(verbose=1)', 'line 1: makes its own console'),
            ('errors = xtl.tui.console.ConsoleIO(stderr=True)', 'line 1: makes its own console'),
            ("def f(verbose: int = typer.Option(0, '-v', '--verbose')): ...", 'line 1: has its own --verbose, -v'),
            ("def f(yes: Annotated[bool, typer.Option('--yes')]): ...", 'line 1: has its own --yes'),
        ],
    )
    def test_consoles_and_flags(self, body, message):
        assert find_mistakes(body) == [message]

    @pytest.mark.parametrize(
        'yes, body, messages',
        [
            (True, 'console.confirm_or_exit("Start?")', []),
            (False, 'console.confirm("Start?"); console.ask("Name")', []),
            (
                True,
                'console.confirm_or_exit("Start?")\n    if a:\n        b = console.ask("Name")',
                ['has --yes, but asks with ask()'],
            ),
            (
                True,
                'console.confirm("Start?")',
                ['has --yes, but asks with confirm()', 'has --yes, but no confirm_or_exit()'],
            ),
            (False, 'console.confirm_or_exit("Start?")', ['confirm_or_exit() needs --yes']),
            # Through other functions, that may call each other
            (
                True,
                'start(console)',
                ['has --yes, but asks with input()'],
            ),
        ],
    )
    @pytest.mark.parametrize('kind', ['def', 'async def'])
    def test_questions(self, kind, yes, body, messages):
        source = (
            f'@app.command()\n@attach_console(yes={yes}, jobs=True)\n{kind} command(*, console):\n    {body}\n'
            'def start(console):\n    console.confirm_or_exit("Start?")\n    choose(console)\n'
            'def choose(console):\n    if not console.input():\n        start(console)\n'
        )
        assert find_mistakes(source) == [f'command: {message}' for message in messages]
