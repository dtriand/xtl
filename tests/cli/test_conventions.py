"""
What all commands do in the same way. This is checked in their source, without importing them, since it also is about
code that only runs in some cases, such as questions.
"""

import ast
from collections.abc import Iterator
from pathlib import Path
import re

import pytest
from rich.errors import MissingStyle

import xtl.cli
import xtl.tui
from xtl.tui.console import ConsoleIO

DIRECTORY = Path(xtl.cli.__file__).parent
TUI_DIRECTORY = Path(xtl.tui.__file__).parent

# Where the console and its flags are made, the old console, and programs that aren't on `@attach_console()`
EXEMPT = {
    'utilities/console.py',
    'utilities/art/__main__.py',
    'utilities/art/tools/gallery.py',
    'cliio.py',
    'cli_diffplot.py',
    'cli_difftegrate.py',
    'cli_h5peek.py',
}
EXEMPT_DIRECTORIES = {'autoproc'}

CONSOLES = {'Console', 'LoggedConsole', 'ConsoleIO', 'CliIO'}
FLAGS = {'-v', '--verbose', '--debug', '--yes'}
QUESTIONS = {'confirm', 'ask', 'input', 'prompt'}

COLORS = {'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'dim'}
ATTRIBUTES = {'bold', 'b', 'italic', 'i', 'underline', 'u', 'reverse', 'r', 'not', 'on'}
MAY_NAME_COLORS = {
    # Programs that aren't on `@attach_console()`
    'cliio.py',
    'cli_diffplot.py',
    'cli_difftegrate.py',
    'cli_h5peek.py',
    'cli_pdbapi.py',
    # Pictures have their own colors
    'utilities/art/drawing.py',
    'utilities/art/special.py',
    'utilities/art/static.py',
}
TUI_MAY_NAME_COLORS = {
    # Where the styles are made
    'styles.py',
}
TUI_DIRECTORIES_MAY_NAME_COLORS = {'forms'}  # They are drawn by textual, which doesn't know our styles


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


def is_command(node: ast.AST) -> bool:
    """Whether a function is a command, whose docstring is its help."""
    decorators = getattr(node, 'decorator_list', [])
    return any(isinstance(decorator, ast.Call) and get_name(decorator.func) == 'command' for decorator in decorators)


def get_strings(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """
    The strings of a module with their lines, without docstrings other than those of commands. The values in f-strings
    are left out.
    """
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and not is_command(node)
    }
    parts = {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in node.values}
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            yield node.lineno, ''.join(str(p.value) if isinstance(p, ast.Constant) else '{}' for p in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings | parts:
            yield node.lineno, node.value


def find_wrong_styles(source: str) -> list[str]:
    """
    Colors that a module names itself, instead of one of our styles such as ``error``, and styles that don't exist. Rich
    ignores those in markup, without an error.
    """
    tree, console, mistakes = ast.parse(source), ConsoleIO(), []

    def check(line: int, style: str, *, is_style: bool) -> None:
        words = {word.removeprefix('bright_') for word in style.split()}
        if words & COLORS and words <= COLORS | ATTRIBUTES:
            mistakes.append(f'line {line}: names the color {style!r}')
        elif is_style:
            try:
                console.get_style(style)
            except MissingStyle:
                mistakes.append(f'line {line}: {style!r} is no style')

    for line, text in get_strings(tree):
        check(line, text, is_style=False)
        for tag in re.findall(r'\[([a-z][^\[\]=]*)\]', text):
            # Other text in brackets isn't closed
            check(line, tag, is_style='[/' in text and '{}' not in tag)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg and node.arg.endswith('style'):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                if not {word.removeprefix('bright_') for word in node.value.value.split()} & COLORS:
                    check(node.value.lineno, node.value.value, is_style=True)
    return mistakes


def test_styles():
    mistakes = {}
    for directory, files, directories in (
        (DIRECTORY, MAY_NAME_COLORS, EXEMPT_DIRECTORIES),
        (TUI_DIRECTORY, TUI_MAY_NAME_COLORS, TUI_DIRECTORIES_MAY_NAME_COLORS),
    ):
        for file in directory.rglob('*.py'):
            path = file.relative_to(directory)
            if path.as_posix() in files or path.parts[0] in directories:
                continue
            if found := find_wrong_styles(file.read_text(encoding='utf-8')):
                mistakes[f'{directory.name}/{path.as_posix()}'] = found
    assert mistakes == {}


@pytest.mark.parametrize(
    'body, messages',
    [
        ("print('a', style='red')", ["names the color 'red'"]),
        ("print(f'[bold red]{a}[/]')", ["names the color 'bold red'"]),
        ("STYLES = {1: 'bright_green'}", ["names the color 'bright_green'"]),
        ("print('a', style='eror')", ["'eror' is no style"]),
        ("print(f'[eror]{a}[/]')", ["'eror' is no style"]),
        # Rich can't combine names with something else
        ("Table(title_style='bold error')", ["'bold error' is no style"]),
        ("print('[bold][error]a[/][/]', style='secondary')", []),
        ("print(f'[{style}]a[/] [link=https://a.b]c[/link]')", []),
        # No styles
        ("print('[options] are read'); a = 'red wine'", []),
        ("def f():\n    'Not the help: [red]a[/]'", []),
        # The help of a command
        ("@app.command('f')\ndef f(): 'Reads [red]a[/]'", ["names the color 'red'"]),
        ("@app.command('f')\ndef f(): 'Reads [eror]a[/]'", ["'eror' is no style"]),
    ],
)
def test_find_wrong_styles(body, messages):
    assert [re.sub(r'^line \d+: ', '', mistake) for mistake in find_wrong_styles(body)] == messages


def test_commands():
    mistakes = {}
    for file in DIRECTORY.rglob('*.py'):
        path = file.relative_to(DIRECTORY)
        if path.as_posix() in EXEMPT or path.parts[0] in EXEMPT_DIRECTORIES:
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
