"""
Sphinx directive for the reference of XTL's programs, taken from their code::

    .. cli-help:: xtl.saxs

The program's commands and groups of commands get a section each, and the commands of a group are in sections within
that of the group. A section has:

- the docstring of the module that the command is in, or for a group and the program itself, that of their package. It
  is reStructuredText, for what is too long for the help. A group without one has the text of its help;
- the help of the command, as it looks in a terminal;
- its exit codes, from the decorator ``@exit_codes``.

Refer to a command with ``:ref:`xtl.saxs compare```. The styles are in ``_static/css/cli-help.css``.
"""

from collections.abc import Callable
import contextlib
import importlib
import inspect
import io
from unittest import mock

from docutils import nodes
from rich.console import Console
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from sphinx.util.docutils import SphinxDirective

WIDTH = 100
"""The width of the terminal, in characters: what fits next to the table of contents"""

COLORS = ('black', 'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'white')
"""The colors of a terminal, by their numbers"""

Words = tuple[str, ...]
"""What is typed to call a command or a group, *e.g.* ``('xtl.saxs', 'compare')``"""


def _load_app(program: str):
    """
    The app of a program, with its help finished.

    :raises ValueError: There is no such program.
    """
    from xtl.cli import entry_points
    from xtl.cli.utilities.scripts import Script

    for script in vars(entry_points).values():
        if isinstance(script, Script) and script.name == program:
            return script.load()
    raise ValueError(f'Unknown program: {program}')


def get_commands(program: str) -> dict[Words, Callable]:
    """
    The commands of a program, with the function that each one runs.

    :raises ValueError: There is no such program.
    """
    from xtl.cli.utilities.scripts import walk_commands

    return {words: command.callback for words, command in walk_commands(_load_app(program), program)}


def get_package(commands: dict[Words, Callable], group: Words) -> str:
    """
    The package that all commands of a group, or of a program, are in.
    """
    packages = [
        callback.__module__.split('.')[:-1] for words, callback in commands.items() if words[: len(group)] == group
    ]
    common = []
    for names in zip(*packages):
        if len(set(names)) > 1:
            break
        common.append(names[0])
    return '.'.join(common)


def _get_context(words: Words):
    """
    A command or group as typer calls it, and its context, without running it.
    """
    import typer.main

    command = typer.main.get_command(_load_app(words[0]))
    # With its settings, e.g. the names of the option for the help, which the groups and commands in it take from it
    context = command.context_class(command, info_name=words[0], **command.context_settings)
    for word in words[1:]:
        command = command.commands[word]
        context = command.context_class(command, info_name=word, parent=context)
    return command, context


def render_help(words: Words) -> Text:
    """
    The help of a command, with its styles.

    :param words: The words that call it.
    """
    import typer.rich_utils

    from xtl.cli.utilities import epilog
    from xtl.cli.utilities.typer_internals import restore_typer
    from xtl.tui.terminal import Look

    command, context = _get_context(words)
    if command.epilog == epilog:
        # Once per program in a terminal, but here it would be below each command
        command.epilog = None

    output = io.StringIO()
    restore_typer()  # if something was printed before
    get_console = typer.rich_utils._get_rich_console

    def get_docs_console(*args, **kwargs) -> Console:
        # The same on each computer that builds the docs
        console = get_console(*args, **kwargs)
        console.file = output
        console.legacy_windows = False
        console.no_color = False
        return console

    with (
        mock.patch.multiple(
            typer.rich_utils,
            _get_rich_console=get_docs_console,
            MAX_WIDTH=WIDTH,
            FORCE_TERMINAL=True,
            COLOR_SYSTEM='standard',
        ),
        mock.patch('xtl.cli.utilities.typer_internals.get_look', Look),
    ):
        # Typer prints the help itself; what it returns is empty
        with contextlib.redirect_stdout(output):
            command.get_help(context)

    text = Text.from_ansi(output.getvalue())
    lines = list(text.split('\n', allow_blank=True))
    for line in lines:
        line.rstrip()
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return Text('\n').join(lines)


def _get_classes(style: Style) -> list[str]:
    """
    The CSS classes of a style.
    """
    classes = [f'cli-{name}' for name in ('bold', 'dim', 'italic', 'underline') if getattr(style, name)]
    if style.color is not None and style.color.number is not None:
        # The bright variants look the same
        classes.append(f'cli-{COLORS[style.color.number % 8]}')
    return classes


def make_block(text: Text) -> nodes.literal_block:
    """
    A block with a styled text.
    """
    # NB: Sphinx highlights a block as code, without our styles, unless its source is set and differs from its text
    block = nodes.literal_block('cli-help', '', classes=['cli-help'])
    for segment in Segment.simplify(text.render(Console(file=io.StringIO()))):
        if not segment.text:
            continue
        style = segment.style or Style.null()
        classes = _get_classes(style)
        node: nodes.Node = nodes.Text(segment.text)
        if classes:
            node = nodes.inline('', '', node, classes=classes)
        if style.link:
            node = nodes.reference('', '', node, refuri=style.link, internal=False)
        block += node
    return block


def write_exit_codes(codes: dict[int, tuple[str, ...]], has_jobs: bool = False) -> str:
    """
    The exit codes of a command, as reStructuredText: a table with a row for each code and a paragraph for each of its
    reasons, after a link to the codes of all commands with jobs if it is one of them. Empty if it has none.
    """
    shared = ':ref:`exit codes of all commands with jobs <job-exit-codes>`'
    if not codes:
        return f'This command has the {shared}.' if has_jobs else ''
    lines = [f'This command has the {shared}, and the following:', ''] if has_jobs else []
    lines += ['.. list-table::', '   :header-rows: 1', '   :class: cli-exit-codes', '']
    lines += ['   * - Exit code', '     - Reason']
    for code, reasons in codes.items():
        first, *others = reasons
        lines += [f'   * - ``{int(code)}``', f'     - {first}']
        for reason in others:
            lines += ['', f'       {reason}']
    return '\n'.join(lines)


class CliHelpDirective(SphinxDirective):
    """
    A section for each command and group of a program.
    """

    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        program = self.arguments[0]
        try:
            self._commands = get_commands(program)
        except ValueError as e:
            raise self.error(str(e)) from e

        # The page has the title already
        content = self._parse_docstring(get_package(self._commands, (program,)))
        if (program,) in self._commands:
            return [*content, *self._make_reference((program,))]
        return [*content, *self._make_sections((program,))]

    def _make_sections(self, group: Words) -> list[nodes.Node]:
        """
        The sections of what is directly in a group, in the order of its help.
        """
        depth = len(group) + 1
        sections = []
        for words in dict.fromkeys(words[:depth] for words in self._commands if words[: len(group)] == group):
            title = ' '.join(words)
            section = nodes.section(names=[nodes.fully_normalize_name(title)])
            self.state.document.note_explicit_target(section, section)
            section += nodes.title('', '', nodes.literal(title, title))
            if words in self._commands:
                section += self._parse_docstring(self._commands[words].__module__)
                section += self._make_reference(words)
            else:
                text = self._parse_docstring(get_package(self._commands, words))
                section += text or nodes.paragraph('', _get_context(words)[0].help)
                section += self._make_sections(words)
            sections.append(section)
        return sections

    def _parse_docstring(self, module_name: str) -> list[nodes.Node]:
        """
        The docstring of a module or package, if it has one.
        """
        module = importlib.import_module(module_name)
        # Build the page again if the text changes, or the command that is in the same file
        self.env.note_dependency(inspect.getsourcefile(module))
        return self.parse_text_to_nodes(inspect.getdoc(module) or '')

    def _make_reference(self, words: Words) -> list[nodes.Node]:
        """
        The help and the exit codes of a command.
        """
        from xtl.cli.utilities.exit_codes import get_exit_codes

        command = self._commands[words]
        codes = write_exit_codes(get_exit_codes(command), getattr(command, 'has_jobs', False))
        return [make_block(render_help(words)), *self.parse_text_to_nodes(codes)]


def setup(app):
    app.add_directive('cli-help', CliHelpDirective)
    app.add_css_file('css/cli-help.css')
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
