"""
Sphinx directive for the reference of XTL's programs, taken from their code::

    .. cli-help:: xtl.saxs

A group of commands can have a page of its own, and be left out of that of the program::

    .. cli-help:: xtl.autoproc v1

    .. cli-help:: xtl.autoproc
       :without: v1

The program's commands and groups of commands get a section each, and the commands of a group are in sections within
that of the group. A section has:

- the docstring of the module that the command is in, or for a group and the program itself, that of their package. It
  is reStructuredText, for what is too long for the help. A group without one has the text of its help;
- the help of the command, as it looks in a terminal;
- its exit codes, from the decorator ``@exit_codes``.

In the address of a page, a section is what is typed after the program or group that the page is about, *e.g.*
``xtl.saxs.html#compare`` or ``xtl.admin.html#logs-show``. The styles are in ``_static/css/cli-help.css``.

There is also a role to refer to a program, a group or a command, which links to where it is described::

    :cli:`xtl.saxs compare`, :cli:`xtl.admin logs show --latest`, :cli:`its log <xtl.admin logs show>`

It has the text as it is typed, also with arguments and flags. If there is no such command, the build has a warning.
"""

from collections.abc import Callable
import contextlib
import importlib
import inspect
import io
from unittest import mock

from docutils import nodes
from docutils.parsers.rst import directives
from rich.console import Console
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from sphinx import addnodes
from sphinx.util import logging
from sphinx.util.docutils import ReferenceRole, SphinxDirective
from sphinx.util.nodes import make_refnode

logger = logging.getLogger(__name__)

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


def find_command(text: str) -> Words:
    """
    The program, group or command that a text calls, without its arguments and flags.

    :param text: What is typed, *e.g.* ``xtl.admin logs show --latest``.
    :raises ValueError: There is no such program or command.
    """
    words = tuple(text.split())
    if not words:
        raise ValueError('No command given')
    commands = get_commands(words[0])
    length = max(n for n in range(1, len(words) + 1) if any(_is_in(command, words[:n]) for command in commands))
    found, others = words[:length], words[length:]
    # A group has no arguments, so this is a mistyped command
    if found not in commands and others and not others[0].startswith('-'):
        raise ValueError(f'Unknown command: {" ".join(words[: length + 1])}')
    return found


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
    context = command.context_class(command, info_name=words[0])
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

    command, context = _get_context(words)
    if command.epilog == epilog:
        # Once per program in a terminal, but here it would be below each command
        command.epilog = None

    output = io.StringIO()
    get_console = typer.rich_utils._get_rich_console

    def get_docs_console(*args, **kwargs) -> Console:
        # The same on each computer that builds the docs
        console = get_console(*args, **kwargs)
        console.file = output
        console.legacy_windows = False
        console.no_color = False
        return console

    with mock.patch.multiple(
        typer.rich_utils,
        _get_rich_console=get_docs_console,
        MAX_WIDTH=WIDTH,
        FORCE_TERMINAL=True,
        COLOR_SYSTEM='standard',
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


def _is_in(words: Words, group: Words) -> bool:
    """
    Whether a command is in a group, or is what the group's words call.
    """
    return words[: len(group)] == group


class CliHelpDirective(SphinxDirective):
    """
    A section for each command and group of a program, or of one of its groups.
    """

    required_arguments = 1
    final_argument_whitespace = True
    option_spec = {'without': directives.unchanged_required}

    def run(self) -> list[nodes.Node]:
        self._root = tuple(self.arguments[0].split())
        try:
            commands = get_commands(self._root[0])
        except ValueError as e:
            raise self.error(str(e)) from e
        self._commands = {words: command for words, command in commands.items() if _is_in(words, self._root)}
        if not self._commands:
            raise self.error(f'Unknown command: {" ".join(self._root)}')

        # The page has the title already. Links to the program or group go to its top
        self.env.domains['std'].note_hyperlink_target(' '.join(self._root), self.env.docname, '')
        content = self._parse_docstring(get_package(self._commands, self._root))
        if without := self.options.get('without'):
            group = (*self._root, *without.split())
            shown = {words: command for words, command in self._commands.items() if not _is_in(words, group)}
            if len(shown) == len(self._commands):
                raise self.error(f'Unknown command: {" ".join(group)}')
            self._commands = shown
        if self._root in self._commands:
            return [*content, *self._make_reference(self._root)]
        return [*content, *self._make_sections(self._root)]

    def _make_sections(self, group: Words) -> list[nodes.Node]:
        """
        The sections of what is directly in a group, in the order of its help.
        """
        depth = len(group) + 1
        sections = []
        for words in dict.fromkeys(words[:depth] for words in self._commands if words[: len(group)] == group):
            # The program is in the title of the page
            name = ' '.join(words[len(self._root) :])
            kind = 'command' if words in self._commands else 'commands'
            section = nodes.section(ids=[name.replace(' ', '-')], names=[nodes.fully_normalize_name(' '.join(words))])
            self.state.document.note_explicit_target(section, section)
            section += nodes.title('', '', nodes.literal(name, name), nodes.Text(f' {kind}'))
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


class CliRole(ReferenceRole):
    """
    A link to a program, a group or a command.
    """

    def run(self) -> tuple[list[nodes.Node], list[nodes.system_message]]:
        # Another text than the command isn't code
        text = nodes.inline if self.has_explicit_title else nodes.literal
        node = text(self.rawtext, self.title)
        try:
            words = find_command(self.target)
        except ValueError as e:
            logger.warning('%s', e, location=self.get_location())
            return [node], []
        target = nodes.fully_normalize_name(' '.join(words))
        # Its page may not have been read yet, see `resolve_link()`
        return [addnodes.pending_xref(self.rawtext, node, reftype='cli', reftarget=target, refwarn=True)], []


def resolve_link(app, env, node: addnodes.pending_xref, content: nodes.Element) -> nodes.reference | None:
    """
    The link for a :class:`CliRole`, once all pages were read. None if no page describes the command.
    """
    target = env.domains['std'].anonlabels.get(node['reftarget']) if node['reftype'] == 'cli' else None
    return make_refnode(app.builder, node['refdoc'], *target, content) if target else None


def setup(app):
    app.add_directive('cli-help', CliHelpDirective)
    app.add_role('cli', CliRole())
    app.connect('missing-reference', resolve_link)
    app.add_css_file('css/cli-help.css')
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
