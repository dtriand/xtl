"""
Usage examples of commands, given as data. A command has them from :func:`examples`, and its
:class:`~xtl.cli.utilities.scripts.Script` writes them into the help, where the words that call the command are known.
The tests parse the examples of all commands, so that they can't name flags that a command doesn't have.
"""

from collections.abc import Callable
from dataclasses import dataclass
import re
import textwrap
from typing import Any, NamedTuple, TypeVar

Command = TypeVar('Command', bound=Callable[..., Any])

_INDENT = '  '


class ExampleLine(NamedTuple):
    """
    One command line of an example.
    """

    args: str
    """What is typed after the command"""

    comment: str
    """What is said about it, without the ``#``. Empty if nothing is."""


@dataclass(frozen=True, init=False)
class Example:
    """
    One or more command lines that show the same thing.
    """

    lines: tuple[ExampleLine, ...]
    """The command lines"""

    desc: str | None
    """What they show"""

    notes: str | None
    """What is said below them"""

    def __init__(self, *lines: str, desc: str | None = None, notes: str | None = None):
        """
        :param lines: What is typed after the command, *e.g.* ``'sample.dat -b background.dat'``, as in a shell. The
            command itself is added in the help. What follows a ``#`` with spaces around it is a comment.
        :param desc: What the lines show, which may have rich's markup.
        :param notes: What to say below the lines, *e.g.* what they write. It is indented, and may have rich's markup.
        :raises ValueError: If there are no lines.
        """
        if not lines:
            raise ValueError('Expected at least one command line, which may be empty')
        # NB: Also a `#` in quotes starts a comment
        parts = [re.split(r'(?:^|\s+)#\s+', line.strip(), maxsplit=1) for line in lines]
        object.__setattr__(self, 'lines', tuple(ExampleLine(args, ''.join(comment)) for args, *comment in parts))
        object.__setattr__(self, 'desc', desc)
        object.__setattr__(self, 'notes', notes)

    def to_markup(self, caller: str) -> str:
        """
        The example as text for the help, with rich's markup.

        :param caller: The words that call the command, *e.g.* ``xtl.saxs subtract``.
        """
        from rich.markup import escape

        text = [f'[i]{self.desc}[/i]'] if self.desc else []
        for args, comment in self.lines:
            line = f'[green]>[/] {escape(f"{caller} {args}".rstrip())}'
            text.append(f'{line}  [dim]# {escape(comment)}[/]' if comment else line)
        if self.notes:
            text.append(textwrap.indent(self.notes, _INDENT))
        return '\n'.join(text)


@dataclass(frozen=True, init=False)
class TextFile:
    """
    What a file looks like that a command reads or writes. Subclasses color the lines of a format.
    """

    name: str
    """The name of the file"""

    lines: tuple[str, ...]
    """Its lines"""

    desc: str | None
    """What is said about it"""

    def __init__(self, name: str, *lines: str, desc: str | None = None):
        """
        :param name: The name of the file, as in the examples that use it.
        :param lines: The lines of the file, which are shown as they are, not taken for markup.
        :param desc: What to say about the file, which may have rich's markup.
        :raises ValueError: If there are no lines.
        """
        if not lines:
            raise ValueError('Expected at least one line in the file')
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'lines', lines)
        object.__setattr__(self, 'desc', desc)

    @property
    def text(self) -> str:
        """The contents of the file."""
        return '\n'.join(self.lines) + '\n'

    def to_markup(self, caller: str) -> str:
        """
        The file as text for the help, with rich's markup: its name, and its lines with an indent.

        :param caller: Not used, since a file doesn't depend on what the command is called.
        """
        from rich.markup import escape

        text = [f'[i]{self.desc}[/i]'] if self.desc else []
        text.append(f'[cyan]{escape(self.name)}[/]')
        text += [f'{_INDENT}{self._line_to_markup(line)}'.rstrip() for line in self.lines]
        return '\n'.join(text)

    def _line_to_markup(self, line: str) -> str:
        """A line with rich's markup."""
        from rich.markup import escape

        return escape(line)


class CsvFile(TextFile):
    """
    A CSV file. The names of the columns, after a ``#`` in the first line, are bold; other lines with one are comments.
    """

    def _line_to_markup(self, line: str) -> str:
        from rich.markup import escape

        if line.startswith('#'):
            return f'[{"bold" if line == self.lines[0] else "dim"}]{escape(line)}[/]'
        return '[dim],[/]'.join(escape(value) for value in line.split(','))


class CommandExamples(NamedTuple):
    """
    All examples of a command.
    """

    items: tuple[Example | TextFile, ...]
    """The examples, and the files that they use"""

    notes: str | None
    """What is said below them"""

    @property
    def lines(self) -> list[ExampleLine]:
        """The command lines of all examples."""
        return [line for item in self.items if isinstance(item, Example) for line in item.lines]

    @property
    def files(self) -> list[TextFile]:
        """The files that are shown."""
        return [item for item in self.items if isinstance(item, TextFile)]

    def to_markup(self, caller: str) -> str:
        """
        The examples as text for the help, with rich's markup.

        :param caller: The words that call the command, *e.g.* ``xtl.saxs subtract``.
        """
        blocks = [item.to_markup(caller) for item in self.items]
        if self.notes:
            blocks.append(self.notes)
        return 'EXAMPLES\n' + '\n\n'.join(blocks)


def examples(*items: Example | TextFile, notes: str | None = None) -> Callable[[Command], Command]:
    """
    Give a command usage examples, which its help shows below its description, also with the files that they use.

    .. code-block:: python

        @app.command('subtract')
        @examples(
            Example('sample.dat -b background.dat'),
            Example(
                'sample1.dat sample2.dat -b background.dat',
                'sample*.dat -b background.dat  # all samples in the directory',
                desc='Subtract the same background from multiple datasets',
            ),
            Example('samples.csv', desc='Read the names from a file'),
            CsvFile('samples.csv', '# sample,background', 'sample.dat,background.dat'),
            notes='The datasets must have the same q values.',
        )
        @attach_console()
        def cli_subtract(...): ...

    :param items: The examples, the simplest first, and what the files in them look like (:class:`TextFile`,
        :class:`CsvFile`).
    :param notes: What to say below the examples, which may have rich's markup.
    :return: The decorator for the command.
    :raises ValueError: If there are no examples.
    """
    if not items:
        raise ValueError('Expected at least one example')

    def decorator(func: Command) -> Command:
        # Other decorators copy it with `functools.wraps`, so their order doesn't matter
        func.__xtl_examples__ = CommandExamples(items, notes)  # pyright: ignore[reportAttributeAccessIssue]
        return func

    return decorator


def get_examples(func: Callable[..., Any]) -> CommandExamples | None:
    """
    The examples of a command, if it has any.
    """
    return getattr(func, '__xtl_examples__', None)
