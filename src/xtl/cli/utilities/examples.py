"""
Usage examples of commands, given as data. A command has them from :func:`examples`, and its
:class:`~xtl.cli.utilities.scripts.Script` writes them into the help, where the words that call the command are known.
The tests parse the examples of all commands, so that they can't name flags that a command doesn't have.
"""

from collections.abc import Callable
from dataclasses import dataclass
import re
from typing import Any, NamedTuple, TypeVar

Command = TypeVar('Command', bound=Callable[..., Any])

COMMAND_TAG = 'command'
"""What marks the command in the markup of an example. It isn't a style, so nothing changes by itself, but the help finds
the command by it"""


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

    def __init__(self, *lines: str, desc: str | None = None):
        """
        :param lines: What is typed after the command, *e.g.* ``'sample.dat -b background.dat'``, as in a shell. The
            command itself is added in the help. What follows a ``#`` with spaces around it is a comment.
        :param desc: What the lines show, which may have rich's markup.
        :raises ValueError: If there are no lines.
        """
        if not lines:
            raise ValueError('Expected at least one command line, which may be empty')
        # NB: Also a `#` in quotes starts a comment
        parts = [re.split(r'(?:^|\s+)#\s+', line.strip(), maxsplit=1) for line in lines]
        object.__setattr__(self, 'lines', tuple(ExampleLine(args, ''.join(comment)) for args, *comment in parts))
        object.__setattr__(self, 'desc', desc)


class CommandExamples(NamedTuple):
    """
    All examples of a command.
    """

    items: tuple[Example, ...]
    """The examples"""

    notes: str | None
    """What is said below them"""

    def to_markup(self, caller: str) -> str:
        """
        The examples as text for the help, with rich's markup.

        :param caller: The words that call the command, *e.g.* ``xtl.saxs subtract``.
        """
        from rich.markup import escape

        blocks = []
        for example in self.items:
            block = [f'[i]{example.desc}[/i]'] if example.desc else []
            for args, comment in example.lines:
                line = f'[success]>[/] [{COMMAND_TAG}]{escape(caller)}[/]{escape(f" {args}".rstrip())}'
                block.append(f'{line}  [muted]# {escape(comment)}[/]' if comment else line)
            blocks.append('\n'.join(block))
        if self.notes:
            blocks.append(self.notes)
        return 'EXAMPLES\n' + '\n\n'.join(blocks)


def examples(*items: Example, notes: str | None = None) -> Callable[[Command], Command]:
    """
    Give a command usage examples, which its help shows below its description.

    .. code-block:: python

        @app.command('subtract')
        @examples(
            Example('sample.dat -b background.dat'),
            Example(
                'sample1.dat sample2.dat -b background.dat',
                'sample*.dat -b background.dat  # all samples in the directory',
                desc='Subtract the same background from multiple datasets',
            ),
            notes='The datasets must have the same q values.',
        )
        @attach_console()
        def cli_subtract(...): ...

    :param items: The examples, the simplest first.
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
