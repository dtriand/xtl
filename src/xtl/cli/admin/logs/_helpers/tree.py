"""
The tree view of ``xtl.admin logs show``.
"""

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import re

from rich.console import Console, ConsoleOptions, RenderResult
from rich.style import Style
from rich.text import Text
from rich.tree import Tree

from xtl.cli.admin.logs._helpers.formatting import (
    LEVEL_STYLES,
    POOL_STYLE,
    Part,
    format_entry,
    join_lines,
    split_name,
)
from xtl.shared.cli.log_files import Entry, Level, LogFile

_NUMBERED_JOB = re.compile(r'.+\|\d+')
"""The name of a job that got its number from a pool, *e.g.* ``FitJob|1``"""


@dataclass
class _Node:
    """
    A pool, a job, or a step of a job, with its own messages and what it started.
    """

    label: str
    is_pool: bool = False
    is_step: bool = False
    entries: list[Entry] = field(default_factory=list)
    nodes: dict[str, '_Node'] = field(default_factory=dict)

    @property
    def worst(self) -> Level | None:
        """The highest level of the messages in it, also in the nodes below."""
        levels = [entry.level for entry in self.entries if entry.level is not None]
        levels += [worst for node in self.nodes.values() if (worst := node.worst) is not None]
        return max(levels, key=lambda level: level.rank, default=None)


def _split_path(name: str, steps: Mapping[str, str]) -> Iterator[tuple[str, _Node]]:
    """
    The nodes that lead to the messages of a logger, from the outer to the inner ones, still empty.

    :param name: The name of the logger.
    :param steps: The names of the steps, by those of their loggers.
    :return: For each, the name of its logger, and the node.
    """
    path = ''
    for is_pool, part in split_name(name):
        if is_pool:
            path = f'{path}.{part}' if path else part
            yield path, _Node(part, is_pool=True)
            continue
        # The numbers of steps come after the job. Others may have dots in their names
        job, *others = part.split('.')
        while others and not (_NUMBERED_JOB.fullmatch(job) or f'{path}.{job}.{others[0]}'.lstrip('.') in steps):
            job = f'{job}.{others.pop(0)}'
        path = f'{path}.{job}' if path else job
        yield path, _Node(job)
        for number in others:
            path, job = f'{path}.{number}', f'{job}.{number}'
            yield path, _Node(f'{job}: {steps[path]}' if path in steps else job, is_step=True)


def _build(entries: Iterable[Entry], steps: Mapping[str, str], hide: Collection[Part]) -> _Node:
    """
    Sort the entries into a tree. Nodes stay in the order in which they first appear, messages are sorted by time.
    """
    root = _Node('')
    printed, messages = [], []
    for entry in entries:
        (printed if entry.message is None else messages).append(entry)
    for entry in messages:
        node = root
        for name, new in _split_path(entry.name, steps):
            if (Part.POOL if new.is_pool else Part.JOB) not in hide:
                node = node.nodes.setdefault(name, new)
        node.entries.append(entry)

    def sort(node: _Node) -> None:
        node.entries.sort(key=lambda entry: (entry.date, entry.time))
        for child in node.nodes.values():
            sort(child)

    sort(root)
    # What was printed has no time, so it stays in its order
    root.entries[:0] = printed
    return root


def make_tree(log: LogFile, entries: Iterable[Entry], console: Console, hide: Collection[Part] = ()) -> Tree:
    """
    The messages of a log as a tree of pools, jobs and steps, under the command or the path of the log. Each has its own
    messages first, then what it started. What was printed is at the top.

    The name of a job has the color of the worst level in it, also of its steps, and their names have the same. Pools
    have a color of their own.

    :param log: The log.
    :param entries: Those of its entries to show.
    :param console: Where the tree will be printed, with :func:`print_tree`.
    :param hide: What to leave out. The date is always left out. Without pools or jobs, their messages and what they
        started move up in the tree.
    """
    # The branches say which pool and job it is
    hide_in_lines = {*hide, Part.DATE, Part.POOL, Part.JOB}

    def add(node: _Node, branch: Tree, node_style: str | Style) -> None:
        for entry in node.entries:
            if lines := [line for line in log.lines[entry.first - 1 : entry.last] if line.strip()]:
                branch.add(join_lines(console, format_entry(entry, lines, hide_in_lines)))
        for child in node.nodes.values():
            if child.is_pool:
                style = POOL_STYLE
            elif child.is_step:
                style = node_style
            else:
                # All that is below the root has messages, and those have levels
                style = console.get_style(LEVEL_STYLES[child.worst or Level.INFO]) + Style(bold=True)
            add(child, branch.add(join_lines(console, [Text(child.label, style)])), style)

    title = Text(log.command or str(log.path.absolute()), 'secondary')
    tree = Tree(join_lines(console, [title]), guide_style='muted')
    add(_build(entries, log.steps, hide), tree, '')
    return tree


@dataclass
class _Unfolded:
    """
    A tree with whole lines, whatever the width of the console.
    """

    tree: Tree

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        # Not `soft_wrap`, with which rich cuts off the lines of a tree
        yield from console.render(self.tree, options.update(width=1_000_000))


def print_tree(console: Console, tree: Tree) -> None:
    """
    Print a tree. In a terminal, long lines are folded within their branch; another program, *e.g.* ``grep``, gets them
    whole.
    """
    if console.is_terminal:
        console.print(tree)
    else:
        console.print(_Unfolded(tree), crop=False)
