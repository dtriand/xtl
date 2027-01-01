"""
Sphinx directives for tables generated from XTL's settings, so that the docs follow the code.

The shells XTL writes batch files for, with their executables, and a note for each (a shell without one is a
warning)::

    .. shells::
       :bash: The default on Linux and macOS.
       :cmd: The default on Windows.

The keys of a dependency's table in ``xtl.toml``, with their descriptions::

    .. dependency-keys::

The known dependencies, the programs XTL looks for, and the commands that need them (those that declare them with
``@attach_console(requires=...)``)::

    .. dependency-programs::
"""

from collections import defaultdict
from collections.abc import Iterator

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

from xtl.jobs.shells import Shell

logger = logging.getLogger(__name__)

# Without the system's default, which is one of the others
SHELLS = [member.get() for member in Shell if member != Shell.DEFAULT]


class _TableDirective(SphinxDirective):
    """
    A ``list-table``, from a header and rows of reST text.
    """

    header: tuple[str, ...]
    widths: str

    def get_rows(self) -> Iterator[tuple[str, ...]]:
        raise NotImplementedError

    def run(self) -> list[nodes.Node]:
        lines = ['.. list-table::', '   :header-rows: 1', f'   :widths: {self.widths}', '']
        for first, *others in (self.header, *self.get_rows()):
            lines += [f'   * - {first}', *(f'     - {cell}' for cell in others)]
        return self.parse_text_to_nodes('\n'.join(lines))


class ShellsDirective(_TableDirective):
    """
    The shells XTL writes batch files for, with their executables; a note for each shell by its name, e.g.
    ``:bash: The default on Linux and macOS.``
    """

    header = ('Shell', 'Executable', 'Notes')
    widths = '15 35 50'
    option_spec = {shell.name: directives.unchanged for shell in SHELLS}

    def get_rows(self) -> Iterator[tuple[str, ...]]:
        for shell in SHELLS:
            if shell.name not in self.options:
                logger.warning('No note for the shell %s', shell.name, location=self.get_location())
            yield f'``{shell.name}``', f'``{shell.executable}``', self.options.get(shell.name, '')


class DependencyKeysDirective(_TableDirective):
    """
    The keys of a dependency's table in ``xtl.toml``, with their descriptions.
    """

    header = ('Key', 'Description')
    widths = '20 80'

    def get_rows(self) -> Iterator[tuple[str, ...]]:
        from xtl.config.settings import DependencySettings

        for name, field in DependencySettings.model_fields.items():
            if not field.exclude:
                yield f'``{name}``', field.description or ''


class DependencyProgramsDirective(_TableDirective):
    """
    The known dependencies, the programs XTL looks for, and the commands that need them.
    """

    header = ('Dependency', 'Programs', 'Used by')
    widths = '20 30 50'

    def get_rows(self) -> Iterator[tuple[str, ...]]:
        from xtl import settings

        used_by = get_commands_by_dependency()
        for name, dependency in settings.dependencies.items():
            programs = ', '.join(f':ext:`{name}:{program}`' for program in sorted(dependency.provides, key=str.lower))
            commands = ', '.join(f'``{command}``' for command in used_by[name])
            yield f'``{name}``', programs, f':ext:`{name}`' + (f': {commands}' if commands else '')


def get_commands_by_dependency() -> dict[str, list[str]]:
    """
    The commands of XTL's programs that declare each dependency, e.g. ``{'atsas': ['xtl.saxs compare']}``.
    """
    import typer

    from xtl.cli import entry_points
    from xtl.cli.utilities.scripts import Script, walk_commands

    used_by = defaultdict(list)
    for script in vars(entry_points).values():
        if not isinstance(script, Script):
            continue
        try:
            app = script.load()
        except Exception as e:
            logger.warning('Cannot load the command %s: %s', script.name, e)
            continue
        if isinstance(app, typer.Typer):
            for words, command in walk_commands(app, script.name):
                for dependency in getattr(command.callback, 'dependencies', ()):
                    used_by[dependency].append(' '.join(words))
    for commands in used_by.values():
        commands.sort()
    return used_by


def setup(app):
    app.add_directive('shells', ShellsDirective)
    app.add_directive('dependency-keys', DependencyKeysDirective)
    app.add_directive('dependency-programs', DependencyProgramsDirective)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
