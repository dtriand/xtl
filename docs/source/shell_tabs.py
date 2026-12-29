"""
Sphinx directives for shell commands that differ between shells, shown as tabs (with
`sphinx-design`). Tabs in the `shell` sync group switch together across the page, so a
reader picks their shell once.

Set an environment variable::

    .. set-env:: XTL_CONFIG /path/to/xtl.toml
       :windows: C:\\path\\to\\xtl.toml

A command in the syntax of each shell. If it takes several lines, start with an empty one::

    .. shell-command::
       :bash: less "$(xtl.admin logs show 3 --path)"
       :pwsh: Get-Content (xtl.admin logs show 3 --path) | more
       :cmd: for /f "delims=" %p in ('xtl.admin logs show 3 --path') do more "%p"

For text in the tabs, use a `tab-set` with the same sync group and keys::

    .. tab-set::
       :sync-group: shell

       .. tab-item:: Bash
          :sync: bash
       .. tab-item:: PowerShell
          :sync: pwsh
       .. tab-item:: cmd
          :sync: cmd
"""

from typing import NamedTuple

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective


class Shell(NamedTuple):
    """
    How the commands of a shell are shown.
    """

    label: str
    lexer: str
    prompt: str
    set_env: str
    """The command that sets an environment variable"""
    is_windows: bool


# By their sync keys
SHELLS = {
    'bash': Shell('Bash', 'console', '$ ', 'export {name}={value}', False),
    'pwsh': Shell('PowerShell', 'ps1con', 'PS> ', '$env:{name} = "{value}"', True),
    'cmd': Shell('cmd', 'doscon', '> ', 'set {name}={value}', True),
}


class _ShellTabsDirective(SphinxDirective):
    """
    Tabs with the commands of each shell.
    """

    def commands(self) -> dict[str, str]:
        """
        The commands by the sync keys of their shells, one per line.
        """
        raise NotImplementedError

    def run(self) -> list[nodes.Node]:
        commands = self.commands()
        lines = ['.. tab-set::', '   :sync-group: shell', '']
        for key, shell in SHELLS.items():
            lines += [
                f'   .. tab-item:: {shell.label}',
                f'      :sync: {key}',
                '',
                f'      .. code-block:: {shell.lexer}',
                '',
                *(f'         {shell.prompt}{line}' for line in commands[key].strip().splitlines()),
                '',
            ]

        container = nodes.container()
        self.state.nested_parse(StringList(lines, source=self.get_source_info()[0]), self.content_offset, container)
        return container.children


class SetEnvDirective(_ShellTabsDirective):
    """
    Tabs with the command that sets an environment variable in each shell, for the
    current session. The ``:windows:`` option gives a different value for the Windows
    shells (*e.g.* a Windows path).
    """

    required_arguments = 2
    final_argument_whitespace = True
    option_spec = {'windows': directives.unchanged}

    def commands(self) -> dict[str, str]:
        name, value = self.arguments
        windows = self.options.get('windows', value)
        return {
            key: shell.set_env.format(name=name, value=windows if shell.is_windows else value)
            for key, shell in SHELLS.items()
        }


class ShellCommandDirective(_ShellTabsDirective):
    """
    Tabs with the same command in the syntax of each shell, given as an option by its sync key.
    """

    option_spec = {key: directives.unchanged_required for key in SHELLS}

    def commands(self) -> dict[str, str]:
        if missing := [key for key in SHELLS if key not in self.options]:
            raise self.error(f'No command for: {", ".join(missing)}')
        return self.options


def setup(app):
    app.setup_extension('sphinx_design')
    app.add_directive('set-env', SetEnvDirective)
    app.add_directive('shell-command', ShellCommandDirective)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
