"""
.. |BatchFile| replace:: :class:`BatchFile <xtl.jobs.batchfiles.BatchFile>`
.. |BaseShell| replace:: :class:`BaseShell <xtl.jobs.shells.BaseShell>`
.. |Shell| replace:: :class:`Shell <xtl.jobs.shells.Shell>`
.. |DefaultShell| replace:: :class:`DefaultShell <xtl.jobs.shells.DefaultShell>`
.. |BashShell| replace:: :class:`BashShell <xtl.jobs.shells.BashShell>`
.. |CmdShell| replace:: :class:`CmdShell <xtl.jobs.shells.CmdShell>`
.. |PowerShell| replace:: :class:`PowerShell <xtl.jobs.shells.PowerShell>`
.. |ShellType| replace:: :class:`ShellType <xtl.jobs.shells.ShellType>`

Configuration for different shells used for |BatchFile| generation and execution.

This module provides a set of predefined shell configurations, including:

* |BashShell|: Configuration for the Bash shell.
* |CmdShell|: Configuration for the Windows Command Prompt shell
* |PowerShell|: Configuration for the Windows PowerShell shell.

Additionally, it defines a |DefaultShell| that selects the appropriate shell based on
the operating system.

New shell configurations can be created by subclassing the |BaseShell| dataclass and
overriding the default parameters. Type checking is facilitated through the |ShellType|
type alias.

Lastly, the |Shell| enum provides a convenient way to reference and retrieve instances
of the supported shell configurations.

.. code-block:: python

    from xtl.jobs.shells import Shell, ShellType

    bash = Shell.BASH.get()  # Returns an instance of BashShell
    assert isinstance(bash, ShellType)  # True

Shell instances are implemented as frozen dataclass singletons to ensure that only one
immutable instance is created per interpreter session. Comparison can be performed
between |Shell| enum members and |BaseShell| instances directly.

.. code-block:: python

    from xtl.jobs.shells import Shell, BashShell

    assert BashShell() is BashShell()  # True
    assert BashShell() == Shell.BASH  # True

Implementing a new shell configuration involves subclassing |BaseShell| and overriding
the default class variables to match the desired shell's properties.

.. code-block:: python

    from xtl.jobs.shells import BaseShell

    class CshShell(BaseShell):
        name: str = 'csh'
        executable: str = '/bin/csh'
        is_posix: bool = True
        shebang: str = '#!/bin/csh'
        comment_char: str = '#'
        new_line_char: str = '\\n'
        batch_extension: str = '.csh'
        batch_command: str = '{executable} {batch_file} {batch_arguments}'

    csh = CshShell()
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import re
import shlex
import subprocess
from typing import ClassVar, Iterable, Optional

from xtl_core.system.compatibility import OS_WINDOWS
from xtl_core.system.compatibility.py310 import StrEnum


__all__ = [
    'Shell',
    'ShellType',
    'BaseShell',
    'BashShell',
    'CmdShell',
    'PowerShell',
    'DefaultShell',
    'CHECK_MARKER',
    'GUARD_MESSAGE',
    'GUARD_RETURN_CODE',
]


CHECK_MARKER = 'xtl-check'
"""The first word of the lines that a dependency check prints, e.g. ``xtl-check executable datcmp 0`` (0 if found)"""

GUARD_MESSAGE = 'xtl: {executable} not found'
"""What a guard line writes to stderr if its executable isn't found (see :meth:`BaseShell.get_guard_command`)"""

GUARD_RETURN_CODE = 127
"""The exit code of a batch file ended by a guard line: the one of POSIX shells for a command that isn't found"""


class Shell(StrEnum):
    """
    Enumerator of supported shells for batch file generation and execution.
    """

    DEFAULT = 'default'
    """The default shell for the current operating system
    (see: :class:`DefaultShell <xtl.jobs.shells.DefaultShell>`)"""
    BASH = 'bash'
    """The Bash shell
    (see: :class:`BashShell <xtl.jobs.shells.BashShell>`)"""
    CMD = 'cmd'
    """The Windows Command Prompt shell
    (see: :class:`CmdShell <xtl.jobs.shells.CmdShell>`)"""
    POWERSHELL = 'powershell'
    """The Windows PowerShell shell
    (see: :class:`PowerShell <xtl.jobs.shells.PowerShell>`)"""

    def get(self) -> ShellType:
        """
        Get an instance of the shell configuration corresponding to this enum member.
        """
        mapping = {
            Shell.DEFAULT: DefaultShell,
            Shell.BASH: BashShell,
            Shell.CMD: CmdShell,
            Shell.POWERSHELL: PowerShell,
        }
        return mapping[self]()

    def __eq__(self, other):
        if isinstance(other, ShellType):
            return self.get() == other
        return super().__eq__(other)

    def __hash__(self):
        return super().__hash__()


@dataclass(frozen=True)
class BaseShell:
    """
    Data container for different shell configurations. This dataclass is mainly used
    for configuring the generation of |BatchFile| and their execution.

    This class should always be subclassed by overriding the default class variables.

    :raises ValueError: If the `batch_command` f-string is invalid
    :raises TypeError: If attempting to instantiate the base class directly
    """

    name: str = field(init=False)
    """The name of the shell"""
    executable: str = field(init=False)
    """The path to the shell executable"""
    is_posix: bool = field(init=False)
    """Whether the shell is POSIX compliant"""

    # Shell syntax properties
    shebang: str = field(init=False, repr=False)
    """The first line of a batch file: the shebang line for POSIX shells
    (see `here <https://en.wikipedia.org/wiki/Shebang_(Unix)>`_), or any setup line the shell needs first"""
    comment_char: str = field(init=False, repr=False)
    """The character used to denote comments in the shell"""
    new_line_char: str = field(init=False, repr=False)
    """The line ending of the shell's batch files"""
    batch_extension: str = field(init=False, repr=False)
    """The file extension for scripts"""
    file_encoding: ClassVar[str] = 'utf-8'
    """The encoding of the shell's batch files, as Python names it"""

    # Commands
    batch_command: str = field(init=False, repr=False)
    """The command used to execute the batch file. This is an f-string that should
    contain the keys ``executable``, ``batch_file`` and ``batch_arguments``, the last one
    as a word of its own."""
    _batch_command_fstring_keys: frozenset[str] = field(
        init=False, repr=False, default_factory=lambda: frozenset({'executable', 'batch_file', 'batch_arguments'})
    )

    dependency_command: str = field(init=False, repr=False)
    """The command used to resolve dependencies in the shell. This is an f-string that
    should contain the key ``dependency``. This command should
    return an exit code of 0 if the executable is found, and non-zero otherwise."""
    _dependency_command_fstring_keys: frozenset[str] = field(
        init=False, repr=False, default_factory=lambda: frozenset({'dependency'})
    )

    execute_command: str = field(init=False, repr=False)
    """The command used to execute a command directly in the shell. This is an f-string
    that should contain the keys ``executable`` and ``command``."""
    _execute_command_fstring_keys: frozenset[str] = field(
        init=False, repr=False, default_factory=lambda: frozenset({'executable', 'command'})
    )

    def __post_init__(self):
        if not self.batch_extension.startswith('.'):
            # Workaround for frozen dataclass
            object.__setattr__(self, 'batch_extension', f'.{self.batch_extension}')
        # Validate the f-strings
        self._validate_fstring(
            fstring=self.batch_command, name='batch_command', required_keys=self._batch_command_fstring_keys
        )
        if '{batch_arguments}' not in self.batch_command.split():
            raise ValueError(
                f'Invalid f-string for `batch_command`: {self.batch_command}. '
                f'The key batch_arguments must be a word of its own'
            )
        self._validate_fstring(
            fstring=self.dependency_command,
            name='dependency_command',
            required_keys=self._dependency_command_fstring_keys,
        )
        self._validate_fstring(
            fstring=self.execute_command, name='execute_command', required_keys=self._execute_command_fstring_keys
        )

    @staticmethod
    def _validate_fstring(fstring: str, name: str, required_keys: Iterable[str]) -> None:
        """
        Check if the f-string is valid by ensuring it contains the required keys

        :param fstring: The f-string to validate
        :param name: The name of the f-string (for error messages)
        :param required_keys: The keys that must be present in the f-string
        :raises ValueError: If the f-string is missing required keys or has extra keys
        """
        # Check that all required keys are present in the f-string
        for key in required_keys:
            if f'{{{key}}}' not in fstring:
                raise ValueError(f'Invalid f-string for `{name}`: {fstring}. Missing key: {key}')

        # Check that there are no extra keys in the f-string
        all_keys = set(re.findall(r'{(.*?)}', fstring))
        for key in all_keys:
            if key not in required_keys:
                raise ValueError(f'Invalid f-string for `{name}`: {fstring}. Unexpected key: {key}')

    # Singleton instance
    #  NB: Excluded from __hash__ to prevent infinite recursion
    __singleton: 'BaseShell' = field(default=None, init=False, repr=False, hash=False)

    def __new__(cls, *args, **kwargs):
        # Prevent direct instantiation of the base class, which would interfere with the
        #  singleton pattern
        if cls is BaseShell:
            raise TypeError(f'Cannot instantiate class {BaseShell.__name__} directly. Subclass it instead.')

        # Singleton pattern to ensure only one instance per shell type is created
        if cls.__singleton is None:
            cls.__singleton = super().__new__(cls)
        return cls.__singleton

    def is_comment(self, line: str) -> bool:
        """
        Whether a line of a batch file is only a comment.

        :param line: The line
        """
        if self.comment_char.isalpha():
            # A command, e.g. cmd's `rem`, in any case; not the start of another one (`remove.exe`)
            return line.lower().split()[:1] == [self.comment_char.lower()]
        return line.lstrip().startswith(self.comment_char)

    def get_execute_batch_command(
        self, file: str | Path, arguments: Optional[Iterable[str]] = None, as_list: bool = False
    ) -> str | list[str]:
        """
        Get the command required to execute a batch file using this shell.

        :param file: The path to the batch file
        :param arguments: Optional list of arguments to pass to the batch file
        :param as_list: Whether to return the command as a list of strings
        :return: The command as a single string or list of strings
        """
        bits = self._fill(
            self.batch_command,
            values={'executable': self.executable, 'batch_file': str(file)},
            items={'batch_arguments': [str(argument) for argument in arguments or []]},
        )

        # Return as list or string
        if as_list:
            return bits
        return self.join(bits)

    @staticmethod
    def _fill(template: str, values: dict[str, str], items: dict[str, list[str]]) -> list[str]:
        """
        Build a command as a list from one of the f-strings: values are substituted into each word, and a word that is
        only a key of ``items`` (bare or in double quotes) is replaced by those items.

        NB: The list is built directly, so that paths, arguments and commands with spaces or quotes stay one item each,
        and the quotes around a placeholder in the f-string don't end up in the item.

        :param template: The f-string
        :param values: Values substituted into words
        :param items: Lists of items that take the place of their word
        """
        bits = []
        for word in template.split():
            key = word.strip('"')
            if key.startswith('{') and key.endswith('}') and key[1:-1] in items:
                bits.extend(items[key[1:-1]])
            else:
                bits.append(word.format(**values))
        return bits

    def join(self, bits: Iterable[str]) -> str:
        """
        Join a command's items into a string, quoted for this shell: as by :func:`shlex.join` for POSIX shells, and
        as Windows does when it starts a process otherwise.

        :param bits: The items of the command
        """
        if self.is_posix:
            return shlex.join(bits)
        return subprocess.list2cmdline(bits)

    def get_dependency_resolution_command(self, dependency: str, as_list: bool = False) -> str | list[str]:
        """
        Get the command required to resolve dependencies using this shell.

        :param dependency: The name of the dependency/command to resolve
        :param as_list: Whether to return the command as a list of strings
        :return: The command as a single string or list of strings
        """
        # Sanitize dependency name
        dependency = str(dependency).strip()
        if not self._is_dependency_name_safe(dependency):
            raise ValueError(
                f'Invalid dependency name: {dependency!r}. '
                f'Dependencies may only contain alphanumeric '
                f'characters, dashes, underscores, and dots.'
            )

        # Substitute values into the dependency command f-string, then run it in the shell
        return self.get_execute_command(self.dependency_command.format(dependency=dependency), as_list=as_list)

    @staticmethod
    def _is_dependency_name_safe(dependency: str) -> bool:
        """
        Check if the dependency name is safe to use in shell commands. This method tries
        to mitigate the risk of command injection by enforcing strict naming rules for
        dependency names. Only alphanumeric characters, dashes, underscores, and dots
        are accepted.

        :param dependency: The name of the dependency/command to check
        :return: True if the dependency name is safe, False otherwise
        """
        # Check length constraints
        if len(dependency) == 0:
            return False
        elif len(dependency) > 255:
            # Prevent potential buffer overflow attacks
            return False
        # Pattern for a safe dependency name (dot separated segments of alphanumeric,
        #  dash, and underscore characters)
        pattern = r'^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$'
        return re.match(pattern, dependency) is not None

    def get_execute_command(self, command: str, as_list: bool = False) -> str | list[str]:
        """
        Get the command required to execute a command directly in this shell.

        :param command: The command to execute, passed to the shell as one argument
        :param as_list: Whether to return the command as a list of strings
        :return: The command as a single string or list of strings
        """
        bits = self._fill(self.execute_command, values={'executable': self.executable}, items={'command': [command]})

        # Return as list or string
        if as_list:
            return bits
        return self.join(bits)

    def sanitize_value(self, value):
        """
        A value as it goes into a batch file of this shell: a path quoted, the items of a list or tuple each
        sanitized and joined by spaces (*e.g.* several paths, or an option and its path), anything else as it is.

        :param value: The value
        """
        match value:
            case list() | tuple():
                return ' '.join(str(self.sanitize_value(item)) for item in value)
            case Path():
                path_str = str(value)
                if self.is_posix:
                    # Use shlex.quote to properly escape the path for POSIX shells
                    return shlex.quote(path_str)
                elif self == Shell.CMD:  # CMD requires double quotes for escaping
                    # Escape internal quotes by doubling them, and % too, which a batch file expands even in quotes
                    path_str = path_str.replace('"', '""').replace('%', '%%')
                    return f'"{path_str}"'
                elif self == Shell.POWERSHELL:  # PWSH requires single quotes for escaping
                    # Escape internal quotes by doubling them
                    path_str = path_str.replace("'", "''")
                    return f"'{path_str}'"
                else:
                    raise ValueError(f'Unsupported shell for path sanitization: {self.__class__.__name__}')
            case _:
                return value

    # Dependencies: the lines that set them up, check them and guard a batch file against missing executables. Names
    #  of executables and modules are checked before they go into a line (see `_is_dependency_name_safe()` and
    #  `_is_module_name_safe()`)

    module_setup: ClassVar[str] = ''
    """A line that makes the module command available, if the shell may lack it (see :meth:`get_module_command`)"""

    module_command: ClassVar[str] = 'module'
    """The name of the module command in the shell (see :meth:`get_module_command`)"""

    def get_path_command(self, directory: str | Path) -> str:
        """
        A line that puts a directory first on ``PATH``.

        :param directory: The directory
        """
        raise NotImplementedError

    def get_module_command(self, arguments: str) -> str:
        """
        A line that runs the module command of :ext:`modules`, e.g. ``module purge``.

        :param arguments: The arguments of the command
        """
        raise NotImplementedError

    def get_load_command(self, modules: Iterable[str]) -> str:
        """
        A line that loads modules, in the given order.

        :param modules: Names of modules
        :raises ValueError: If a module name is unsafe
        """
        return self.get_module_command(f'load {" ".join(self._safe_module_name(module) for module in modules)}')

    def get_load_report_command(self, module: str) -> str:
        """
        A line that loads a module and reports whether it loaded: ``xtl-check module <module> 0`` if it did, ``1``
        otherwise.

        :param module: The name of the module
        :raises ValueError: If the module name is unsafe
        """
        raise NotImplementedError

    def get_found_report_command(self, executable: str, kind: str = 'executable') -> str:
        """
        A line that reports whether an executable (or a command, e.g. the module command) is found:
        ``xtl-check <kind> <executable> 0`` if it is, ``1`` otherwise.

        :param executable: The name of the executable
        :param kind: What it is, for the report: ``'executable'`` or ``'command'``
        :raises ValueError: If the name is unsafe
        """
        raise NotImplementedError

    def get_guard_command(self, executable: str) -> str:
        """
        A line that ends a batch file with exit code 127 and ``xtl: <executable> not found`` on stderr, if an
        executable isn't found.

        :param executable: The name of the executable
        :raises ValueError: If the name is unsafe
        """
        raise NotImplementedError

    def _safe_executable_name(self, executable: str) -> str:
        executable = str(executable).strip()
        if not self._is_dependency_name_safe(executable):
            raise ValueError(
                f'Invalid executable name: {executable!r}. Executables may only contain alphanumeric characters, '
                f'dashes, underscores, and dots.'
            )
        return executable

    def _safe_module_name(self, module: str) -> str:
        module = str(module).strip()
        if not self._is_module_name_safe(module):
            raise ValueError(
                f'Invalid module name: {module!r}. Module names may only contain alphanumeric characters, hyphens, '
                f'underscores, periods and slashes.'
            )
        return module

    @staticmethod
    def _is_module_name_safe(module: str) -> bool:
        """
        Check if the module name is safe to use in shell commands. A safe module name
        contains only alphanumeric characters, hyphens, underscores, periods and
        slashes, and no part of it starts with a hyphen (which would read as an option).

        :param module: The module name to check.
        :return: True if the module name is safe, False otherwise.
        """
        # Check length constraints
        if len(module) == 0:
            return False
        elif len(module) > 255:
            # Prevent potential buffer overflow attacks
            return False
        # Pattern for a safe module name: slash separated segments of alphanumeric, dot, dash and underscore
        #  characters, none starting with a dash
        segment = r'[A-Za-z0-9_.][A-Za-z0-9_.-]*'
        return re.fullmatch(rf'{segment}([/\\]{segment})*', module) is not None


class BashShell(BaseShell):
    """
    Configuration for the `Bash <https://en.wikipedia.org/wiki/Bash_(Unix_shell)>`_
    shell.
    """

    name = 'bash'
    executable = '/bin/bash'
    is_posix = True
    shebang = '#!/bin/bash'
    comment_char = '#'
    new_line_char = '\n'
    batch_extension = '.sh'
    batch_command = '{executable} {batch_file} {batch_arguments}'
    dependency_command = 'command -v {dependency} > /dev/null 2>&1; echo $?'
    execute_command = '{executable} --noprofile --norc -c "{command}"'
    # NB: `module` is a shell function, which a batch file has if the shell that started it exported it (as
    #  Environment Modules does); otherwise the init script of the installation that `MODULESHOME` names
    module_setup = 'type module > /dev/null 2>&1 || { [ -f "$MODULESHOME/init/bash" ] && . "$MODULESHOME/init/bash"; }'

    def get_path_command(self, directory: str | Path) -> str:
        return f'export PATH={shlex.quote(str(directory))}:"$PATH"'

    def get_module_command(self, arguments: str) -> str:
        return f'module {arguments}'

    def get_load_report_command(self, module: str) -> str:
        module = self._safe_module_name(module)
        return f"module load {module} && echo '{CHECK_MARKER} module {module} 0' || echo '{CHECK_MARKER} module {module} 1'"

    def get_found_report_command(self, executable: str, kind: str = 'executable') -> str:
        # NB: `command -v` finds shell functions too, e.g. `module`
        exe = self._safe_executable_name(executable)
        return (
            f"command -v {exe} > /dev/null 2>&1 && echo '{CHECK_MARKER} {kind} {exe} 0' "
            f"|| echo '{CHECK_MARKER} {kind} {exe} 1'"
        )

    def get_guard_command(self, executable: str) -> str:
        exe = self._safe_executable_name(executable)
        message = GUARD_MESSAGE.format(executable=exe)
        return f"command -v {exe} > /dev/null 2>&1 || {{ echo '{message}' >&2; exit {GUARD_RETURN_CODE}; }}"


class CmdShell(BaseShell):
    """
    Configuration for the `Windows Command Prompt
    <https://en.wikipedia.org/wiki/Cmd.exe>`_ shell.
    """

    name = 'cmd'
    executable = r'C:\Windows\System32\cmd.exe'
    is_posix = False
    # Batch files are written in UTF-8, which cmd reads in the console's code page unless switched to UTF-8 first
    #  (the console keeps the code page after the batch file ends)
    shebang = 'chcp 65001 > nul'
    comment_char = 'rem'
    # NB: cmd's labels (goto, call :label) can misbehave in files with LF line endings
    new_line_char = '\r\n'
    batch_extension = '.bat'
    # NB: `call` keeps `/C` from stripping the quotes of a batch file path with spaces, if an argument is quoted too
    batch_command = '{executable} /Q /C call {batch_file} {batch_arguments}'
    dependency_command = 'where {dependency} > nul 2>&1 && echo 0 || echo 1'
    execute_command = '{executable} /C {command}'

    def get_path_command(self, directory: str | Path) -> str:
        # In `set "..."`, everything up to the last quote is literal, except %, which a batch file expands
        directory = str(directory)
        if '"' in directory:
            raise ValueError(f'Invalid directory for PATH: {directory!r}')
        directory = directory.replace('%', '%%')
        return f'set "PATH={directory};%PATH%"'

    def get_module_command(self, arguments: str) -> str:
        # `module` is a batch file (`module.cmd`), which returns to this one only through `call`
        return f'call module {arguments}'

    def get_load_report_command(self, module: str) -> str:
        module = self._safe_module_name(module)
        return f'call module load {module} && echo {CHECK_MARKER} module {module} 0 || echo {CHECK_MARKER} module {module} 1'

    def get_found_report_command(self, executable: str, kind: str = 'executable') -> str:
        exe = self._safe_executable_name(executable)
        return f'where {exe} > nul 2>&1 && echo {CHECK_MARKER} {kind} {exe} 0 || echo {CHECK_MARKER} {kind} {exe} 1'

    def get_guard_command(self, executable: str) -> str:
        exe = self._safe_executable_name(executable)
        message = GUARD_MESSAGE.format(executable=exe)
        return f'where {exe} > nul 2>&1 || (echo {message} 1>&2 & exit /b {GUARD_RETURN_CODE})'


class PowerShell(BaseShell):
    """
    Configuration for the `Windows PowerShell
    <https://en.wikipedia.org/wiki/PowerShell>`_ shell.
    """

    name = 'powershell'
    executable = r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'
    is_posix = False
    shebang = ''
    comment_char = '#'
    new_line_char = '\n'
    batch_extension = '.ps1'
    # Windows PowerShell 5.1 reads a script without a byte order mark in the ANSI code page, so that e.g. `données`
    #  becomes `donnÃ©es`; with one, as UTF-8
    file_encoding = 'utf-8-sig'
    batch_command = '{executable} -File {batch_file} {batch_arguments}'
    dependency_command = 'Get-Command {dependency} -ErrorAction SilentlyContinue | Out-Null; [int](-not $?)'
    # NB: PowerShell returns True/1 if the command is found, so we negate it to match
    #  the exit code convention.
    execute_command = '{executable} -NoProfile -NonInteractive -Command "{command}"'
    # We are also running PowerShell in -NoProfile and -NonInteractive mode to avoid
    #  loading user profiles or interactive prompts.
    # NB: Environment Modules' command is `envmodule` (`module` is PowerShell's own), which the user's profile sets up
    #  with Environment Modules' init script; batch files run with the profile (see `batch_command`)
    module_command = 'envmodule'

    def get_path_command(self, directory: str | Path) -> str:
        return f'$env:PATH = {self.sanitize_value(Path(directory))} + [IO.Path]::PathSeparator + $env:PATH'

    def get_module_command(self, arguments: str) -> str:
        return f'envmodule {arguments}'

    def get_load_report_command(self, module: str) -> str:
        module = self._safe_module_name(module)
        return (
            f"envmodule load {module}; if ($?) {{ '{CHECK_MARKER} module {module} 0' }} "
            f"else {{ '{CHECK_MARKER} module {module} 1' }}"
        )

    def get_found_report_command(self, executable: str, kind: str = 'executable') -> str:
        exe = self._safe_executable_name(executable)
        return (
            f"if (Get-Command {exe} -ErrorAction SilentlyContinue) {{ '{CHECK_MARKER} {kind} {exe} 0' }} "
            f"else {{ '{CHECK_MARKER} {kind} {exe} 1' }}"
        )

    def get_guard_command(self, executable: str) -> str:
        exe = self._safe_executable_name(executable)
        message = GUARD_MESSAGE.format(executable=exe)
        return (
            f'if (-not (Get-Command {exe} -ErrorAction SilentlyContinue)) '
            f"{{ [Console]::Error.WriteLine('{message}'); exit {GUARD_RETURN_CODE} }}"
        )


# Set the default shell based on the OS
DefaultShell = CmdShell if OS_WINDOWS else BashShell
"""
The default shell for the current operating system.
:class:`CmdShell <xtl.jobs.shells.CmdShell>` for Windows,
:class:`BashShell <xtl.jobs.shells.BashShell>` for POSIX systems.
"""

# Type alias
ShellType = BaseShell | BashShell | CmdShell | PowerShell
"""
A type alias for all supported shell types.
"""
