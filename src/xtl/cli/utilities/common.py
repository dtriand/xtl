"""
The flags for jobs. Importing this module loads ``xtl.settings``, which has their defaults.
"""

from dataclasses import dataclass

import typer

from xtl import settings
from xtl_core.system.os.permissions import FilePermissions
from xtl.jobs.sites import ComputeSite
from xtl.shared.cli import CLIGroup


@dataclass(frozen=True)
class PermissionsOptions:
    """
    The permissions of the files that jobs write, from ``--chmod`` and ``--permissions``.
    """

    update: bool
    """Whether to change permissions at all"""

    files: FilePermissions
    """Permissions of files"""

    directories: FilePermissions
    """Permissions of directories"""

    @staticmethod
    def parse_permissions_pair(value: str) -> tuple[FilePermissions, FilePermissions]:
        """
        Permissions from ``--permissions``: those of files and of directories, separated by a comma, *e.g.* ``600,700``.

        :param value: The option's value.
        :return: The permissions of files, and of directories.
        :raises typer.BadParameter: If the value isn't valid.
        """
        parts = [p.strip() for p in value.split(',')]
        if len(parts) != 2 or not all(parts):
            raise typer.BadParameter('Expected format: FILES,DIRS (example: 600,700)')

        try:
            files = FilePermissions.from_string(parts[0]) if parts[0] else settings.jobs.permissions.files
            dirs = FilePermissions.from_string(parts[1]) if parts[1] else settings.jobs.permissions.directories
        except Exception as e:
            raise typer.BadParameter('Invalid permissions format') from e
        return files, dirs


@dataclass(frozen=True)
class JobOptions:
    """
    The values of the flags for jobs. :meth:`ConsoleIO.apply_job_options()
    <xtl.tui.console.ConsoleIO.apply_job_options>` puts them into the settings.
    """

    compute_site: ComputeSite
    """Where and how jobs run"""

    permissions: PermissionsOptions
    """Permissions of the files that jobs write"""

    modules: dict[str, list[str]]
    """Modules to load, as :meth:`parse_module_names` returns them"""

    keep_temp: bool
    """Whether to keep temporary files after a job"""

    @staticmethod
    def parse_module_names(value: str | None) -> dict[str, list[str]]:
        """
        Modules from ``--modules``: ``<module>`` for the modules that every job loads, ``<dependency>=<module>`` for
        those of a dependency, separated by commas, *e.g.* ``gcc/12,atsas=atsas/4.1.3``.

        :param value: The option's value, or None.
        :return: The modules by dependency name, and those of every job under ``'extra'``.
        :raises typer.BadParameter: If a part of the value isn't valid.
        """
        modules = {'extra': []}

        if not value:
            return modules

        module_parts = value.split(',')
        for part in module_parts:
            dependency_parts = part.split('=')
            if len(dependency_parts) == 1:
                modules['extra'].append(dependency_parts[0])
            elif len(dependency_parts) == 2:
                dep, module = dependency_parts
                if dep not in modules.keys():
                    modules[dep] = []
                modules[dep].append(module)
            else:
                raise typer.BadParameter(f'Invalid module format: {part!r}. Expected <module> or <dependency>=<module>')
        return modules

    @property
    def has_modules(self) -> bool:
        """Whether any modules were given; otherwise those of the settings apply."""
        return any(self.modules.values())


def get_job_options(
    compute_site: ComputeSite = typer.Option(
        settings.jobs.compute_site,
        '--compute-site',
        rich_help_panel=CLIGroup.JOBS,
        help='Compute site for configuring job execution',
    ),
    modules: str | None = typer.Option(
        None,
        '--modules',
        show_default='from xtl.toml',
        metavar='MODULES',
        rich_help_panel=CLIGroup.JOBS,
        help='Modules to load before job execution, on the `modules` site: <module> for every job, '
        '<dependency>=<module> for a dependency, separated by commas',
    ),
    update_permissions: bool = typer.Option(
        settings.jobs.permissions.update,
        '--chmod/--dont-chmod',
        rich_help_panel=CLIGroup.JOBS,
        help='Update permissions of output files',
    ),
    permissions: str = typer.Option(
        f'{settings.jobs.permissions.files}, {settings.jobs.permissions.directories}',
        '--permissions',
        rich_help_panel=CLIGroup.JOBS,
        metavar='FILES,DIRS',
        help='Permissions for output files and directories',
    ),
    keep_temp: bool = typer.Option(
        settings.jobs.keep_temp,
        '--keep-temp/--delete-temp',
        rich_help_panel=CLIGroup.JOBS,
        help='Keep temporary files after job execution',
    ),
) -> JobOptions:
    """
    The flags for jobs, whose defaults are the settings. Commands get them, and the settings their values, with
    ``@attach_console(jobs=True)`` (see :func:`~xtl.cli.utilities.console.attach_console`).

    :raises typer.BadParameter: If the permissions or the modules aren't valid.
    """
    f_permissions, d_permissions = PermissionsOptions.parse_permissions_pair(permissions)
    return JobOptions(
        compute_site=compute_site,
        permissions=PermissionsOptions(update=update_permissions, files=f_permissions, directories=d_permissions),
        modules=JobOptions.parse_module_names(modules),
        keep_temp=keep_temp,
    )
