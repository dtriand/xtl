"""
xtl's environment variables (see :class:`~xtl_core.system.environment.EnvVar`).
"""

from pathlib import Path

from xtl_core.system.environment import EnvVar
from xtl_core.utils.paths import expand_path

#########################
# Environment variables #
#########################
XTL_CONFIG: EnvVar[Path] = EnvVar('XTL_CONFIG', parser=expand_path)
"""
Path to the config file, which takes precedence over all other config file locations
(see :func:`xtl.config.files.get_locations`).
"""

XTL_COMPUTE_SITE: EnvVar[str] = EnvVar('XTL_COMPUTE_SITE')
"""
Enables compute sites (see :class:`xtl.jobs.sites.ComputeSite`) for specific facilities.
Read when :mod:`xtl.jobs.sites` is imported. Currently supported values are:

- ``BIOTIX_HPC`` enables ``biotix``
"""

XTL_TEMP_DIR: EnvVar[Path] = EnvVar('XTL_TEMP_DIR', parser=expand_path)
"""
Directory for xtl's temporary files, instead of the one that xtl makes in the system's temporary directory (see
:data:`xtl.shared.directories.XTL_TEMP_DIR`). It's created when needed, and used as it is, so each user of a computer
should have their own.
"""

XTL_FONTS_DIR: EnvVar[Path] = EnvVar('XTL_FONTS_DIR', parser=expand_path)
"""
Directory with additional fonts for plots. Reserved for the plotting backends, which
are still in development; it has no effect yet.
"""

XTL_CLI_THEME: EnvVar[str] = EnvVar('XTL_CLI_THEME')
"""
The background of this terminal, instead of ``cli.terminal.theme`` in ``xtl.toml``: ``auto``, ``dark`` or ``light``.
"""

#######################
# Variables of others #
#######################
LOGGED_VARIABLES: tuple[str, ...] = (
    # Schedulers, to find a run in their records
    'SLURM_JOB_ID',
    'SLURM_ARRAY_TASK_ID',
    'PBS_JOBID',
    'LSB_JOBID',
    # Where programs come from
    'LOADEDMODULES',
    'MODULESHOME',
    'CONDA_DEFAULT_ENV',
    # Speed, GPUs and temporary files
    'OMP_NUM_THREADS',
    'CUDA_VISIBLE_DEVICES',
    'TMPDIR',
)
"""
The variables that the log of a command has if they are set, besides all of xtl's own. Only these, since any other may
hold a password.
"""
