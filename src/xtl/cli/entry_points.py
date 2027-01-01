"""
xtl's programs, as named in ``[project.scripts]`` of ``pyproject.toml``. A program is only imported when it runs.
"""

from xtl.cli.utilities.scripts import Script

xtl = Script(
    'xtl',
    'xtl.cli.xtl.app',
    'A Crystallographic Tools Library',
    has_logs=False,
)
admin = Script(
    'xtl.admin',
    'xtl.cli.admin.app',
    "Utilities for XTL's own files",
    becomes_last=False,
)
autoproc = Script(
    'xtl.autoproc',
    'xtl.cli.autoproc.app',
    'Execute multiple autoPROC jobs',
    extra='extra',
)
config = Script(
    'xtl.config',
    'xtl.cli.config.app',
    'Utilities for managing XTL configuration files',
)
diffplot = Script(
    'diffplot',
    'xtl.cli.cli_diffplot.app',
    'Plot diffraction data',
    extra='all',
)
diffraction = Script(
    'xtl.diffraction',
    'xtl.cli.diffraction.app',
    'Utilities for diffraction data',
    extra='all',
)
difftegrate = Script(
    'difftegrate',
    'xtl.cli.cli_difftegrate.app',
    'Perform azimuthal integrations of X-ray data',
    extra='all',
)
h5peek = Script(
    'h5peek',
    'xtl.cli.cli_h5peek.app',
    'Explore the data structure of HDF5 files',
    extra='all',
)
jobs = Script(
    'xtl.jobs',
    'xtl.cli.jobs.app',
    'Look at the recorded runs of jobs',
)
math = Script(
    'xtl.math',
    'xtl.cli.math.app',
    'Various crystallographic calculators',
)
nanobragg = Script(
    'xtl.nanobragg',
    'xtl.cli.nanobragg.app',
    'nanoBragg simulations and utilities',
)
pdbapi = Script(
    'pdbapi',
    'xtl.cli.cli_pdbapi.cli_pdbapi',
    'Access to RCSB PDB Search and Data APIs',
    extra='extra',
)
saxs = Script(
    'xtl.saxs',
    'xtl.cli.saxs.app',
    'Utilities for scattering data',
)
