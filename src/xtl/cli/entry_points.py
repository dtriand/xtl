"""
xtl's programs, as named in ``[project.scripts]`` of ``pyproject.toml``. A program is only imported when it runs.
"""

from xtl.cli.utilities.scripts import Script

# fmt: off
admin       = Script('xtl.admin',       'xtl.cli.admin.app',             becomes_last=False)
autoproc    = Script('xtl.autoproc',    'xtl.cli.autoproc.app',          extra='extra')
config      = Script('xtl.config',      'xtl.cli.config.app')
diffplot    = Script('diffplot',        'xtl.cli.cli_diffplot.app',      extra='all')
diffraction = Script('xtl.diffraction', 'xtl.cli.diffraction.app',       extra='all')
difftegrate = Script('difftegrate',     'xtl.cli.cli_difftegrate.app',   extra='all')
h5peek      = Script('h5peek',          'xtl.cli.cli_h5peek.app',        extra='all')
math        = Script('xtl.math',        'xtl.cli.math.app')
nanobragg   = Script('xtl.nanobragg',   'xtl.cli.nanobragg.app')
pdbapi      = Script('pdbapi',          'xtl.cli.cli_pdbapi.cli_pdbapi', extra='extra')
saxs        = Script('xtl.saxs',        'xtl.cli.saxs.app')
# fmt: on
